"""GPU bandpass worker: solve every subband MS of a run in one process on one GPU.

Run with the Python of the GPU environment (CuPy, python-casacore), e.g.
    CUDA_VISIBLE_DEVICES=0 <gpu-python> -m ovro_fastcal.gpu_worker request.json
request.json: {"inputs": [export_solve_inputs directories], "sources": [PointSource fields],
               "uvrange": str, "nant": int, "refant": int, "minblperant": int, "minsnr": float,
               "out": "<result>.npz"}
Loading of the next subband's arrays overlaps the GPU work on the current one.
"""
from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict

import numpy as np

from . import gpu_bandpass, model, prepare, selection

log = logging.getLogger("ovro_fastcal.gpu_worker")


def host_weights(x: Dict, uvrange: str) -> np.ndarray:
    """(nchan, nrow, 2) float32 solve weights: WEIGHT of the parallel hands, 0 where flagged or deselected."""
    sel = selection.select_rows(np.asarray(x["uvw"]), x["ref_freq"], uvrange)
    w = np.asarray(x["weight"], np.float32)[None, :, :]
    return np.where(np.asarray(x["flag"]) | ~sel[None, :, None], np.float32(0), w).astype(np.float32)


def solution_time(x: Dict, W: np.ndarray) -> float:
    """SDBList::aggregateTimeCentroid (see solvedata.solve_rows)."""
    times = np.asarray(x["time"])
    nchan = W.shape[0]
    wh = W.sum(axis=(0, 2), dtype=np.float64)
    n_ok = (W > 0).any(axis=2).sum(axis=0)
    keep_tc = 2 * n_ok >= nchan if nchan % 2 == 0 else 2 * n_ok > nchan
    tc = np.where(keep_tc, np.asarray(x["time_centroid"]), times)
    return float(np.sum(wh * tc) / wh.sum()) if wh.sum() > 0 else float(np.mean(times))


def device_inputs(cp, x: Dict, sources, uvrange: str, tim: Dict) -> Dict:
    """Device arrays V, W (nchan, nrow, 2) and M (nchan, nrow) of one subband for the converged solver."""
    t0 = time.time()
    W_h = host_weights(x, uvrange)
    W = cp.asarray(W_h)
    V = cp.asarray(np.asarray(x["vis"]))
    V *= (W > 0)
    cp.cuda.Device().synchronize()
    tim["host_to_device"] = time.time() - t0
    t0 = time.time()
    ra0, dec0 = x["phase_dir"]
    uvw = np.asarray(x["uvw"])
    nrow = uvw.shape[0]
    M = cp.empty((x["freqs"].size, nrow), cp.complex64)
    block = 65536
    for r0 in range(0, nrow, block):
        r1 = min(nrow, r0 + block)
        M[:, r0:r1] = model.predict(sources, uvw[r0:r1], x["freqs"], ra0, dec0, xp=cp).T
    cp.cuda.Device().synchronize()
    tim["model"] = time.time() - t0
    times = np.asarray(x["time"])
    return {"V": V, "M": M, "W": W, "a1": cp.asarray(np.asarray(x["antenna1"])),
            "a2": cp.asarray(np.asarray(x["antenna2"])), "first": cp.asarray(times == times.min()),
            "time": solution_time(x, W_h)}


def _load(path: str, uvrange: str) -> Dict:
    """Map the exported arrays of one subband and build its solve weights."""
    t0 = time.time()
    x = prepare.load_solve_inputs(path)
    x["W"] = host_weights(x, uvrange)
    x["time_sol"] = solution_time(x, x["W"])
    x["load_s"] = time.time() - t0
    return x


def _sources(req: Dict):
    return [model.PointSource(**{**s, "freqs_hz": np.asarray(s["freqs_hz"]), "flux_jy": np.asarray(s["flux_jy"])})
            for s in req["sources"]]


def solve_casa(req: Dict) -> Dict[str, np.ndarray]:
    """All subbands together with CASA's iteration scheme (gpu_bandpass.solve_spws_casa)."""
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        subbands = list(pool.map(lambda p: _load(p, req["uvrange"]), req["inputs"]))
    t1 = time.time()
    sols = gpu_bandpass.solve_spws_casa(subbands, _sources(req), req["nant"], req["refant"], req["minblperant"],
                                        req["minsnr"], log=log)
    t2 = time.time()
    log.info("CASA-scheme GPU solve: load %.1f s, solve %.1f s for %d subbands", t1 - t0, t2 - t1, len(subbands))
    out = {k: np.asarray([sol[k] for sol in sols]) for k in ("cparam", "flag", "paramerr", "snr")}
    out["time"] = np.asarray([x["time_sol"] for x in subbands])
    out["timings"] = np.asarray([[t1 - t0, t2 - t1]] * len(subbands))
    out["timing_names"] = np.asarray(["load_all", "solve_all"])
    return out


def solve_converged(req: Dict) -> Dict[str, np.ndarray]:
    """Subband by subband with the converged StefCal solver (gpu_bandpass.solve_spw_converged)."""
    import cupy as cp
    sources = _sources(req)
    res: Dict[str, list] = {k: [] for k in ("cparam", "flag", "paramerr", "snr", "time", "timings")}
    names = ("load", "host_to_device", "model", "stefcal", "errors_snr", "device_to_host", "total")
    with ThreadPoolExecutor(max_workers=1) as pool:
        nxt = pool.submit(_load, req["inputs"][0], req["uvrange"])
        for i, path in enumerate(req["inputs"]):
            x = nxt.result()
            if i + 1 < len(req["inputs"]):
                nxt = pool.submit(_load, req["inputs"][i + 1], req["uvrange"])
            t0 = time.time()
            tim = {"load": x["load_s"]}
            d = device_inputs(cp, x, sources, req["uvrange"], tim)
            sol = gpu_bandpass.solve_spw_converged(d["V"], d["M"], d["W"], d["a1"], d["a2"], d["first"],
                                                   req["nant"], req["refant"], req["minblperant"], req["minsnr"])
            tim.update(sol["info"]["timings"])
            tim["total"] = time.time() - t0
            for k in ("cparam", "flag", "paramerr", "snr"):
                res[k].append(sol[k])
            res["time"].append(x["time_sol"])
            res["timings"].append([tim.get(k, 0.0) for k in names])
            log.info("%s: %s (StefCal iterations %d)", path, ", ".join(f"{k} {tim.get(k, 0.0):.2f} s" for k in names),
                     sol["info"]["stefcal_iterations"])
            del x, d, sol
            cp.get_default_memory_pool().free_all_blocks()
    out = {k: np.asarray(v) for k, v in res.items()}
    out["timing_names"] = np.asarray(names)
    return out


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    req = json.load(open((argv or sys.argv[1:])[0]))
    out = solve_converged(req) if req.get("mode") == "converged" else solve_casa(req)
    np.savez(req["out"], **out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
