"""GPU bandpass worker: solve every subband MS of a run in one process on one GPU.

Run with the Python of the GPU environment (CuPy, python-casacore), e.g.
    CUDA_VISIBLE_DEVICES=0 <gpu-python> -m ovro_fastcal.gpu_worker request.json
request.json: {"inputs": [export_solve_inputs directories], "sources": [PointSource fields],
               "uvrange": str, "nant": int, "refant": int, "minblperant": int, "minsnr": float,
               "out": "<result>.npz"}
The subbands' arrays are memory-mapped by a few threads, then solved together (gpu_bandpass.solve_spws_casa).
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


def host_weights(x: Dict, sel: np.ndarray) -> np.ndarray:
    """(nchan, nrow, 2) float32 solve weights: exported weights, 0 for rows outside the uvrange selection."""
    if sel.all():                       # production's OR-ed uvrange selects every row
        return x["w"]
    return (np.asarray(x["w"]) * sel[None, :, None]).astype(np.float32)


def _load(path: str, uvrange: str) -> Dict:
    """Map the exported arrays of one subband and build its solve weights."""
    t0 = time.time()
    x = prepare.load_solve_inputs(path)
    x["selected"] = selection.select_rows(np.asarray(x["uvw"]), x["ref_freq"], uvrange)
    x["W"] = host_weights(x, x["selected"])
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
    out["time"] = np.asarray([sol["time"] for sol in sols])
    out["timings"] = np.asarray([[t1 - t0, t2 - t1]] * len(subbands))
    out["timing_names"] = np.asarray(["load_all", "solve_all"])
    return out


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    req = json.load(open((argv or sys.argv[1:])[0]))
    out = solve_casa(req)
    np.savez(req["out"], **out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
