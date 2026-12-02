"""Fast calibration pipeline: the steps of calibration_master.py with the slow parts replaced.

Step                      production                         here
1 data preparation        concat + chgcentre + flagdata +    per-subband MSs in parallel: same
                          AOFlagger on the full-band MS      chgcentre call, antenna flags, AOFlagger
2 sky model               add_sky_model.main + ft            add_sky_model.main (component list, CSV,
                                                             source choice) + numpy prediction
3 bandpass                CASA bandpass + custom flagging    CASA-replica solver per SPW in parallel,
                          + applycal                         production .B.flagged logic, numpy applycal
4 delay (diagnostic)      gaincal K                          ovro_fastcal.delay
5 imaging                 7 serial WSClean runs              ovro_fastcal.imaging
6 QA                      qa.run_qa                          ovro_fastcal.qa

The output tree (<output>/<date>/<LST>h/{working,successful}/<stamp>/{tables,QA,ms}) and file
names are production's (pipeline_utils.initialize_context, calibration_master.finalize_pipeline).
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import applycal, bandpass, caltable, flagging, flagversions, model, plots, prepare, production, qa, selection, solvedata

log = logging.getLogger(__name__)


@dataclass
class Options:
    input_dir: str
    output_base: str
    scratch_dir: str
    nproc: int = 15
    bad_antennas: Optional[List[int]] = None      # None: production MNC lookup
    badants_pythons: Sequence[str] = ("/opt/devel/pipeline/envs/deployment/bin/python",
                                      "/opt/devel/pipeline/envs/development/bin/python")
    skip_mnc_flagging: bool = False
    single_source: Optional[str] = None
    aoflagger_threads: int = 2
    keep_scratch: bool = False
    skip_cleanup: bool = False
    qa_workers: int = 12
    plot_workers: int = 12
    imaging_overrides: Dict = field(default_factory=dict)   # ImagingConfig fields (gpus, gpu_python, ...)
    write_calibrated_ms: bool = False             # also write <subband>_cal.ms (DATA calibrated)
    solver: str = "gpu"                           # "gpu" (gpu_worker, converged) or "cpu" (CASA iteration replica)
    gpu_python: str = sys.executable              # Python with CuPy for the GPU solver
    gpu_device: str = "0"                         # GPU(s) for the solver, e.g. "0,1" (one worker per GPU)
    gpu_workers: int = 1                          # concurrent GPU solver processes
    gpu_mode: str = "casa"                        # "casa": CASA's iteration scheme; "converged": StefCal minimum
    skip_delay: bool = False
    skip_imaging: bool = False
    skip_qa: bool = False
    no_move_results: bool = False
    timings: Dict[str, float] = field(default_factory=dict)


CPUS = list(range(24))      # calim nodes: cores 24-47 belong to the data recorders
WORKER_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "KMP_BLOCKTIME": "0",
              "NUMPY_MADVISE_HUGEPAGE": "0"}


def _pool(n: int):
    """Spawned worker pool with single-threaded numeric libraries (no oversubscription across workers)."""
    os.environ.update(WORKER_ENV)
    return mp.get_context("spawn").Pool(processes=n)


# ---------------------------------------------------------------- step 1: per-subband preparation

def prepare_subband(args) -> Dict:
    """Build, rotate and flag one subband MS (worker)."""
    files, out_ms, ctx_obs, bad_ants, aoflagger, strategy, threads = args
    utils = production.module("pipeline_utils")
    t0 = time.time()
    prepare.build_subband_ms(files, out_ms)
    t1 = time.time()
    if not utils.set_phase_center(out_ms, {"obs_info": ctx_obs}):
        raise RuntimeError(f"chgcentre failed for {out_ms}")
    t2 = time.time()
    flagversions.save_subband_flags(out_ms, out_ms.replace(".ms", "_flags_raw"))
    nflag = flagging.flag_antennas(out_ms, bad_ants)
    t3 = time.time()
    flagging.run_aoflagger(out_ms, aoflagger, strategy, threads)
    t4 = time.time()
    solve_dir = prepare.export_solve_inputs(out_ms, out_ms.replace(".ms", "_solve"))
    t5 = time.time()
    meta = prepare.subband_metadata(out_ms)
    return {"ms": out_ms, "solve_dir": solve_dir, "freqs": meta["freqs"], "times": meta["times"],
            "n_rows_antflag": nflag,
            "timings": {"build": t1 - t0, "chgcentre": t2 - t1, "flag_ants": t3 - t2, "aoflagger": t4 - t3,
                        "export": t5 - t4}}


def resolve_bad_antennas(ctx: Dict, opts: Options) -> List[int]:
    if opts.bad_antennas is not None:
        return sorted(set(opts.bad_antennas))
    if opts.skip_mnc_flagging:
        return []
    cfg = production.module("pipeline_config")
    helper = cfg.get_mnc_helper_path(str(production.VENDOR_DIR))
    mjd = ctx["obs_info"]["obs_mid_time"].mjd
    mnc, source, failures = flagging.mnc_bad_antennas(helper, mjd, opts.badants_pythons,
                                                      os.path.join(opts.scratch_dir, "badants_home"))
    if mnc is None:
        log.warning("Bad-antenna lookup failed with every interpreter %s; falling back to "
                    "ADDITIONAL_BAD_ANTENNAS as production does.\n%s", list(opts.badants_pythons), failures)
    else:
        log.info("Bad-antenna lookup (MNC anthealth at MJD %.6f) answered by %s: %d antennas %s",
                 mjd, source, len(mnc), mnc)
    ctx["bad_antennas_source"] = source or "fallback"
    return flagging.combine_bad_antennas(mnc, cfg.ADDITIONAL_BAD_ANTENNAS, cfg.FALLBACK_BAD_ANTENNAS)


# ---------------------------------------------------------------- step 2: sky model

def sky_model(ctx: Dict, subbands: Sequence[Dict], single_source: Optional[str]) -> List[model.PointSource]:
    """Run production add_sky_model.main without ft; return the component-list sources."""
    asm = production.module("add_sky_model")
    times = np.unique(np.concatenate([s["times"] for s in subbands]))
    saved = ctx.get("concat_ms")
    ctx["concat_ms"] = subbands[0]["ms"]          # only checked for existence by add_sky_model
    try:
        with production.msmetadata_from_arrays([s["freqs"] for s in subbands], times):
            ok = asm.main(ctx, single_source_override=single_source, apply_model=False)
    finally:
        ctx["concat_ms"] = saved
    if not ok or not ctx.get("model_sources"):
        raise RuntimeError("Sky model step found no calibrator sources")
    date_str = ctx["obs_info"]["obs_mid_time"].datetime.strftime("%Y%m%d")
    cl_path = os.path.join(ctx["qa_dir"], f"{date_str}_LST_{ctx['obs_info']['lst_hour']}_model.cl")
    # add_sky_model names the file from the model epoch (nearest integration to the midpoint)
    if not os.path.exists(cl_path):
        cands = [f for f in os.listdir(ctx["qa_dir"]) if f.endswith("_model.cl")]
        cl_path = os.path.join(ctx["qa_dir"], cands[0])
    return model.read_component_list(cl_path)


# ---------------------------------------------------------------- step 3: bandpass

def solve_subband(args) -> Dict:
    """Model prediction, time averaging and the CASA-replica solve for one subband (worker)."""
    ms, sources, uvrange, nant, refant, minsnr, dump = args
    t0 = time.time()
    v = prepare.read_visibilities(ms)
    t1 = time.time()
    ra0, dec0 = v["phase_dir"]
    mdl = model.predict(sources, v["uvw"], v["freqs"], ra0, dec0)
    t2 = time.time()
    sel = selection.select_rows(v["uvw"], v["ref_freq"], uvrange)
    flag = v["flag"] | ~sel[:, None, None]
    sd = solvedata.solve_rows(v["data"], mdl, flag, v["weight"], v["antenna1"], v["antenna2"], v["time"],
                              v["time_centroid"])
    t3 = time.time()
    sol = bandpass.solve_spw(sd["vis"], sd["model"], sd["w"], sd["a1"], sd["a2"], sd["chunk"], nant, refant,
                             minsnr=minsnr)
    t4 = time.time()
    if dump:
        np.savez(dump, model=mdl, flag=flag)
    return {"ms": ms, "cparam": sol["cparam"], "flag": sol["flag"], "paramerr": sol["paramerr"], "snr": sol["snr"],
            "time": sd["time"], "ant_xyz": v["ant_xyz"], "info": sol["info"],
            "timings": {"read": t1 - t0, "model": t2 - t1, "select": t3 - t2, "solve": t4 - t3}}


def bandpass_flagging(ctx: Dict, bp_path: str) -> Optional[str]:
    """Production run_bandpass_flagging without its plots (plots.BandpassPlots draws them in the background)."""
    bpc = production.module("bandpass_calibration")
    saved = bpc.PLOTTING_AVAILABLE
    bpc.PLOTTING_AVAILABLE = False
    try:
        return bpc.run_bandpass_flagging(bp_path, ctx["tables_dir"], ctx)
    finally:
        bpc.PLOTTING_AVAILABLE = saved


class FitsWatcher(threading.Thread):
    """Hands each FITS image the imager has finished writing (size stable over two polls) to `submit`."""

    def __init__(self, dirs: Sequence[str], submit, interval: float = 2.0):
        super().__init__(name="fits-watcher", daemon=True)
        self.dirs, self.submit, self.interval = list(dirs), submit, interval
        self._sizes: Dict[str, int] = {}
        self._done: set = set()
        self._halt = threading.Event()

    def _poll(self) -> None:
        for d in self.dirs:
            if not os.path.isdir(d):
                continue
            for name in os.listdir(d):
                path = os.path.join(d, name)
                if not name.endswith(".fits") or path in self._done:
                    continue
                size = os.path.getsize(path)
                if size > 0 and self._sizes.get(path) == size:
                    self._done.add(path)
                    self.submit(path)
                self._sizes[path] = size

    def run(self) -> None:
        while not self._halt.wait(self.interval):
            self._poll()

    def stop(self) -> None:
        self._halt.set()
        self.join()


def solve_on_gpu(ms_list: Sequence[str], solve_dirs: Sequence[str], sources: Sequence[model.PointSource],
                 uvrange: str, nant: int, refant: int, minsnr: float, scratch: str, opts: Options) -> List[Dict]:
    """Run gpu_worker processes (GPU environment) on interleaved subsets of the subbands, one per device of
    opts.gpu_device ("0" or "0,1") or opts.gpu_workers if larger.  Returns per-subband results like
    solve_subband, in subband order."""
    devices = [d.strip() for d in str(opts.gpu_device).split(",") if d.strip()]
    n = max(1, min(max(opts.gpu_workers, len(devices)), len(solve_dirs)))
    src = [{"name": s.name, "ra": s.ra, "dec": s.dec, "freqs_hz": s.freqs_hz.tolist(), "flux_jy": s.flux_jy.tolist(),
            "frame": s.frame} for s in sources]
    procs = []
    for k in range(n):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[k % len(devices)],
                   PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), **WORKER_ENV)
        idx = list(range(k, len(solve_dirs), n))
        req = {"inputs": [solve_dirs[i] for i in idx], "uvrange": uvrange, "mode": opts.gpu_mode, "nant": nant,
               "refant": refant, "minblperant": 4, "minsnr": minsnr, "sources": src,
               "out": os.path.join(scratch, f"gpu_solutions_{k}.npz")}
        req_path = os.path.join(scratch, f"gpu_request_{k}.json")
        with open(req_path, "w") as f:
            json.dump(req, f)
        procs.append((idx, req["out"], subprocess.Popen([opts.gpu_python, "-m", "ovro_fastcal.gpu_worker", req_path],
                                                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                        text=True)))
    xyz = prepare.read_antenna_positions(ms_list[0])
    results: List[Dict] = [{} for _ in solve_dirs]
    for idx, out_path, p in procs:
        stdout, _ = p.communicate()
        for line in stdout.splitlines():
            log.info("[gpu] %s", line)
        if p.returncode != 0:
            raise RuntimeError(f"GPU solver failed (exit {p.returncode})")
        out = np.load(out_path)
        names = out["timing_names"].tolist()
        for j, i in enumerate(idx):
            results[i] = {"ms": ms_list[i], "cparam": out["cparam"][j], "flag": out["flag"][j],
                          "paramerr": out["paramerr"][j], "snr": out["snr"][j], "time": float(out["time"][j]),
                          "ant_xyz": xyz, "timings": dict(zip(names, out["timings"][j].tolist()))}
    return results


def write_bandpass(ctx: Dict, results: Sequence[Dict], subband_ms: Sequence[str], refant: int) -> str:
    """Refant phasing per SPW and the .B table (production name and location)."""
    params, flags, errs, snrs, times, ant2 = [], [], [], [], [], []
    for r in results:
        cp, used = bandpass.apply_refant(r["cparam"], r["flag"], r["ant_xyz"], refant)
        params.append(cp)
        flags.append(r["flag"])
        errs.append(r["paramerr"])
        snrs.append(r["snr"])
        times.append(r["time"])
        ant2.append(used)
    sols = caltable.Solutions(spw_ids=np.arange(len(results)), times=np.array(times), param=np.stack(params),
                              paramerr=np.stack(errs), snr=np.stack(snrs), flag=np.stack(flags),
                              antenna2=refant)
    path = os.path.join(ctx["tables_dir"], f"calibration_{ctx['obs_info']['obs_date']}_{ctx['obs_info']['lst_hour']}.B")
    caltable.write_caltable(path, sols, subband_ms[0], [os.path.join(m, "SPECTRAL_WINDOW") for m in subband_ms],
                            "B Jones", os.path.basename(ctx["concat_ms"]))
    log.info("Wrote %s (refant used per spw: %s)", path, ant2)
    return path


def apply_subband(args) -> Dict:
    ms, out_dir, table_path, spw, calibrated_ms = args
    from casacore.tables import table
    t = table(table_path, ack=False)
    q = t.query(f"SPECTRAL_WINDOW_ID=={spw}", sortlist="ANTENNA1")
    cp, fl = q.getcol("CPARAM"), q.getcol("FLAG")
    t.close()
    s = table(os.path.join(table_path, "SPECTRAL_WINDOW"), ack=False)
    sol_freq = s.getcell("CHAN_FREQ", spw)
    s.close()
    freqs = prepare.subband_metadata(ms)["freqs"]
    J, bad = applycal.jones_at(cp, fl, sol_freq, freqs)
    t0 = time.time()
    flagversions.save_subband_flags(ms, ms.replace(".ms", "_flags_preapply"))
    n = applycal.apply_to_subband(ms, spw, J, bad, out_dir, calibrated_ms)
    return {"data": out_dir, "new_flags": n, "seconds": time.time() - t0}


# ---------------------------------------------------------------- driver

def _share_production_log_handlers() -> None:
    """Send this package's log records to the production pipeline log (QA/pipeline_<id>.log) and console."""
    pkg = logging.getLogger("ovro_fastcal")
    for h in logging.getLogger("OVRO_Pipeline").handlers:
        if h not in pkg.handlers:
            pkg.addHandler(h)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False


def write_flag_versions(ctx: Dict, groups: Dict[str, List[str]], ms_list: Sequence[str], t_flagdata: float,
                        t_applycal: float) -> None:
    """ms/<concat>.ms.flagversions as production's flagdata and applycal leave it (flagversions.py)."""
    fv_dir = ctx["concat_ms"] + ".flagversions"
    os.makedirs(fv_dir, exist_ok=True)
    rows = len(groups) and prepare.rows_per_file(next(iter(groups.values()))[0])
    for name, suffix in (("flagdata_1", "_flags_raw"), ("applycal_1", "_flags_preapply")):
        prefixes = {sb: m.replace(".ms", suffix) for sb, m in zip(groups, ms_list)}
        flagversions.write_flag_version(fv_dir, name, groups, prefixes, rows)
    flagversions.write_version_list(fv_dir, [("flagdata_1", t_flagdata), ("applycal_1", t_applycal)])


def delay_step(ctx: Dict, sources: Sequence[model.PointSource], ms_list: Sequence[str], nant: int) -> None:
    """Step 4: K diagnostic on the first integration of DATA (with the applycal flags)."""
    from . import delay
    settings = delay.production_settings(ctx)

    def model_fn(_spw: int, uvw: np.ndarray, freqs: np.ndarray, _time: np.ndarray) -> np.ndarray:
        ra0, dec0 = ctx["phase_centre_rad"]
        return model.predict(sources, uvw, freqs, ra0, dec0)

    spws = delay.read_spws_from_ms({i: ms_list[i] for i in settings.spw_ids}, settings.refant, settings.uvrange,
                                   model_fn=model_fn)
    delay.run_delay_step(ctx, spws, nant=nant, ms_template=ms_list[0],
                         spw_tables=[os.path.join(m, "SPECTRAL_WINDOW") for m in ms_list],
                         ms_name=os.path.basename(ctx["concat_ms"]))


def imaging_step(ctx: Dict, cal_data: Sequence[str], metadata_ms: str, opts: Options) -> bool:
    """Step 5: production's QA images from the calibrated subband data (data.SubbandData directories)."""
    from . import imaging
    config = imaging.ImagingConfig.from_production(**opts.imaging_overrides)
    obs = ctx["obs_info"]
    res = imaging.run_imaging(cal_data, Path(ctx["website_dir"]), date_str=obs["obs_date"], lst_str=obs["lst_hour"],
                              config=config, sources=ctx.get("model_sources"), metadata_ms=metadata_ms)
    return bool(res.get("success"))


def run(opts: Options) -> Dict:
    """Run the pipeline on opts.input_dir; returns the production-style context (plus 'success')."""
    utils = production.module("pipeline_utils")
    cfg = production.module("pipeline_config")
    tim = opts.timings
    ctx = utils.initialize_context(opts.input_dir, opts.output_base, str(production.VENDOR_DIR))
    _share_production_log_handlers()
    ok = True
    plotter = None
    fv_future = None
    scratch = os.path.join(opts.scratch_dir, os.path.basename(ctx["working_dir"]))
    try:
        ctx["antenna_mapping"] = utils.load_antenna_mapping()
        groups = prepare.group_by_subband(ctx["obs_info"]["ms_files"])
        os.makedirs(scratch, exist_ok=True)
        bad = resolve_bad_antennas(ctx, opts)
        t_flagdata = time.time()
        log.info("Bad antennas (%d): %s", len(bad), bad)
        ctx["bad_antennas"] = bad

        t0 = time.time()
        jobs = [(files, os.path.join(scratch, f"{sb}.ms"), ctx["obs_info"], bad, cfg.AOFLAGGER_EXECUTABLE,
                 cfg.AOFLAGGER_STRATEGY_PATH, opts.aoflagger_threads) for sb, files in groups.items()]
        with _pool(min(opts.nproc, len(jobs))) as p:
            subbands = p.map(prepare_subband, jobs)
        ms_list = [s["ms"] for s in subbands]
        tim["1_data_preparation"] = time.time() - t0

        t0 = time.time()
        sources = sky_model(ctx, subbands, opts.single_source)
        ctx["phase_centre_rad"] = tuple(prepare.read_phase_centre(ms_list[0]))
        tim["2_sky_model"] = time.time() - t0

        t0 = time.time()
        uvrange = utils.determine_calibration_uv_range(ctx)
        refant = int(cfg.CAL_REFANT)
        nant = len(cfg.ANTENNA_MAPPING)
        if opts.solver == "gpu":
            results = solve_on_gpu(ms_list, [s["solve_dir"] for s in subbands], sources, uvrange, nant, refant,
                                   cfg.BANDPASS_MIN_SNR, scratch, opts)
        else:
            jobs = [(m, sources, uvrange, nant, refant, cfg.BANDPASS_MIN_SNR,
                     m.replace(".ms", "_model_flags.npz") if opts.keep_scratch else None) for m in ms_list]
            with _pool(min(opts.nproc, len(jobs))) as p:
                results = p.map(solve_subband, jobs)
        tim["3a_bandpass_solve"] = time.time() - t0
        t0 = time.time()
        bp_path = write_bandpass(ctx, results, ms_list, refant)
        tim["3a_bandpass_table_write"] = time.time() - t0

        t0 = time.time()
        flagged = bandpass_flagging(ctx, bp_path)
        table_to_apply = flagged if flagged and os.path.exists(flagged) else bp_path
        if flagged:
            ctx["calibration_tables"]["bandpass_flagged"] = flagged
            plotter = plots.BandpassPlots(bp_path, flagged, ctx, n_workers=opts.plot_workers, cpus=CPUS).start()
        ctx["calibration_tables"]["bandpass"] = table_to_apply
        tim["3b_bandpass_flagging"] = time.time() - t0

        t0 = time.time()
        cal_data = [m.replace(".ms", "_calibrated") for m in ms_list]
        cal_ms = [m.replace(".ms", "_cal.ms") if opts.write_calibrated_ms else None for m in ms_list]
        jobs = [(m, d, table_to_apply, i, c) for i, (m, d, c) in enumerate(zip(ms_list, cal_data, cal_ms))]
        with _pool(min(opts.nproc, len(jobs))) as p:
            p.map(apply_subband, jobs)
        ctx["calibrated_data"] = cal_data
        tim["3c_applycal"] = time.time() - t0
        fv_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagversions")
        fv_future = fv_pool.submit(write_flag_versions, ctx, groups, ms_list, t_flagdata, time.time())

        # delay (CPU, MS reads) and imaging (GPU subprocesses) are independent: run them concurrently;
        # QA of each image starts as soon as the imager has written it
        qa_pool = None if opts.skip_qa else qa.QAWorkerPool(ctx, n_workers=opts.qa_workers, cpus=CPUS)
        watcher = None
        if qa_pool is not None and not opts.skip_imaging:
            watcher = FitsWatcher([ctx["web_spec_dir"], ctx["web_scint_dir"], ctx["web_allsky_dir"]], qa_pool.submit)
            watcher.start()

        def timed(name, fn, *args):
            t = time.time()
            r = fn(*args)
            tim[name] = time.time() - t
            return r

        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_delay = None if opts.skip_delay else ex.submit(timed, "4_delay", delay_step, ctx, sources, ms_list, nant)
            fut_img = None if opts.skip_imaging else ex.submit(timed, "5_imaging", imaging_step, ctx, cal_data,
                                                                ms_list[0], opts)
            if fut_delay is not None:
                fut_delay.result()
            if fut_img is not None and not fut_img.result():
                log.warning("Imaging step failed, but calibration tables may still be valid.")
        if watcher is not None:
            watcher.stop()
        if qa_pool is not None:
            t0 = time.time()
            with qa_pool:
                qa_pool.finalize()
            tim["6_qa_after_imaging"] = time.time() - t0
        if plotter is not None:
            tw = time.time()
            plotter.wait()
            tim["3d_bandpass_plots_wait"] = time.time() - tw
        if fv_future is not None:
            tw = time.time()
            fv_future.result()                       # re-raises a failure of the writer
            fv_pool.shutdown()
            tim["3e_flagversions_wait"] = time.time() - tw
        json.dump({"timings": tim, "bad_antennas": bad, "model_sources": ctx.get("model_sources"),
                   "subbands": {os.path.basename(s["ms"]): s["timings"] for s in subbands},
                   "solve": {os.path.basename(r["ms"]): r["timings"] for r in results}},
                  open(os.path.join(scratch, "fastcal_timings.json"), "w"), indent=1)
        log.info("Step wall times [s]: %s", ", ".join(f"{k} {v:.1f}" for k, v in tim.items()))
    except Exception:
        log.exception("Fast calibration failed")
        ok = False
    finally:
        production.finalize(ctx, ok, skip_cleanup=opts.skip_cleanup, no_move_results=opts.no_move_results)
        if ok and not opts.keep_scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    ctx["success"] = ok
    return ctx
