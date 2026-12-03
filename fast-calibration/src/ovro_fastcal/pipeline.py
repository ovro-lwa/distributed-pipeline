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
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import (_version, applycal, bandpass, caltable, data, flagging, flagversions, model, plots, prepare, production, qa,
               selection, site_config, solvedata)

log = logging.getLogger(__name__)


@dataclass
class Options:
    input_dir: str
    output_base: str
    scratch_dir: str
    nproc: int = 15
    bad_antennas: Optional[List[int]] = None      # None: production MNC lookup
    bad_antennas_source: str = "given list"       # where a given bad_antennas list came from (logged, recorded)
    bad_antennas_log: str = ""                    # replayed production log lines of its lookup (re-logged)
    badants_pythons: Sequence[str] = site_config.BADANTS_PYTHONS   # bad-antenna lookup, first answer used
    skip_mnc_flagging: bool = False
    single_source: Optional[str] = None
    aoflagger_threads: int = 2                    # executable: -j; Python bindings: processes per subband
    aoflagger_python: Optional[str] = site_config.AOFLAGGER_PYTHON  # None: aoflagger executable
    aoflagger_engine: str = "cpu"                 # "gpu": GPU flagging servers (gpu_aoflag), CPU fallback
    aoflagger_engine_reason: str = ""             # why this engine (resolve_aoflagger_engine; logged, recorded)
    aoflag_gpus: Optional[str] = None             # GPU ids of the flagging servers (default: gpu_device)
    aoflag_gpu_path: str = site_config.AOFLAG_GPU_PATH   # sys.path entry with ttcalx_imager.aoflag_gpu
    aoflag_gpu_pin: str = site_config.AOFLAG_GPU_PIN     # source-hash / commit prefix of the accepted kernels
    aoflag_gpu_timeout: float = 600.0             # a subband waits this long for a GPU server, then runs on the CPU
    aoflag_start_timeout: Optional[float] = None  # a starting GPU server is waited for this long (None: module default)
    prepare_mode: str = "direct"                  # "direct": arrays from the input MSs; "ms": build + chgcentre + read
    uvw_engine: str = "chgcentre"                 # direct: new UVW by "chgcentre" -only-uvw (bitwise) or "measures"
    read_threads: int = 1                         # direct: input files read concurrently per subband
    rotate_threads: int = 1                       # direct: numba threads of the phase rotation per subband
    keep_scratch: bool = False
    skip_cleanup: bool = False
    qa_workers: int = 16
    plot_workers: int = 12
    imaging_overrides: Dict = field(default_factory=dict)   # ImagingConfig fields (gpus, gpu_python, ...)
    write_calibrated_ms: bool = False             # also write <subband>_cal.ms (DATA calibrated)
    solver: str = "gpu"                           # CASA-replica solve: "gpu" (gpu_worker) or "cpu" (numba)
    gpu_python: str = sys.executable              # Python with CuPy for the GPU solver
    gpu_device: str = "0"                         # GPU(s) for the solver, e.g. "0,1" (one worker per GPU)
    gpu_workers: int = 1                          # concurrent GPU solver processes
    skip_delay: bool = False
    skip_imaging: bool = False
    skip_qa: bool = False
    no_move_results: bool = False
    cpus: Sequence[int] = tuple(range(24))        # cores of the run (calim: 24-47 belong to the data recorders)
    imager_cpus: Optional[Sequence[int]] = None   # imager's share during imaging; delay, QA, plots get the rest
    side_nice: int = 9                            # added niceness of the work overlapping imaging (delay, QA, plots)
    arrival: Optional["ArrivalOptions"] = None    # start on file arrival (cli --watch) instead of a staged input_dir
    from_stage: str = "prepare"                   # "prepare" (full run) or "solve" (reuse resume_scratch)
    resume_scratch: Optional[str] = None          # scratch run directory of a --keep-scratch run (from_stage solve)
    run_record: Optional[str] = None              # JSON with commit, timings, bad antennas (default: next to scratch)
    timings: Dict[str, float] = field(default_factory=dict)


@dataclass
class ArrivalOptions:
    """Start-on-arrival mode: poll the archive for the scheduler's file choice (arrival.select_files) and
    stage and prepare every subband as soon as its own files are complete; Options.input_dir is the
    staging directory."""
    slow_dir: str                                 # archive root, <slow_dir>/<band>MHz/<date>/<HH>/
    date: str                                     # archive date directory, YYYY-MM-DD
    t0: datetime                                  # scheduler target time (UTC): first files at or after it
    poll_seconds: float = 2.0
    stable_polls: int = 2
    timeout_seconds: float = 3600.0               # give up waiting for missing subbands after this




def side_cpus(opts: Options) -> List[int]:
    """Cores for the work that overlaps imaging (delay, QA, bandpass plots): opts.cpus minus the imager's share."""
    rest = [c for c in opts.cpus if not opts.imager_cpus or c not in set(opts.imager_cpus)]
    return rest or list(opts.cpus)


def _pin_thread(cpus: Optional[Sequence[int]], nice: int = 0) -> None:
    """Restrict the calling thread (and the threads it starts) to `cpus` and lower its priority by `nice`
    (Linux: affinity and niceness are per thread)."""
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(cpus))
    if nice and hasattr(os, "setpriority"):
        tid = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS, tid, min(19, os.getpriority(os.PRIO_PROCESS, tid) + nice))
WORKER_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "KMP_BLOCKTIME": "0",
              "NUMPY_MADVISE_HUGEPAGE": "0"}


def _pool(n: int, extra_env: Optional[Dict[str, str]] = None):
    """Spawned worker pool with single-threaded numeric libraries (no oversubscription across workers);
    `extra_env` is set for the workers only."""
    os.environ.update(WORKER_ENV)
    saved = {k: os.environ.get(k) for k in (extra_env or {})}
    os.environ.update(extra_env or {})
    try:
        return mp.get_context("spawn").Pool(processes=n)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- step 1: per-subband preparation

def _write_casarc(directory: str) -> str:
    """A casarc pointing casacore at site_config.MEASURES_DIRECTORY (chgcentre's measures data)."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "casarc")
    with open(path, "w") as f:
        f.write(f"measures.directory: {site_config.MEASURES_DIRECTORY}\n")
    return path


BAD_ANTENNAS_FILE = "bad_antennas.json"


def _write_json_atomic(path: str, obj: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def wait_bad_antennas(path: str, timeout: float = 900.0, poll: float = 0.05) -> List[int]:
    """The bad-antenna list the main process writes to `path` (after its lookup), waiting for it."""
    deadline = time.time() + timeout
    while not os.path.exists(path):
        if time.time() > deadline:
            raise TimeoutError(f"no bad-antenna list in {path} after {timeout:.0f} s")
        time.sleep(poll)
    with open(path) as f:
        rec = json.load(f)
    if "error" in rec:
        raise RuntimeError(f"bad-antenna lookup failed in the main process: {rec['error']}")
    return [int(a) for a in rec["bad_antennas"]]


def prepare_subband(args) -> Dict:
    """Prepare one subband (worker): phase rotation, antenna flags and AOFlagger; leaves its solve inputs
    and SubbandData directory on the RAM disk.

    flagger["direct"] (``--prepare direct``, prepare_subband_direct): the input MSs are read straight into
    the arrays and rotated there with chgcentre's arithmetic; no concatenated subband MS is built.
    Otherwise (``--prepare ms``) the subband MS is built, rotated with the chgcentre binary (production's
    set_phase_center) and read once.  With the Python AOFlagger (flagger["python"], or the GPU servers) the
    antenna flags are applied to the arrays, the strategy runs on the uncalibrated SubbandData directory and
    the final flags are written back to the MS once; with the executable, flagdata and AOFlagger act on the
    MS and the read follows them.  The bandpass solve inputs (prepare.write_solve_inputs), the flag backups
    that flagdata and applycal save, and the SubbandData directory that applycal calibrates in place all
    come from the same arrays."""
    files, out_ms, spw_id, ctx_obs, bad_ants, flagger = args     # bad_ants: list, or wait_bad_antennas path
    if flagger.get("direct"):
        return prepare_subband_direct(args)
    utils = production.module("pipeline_utils")
    tim: Dict[str, float] = {}
    t = time.time()

    def lap(name: str) -> None:
        nonlocal t
        now = time.time()
        tim[name] = now - t
        t = now

    prepare.build_subband_ms(files, out_ms)
    lap("build")
    if not utils.set_phase_center(out_ms, {"obs_info": ctx_obs}):
        raise RuntimeError(f"chgcentre failed for {out_ms}")
    lap("chgcentre")
    data_dir = out_ms.replace(".ms", "_data")
    if flagger.get("python"):
        cols = prepare.read_subband(out_ms)
        lap("read")
        nflag, stats = _flag_arrays(cols, out_ms, data_dir, spw_id, bad_ants, flagger, lap)
        prepare.write_ms_flags(out_ms, cols["flag"], cols["flag_row"])
    else:
        flagversions.save_subband_flags(out_ms, out_ms.replace(".ms", "_flags_raw"))
        if isinstance(bad_ants, str):
            bad_ants = wait_bad_antennas(bad_ants)
        nflag = flagging.flag_antennas(out_ms, bad_ants)
        lap("flag_ants")
        flagging.run_aoflagger(out_ms, flagger["executable"], flagger["strategy"], flagger["threads"])
        lap("aoflagger")
        cols = prepare.read_subband(out_ms)
        data.SubbandData.from_columns(cols, spw_id, os.path.basename(out_ms)).save(data_dir)
        stats = {}
    return _export_subband(files, out_ms, data_dir, cols, nflag, stats, tim, lap)


def prepare_subband_direct(args) -> Dict:
    """prepare_subband without a concatenated subband MS (``--prepare direct``, worker).

    The subband's input MSs are read straight into the SubbandData arrays (prepare.read_raw_subband),
    rotated to production's phase centre with chgcentre's arithmetic (rephase.rephase_columns; the UVW
    by the chgcentre binary on a metadata-only MS, or by casacore measures), then flagged exactly as in
    prepare_subband.  The subband MS that later steps open for its subtables and the delay step's first
    integration is the first input file with its rows rotated (prepare.write_first_integration_ms),
    written in a thread while the flags are computed."""
    files, out_ms, spw_id, ctx_obs, bad_ants, flagger = args
    opts = flagger["direct"]
    tim: Dict[str, float] = {}
    t = time.time()

    def lap(name: str) -> None:
        nonlocal t
        now = time.time()
        tim[name] = now - t
        t = now

    data_dir = out_ms.replace(".ms", "_data")
    cols = read_and_rephase(files, out_ms, data_dir, ctx_obs, opts, tim, lap)
    solve = prepare.SolveInputWriter(cols, out_ms.replace(".ms", "_solve"))

    def while_flagging():                # the subband MS and the flag-independent half of the solve inputs
        prepare.write_first_integration_ms(files[0], out_ms, cols)
        solve.write_data()

    nflag, stats = _flag_arrays(cols, out_ms, data_dir, spw_id, bad_ants, flagger, lap, while_flagging)
    prepare.write_ms_flags(out_ms, cols["flag"], cols["flag_row"])
    return _export_subband(files, out_ms, data_dir, cols, nflag, stats, tim, lap, solve)


def read_and_rephase(files: Sequence[str], out_ms: str, data_dir: str, ctx_obs: Dict, opts: Dict,
                     tim: Optional[Dict[str, float]] = None, lap=None) -> Dict:
    """The direct preparation's input: the subband's input MSs read into `data_dir` (prepare.read_raw_subband)
    and rotated to the phase centre production's set_phase_center would give chgcentre (rephase).

    The small columns are read first and chgcentre -only-uvw is launched on them; it runs (in its own
    process) while DATA and FLAG are read.  opts: chgcentre (the command production would run, computed
    once by the main process; computed here if absent), read_threads, uvw_engine ("chgcentre" or
    "measures"), rotate_threads."""
    from . import rephase
    lap = lap or (lambda _name: None)
    engine = opts.get("uvw_engine", "chgcentre")
    t0 = time.time()
    cmd = opts.get("chgcentre") or production.chgcentre_command(ctx_obs, out_ms)
    small = prepare.read_raw_small(files)
    job = None
    if cmd is not None and engine == "chgcentre":
        job = rephase.ChgcentreUvw(cmd[0], files[0], small["antenna1"], small["antenna2"], small["time"],
                                   small["uvw"], cmd[2], cmd[3], out_ms.replace(".ms", "_uvw.ms")).start()
    t_start = time.time() - t0
    cols = prepare.read_raw_subband(files, data_dir, threads=opts.get("read_threads", 1), small=small)
    lap("read")
    t0 = time.time()
    if cmd is not None:
        if job is not None:
            uvw = job.result()
        else:
            uvw = rephase.new_uvw(small, cmd[2], cmd[3], files[0], engine=engine,
                                  telescope=prepare.read_telescope_name(files[0]),
                                  antenna_xyz=prepare.read_antenna_positions(files[0]))
        t1 = time.time()
        rephase.apply_rephase(cols, uvw, cmd[2], cmd[3], threads=opts.get("rotate_threads", 1))
        if tim is not None:
            tim.update(rephase_uvw_start=round(t_start, 3), rephase_uvw_wait=round(t1 - t0, 3),
                       rephase_rotate=round(time.time() - t1, 3))
    lap("rephase")
    return cols


def _flag_arrays(cols: Dict, out_ms: str, data_dir: str, spw_id: int, bad_ants, flagger: Dict, lap,
                 while_flagging=None) -> Tuple[int, Dict]:
    """Antenna flags and AOFlagger (Python bindings or GPU servers) on the arrays of one subband, saved as its
    SubbandData directory; cols["flag"] holds the final flags afterwards.  `while_flagging` (a callable)
    runs in a thread while AOFlagger works (it must not depend on the flags).  Returns (antenna-flagged rows,
    AOFlagger statistics)."""
    raw_prefix = flagversions.save_flags(cols["flag"], cols["flag_row"], out_ms.replace(".ms", "_flags_raw"))
    if isinstance(bad_ants, str):
        bad_ants = wait_bad_antennas(bad_ants)
    rows = flagging.antenna_flag_rows(cols["antenna1"], cols["antenna2"], bad_ants)
    cols["flag"][rows] = True
    cols["flag_row"][rows] = True
    nflag = int(rows.sum())
    data.SubbandData.from_columns(cols, spw_id, os.path.basename(out_ms)).save(data_dir)
    if flagger.get("direct"):                 # what the subband MS would hold (CPU solve, calibrated MS)
        for k in prepare.DIRECT_EXTRA_ARRAYS:
            np.save(os.path.join(data_dir, f"{k}.npy"), cols[k])
    lap("flag_ants")
    from concurrent.futures import ThreadPoolExecutor
    side_pool = ThreadPoolExecutor(max_workers=1) if while_flagging else None
    side = side_pool.submit(while_flagging) if side_pool else None
    stats = None
    gpu_error = None
    if flagger.get("gpu_queue"):
        from . import gpu_aoflag
        try:
            stats = gpu_aoflag.flag_on_gpu(flagger["gpu_queue"], os.path.basename(out_ms)[:-3], data_dir,
                                           flagger["strategy"], timeout=flagger.get("gpu_timeout", 600.0),
                                           start_timeout=flagger.get("gpu_start_timeout"))
        except gpu_aoflag.GpuFlagUnavailable as e:
            gpu_error = str(e)
            log.warning("%s: GPU AOFlagger unavailable (%s); the CPU AOFlagger runs (same flags)",
                        os.path.basename(out_ms), gpu_error)
            # the CPU run starts from the antenna-flagged state, rebuilt from the raw backup (a failed server
            # may have written part of flag.npy, and cols["flag"] may map it); a new file, never a write into
            # the one a withdrawn GPU request may still have mapped
            start = np.load(f"{raw_prefix}.flag.npy")
            start[rows] = True
            gpu_aoflag.restore_flags(data_dir, start)
    if stats is None:
        stats = flagging.run_aoflagger_python(data_dir, flagger["python"], flagger["strategy"], flagger["threads"])
        stats["engine"] = "cpu"
        if flagger.get("gpu_queue"):
            stats["gpu_fallback"] = gpu_error
    cols["flag"] = np.load(os.path.join(data_dir, "flag.npy"))
    lap("aoflagger")
    if side is not None:
        side.result()
        side_pool.shutdown()
        lap("export_wait")
    return nflag, stats


def _export_subband(files: Sequence[str], out_ms: str, data_dir: str, cols: Dict, nflag: int, stats: Dict,
                    tim: Dict[str, float], lap, solve: Optional["prepare.SolveInputWriter"] = None) -> Dict:
    """Flag backup before applycal and bandpass solve inputs of one prepared subband (completing `solve` if
    its first pass ran during the flagging); its result record."""
    flagversions.save_flags(cols["flag"], cols["flag_row"], out_ms.replace(".ms", "_flags_preapply"))
    if solve is not None:
        solve_dir = solve.finish(cols["flag"])
    else:
        solve_dir = prepare.write_solve_inputs(cols, out_ms.replace(".ms", "_solve"))
    lap("export")
    return {"ms": out_ms, "files": sorted(os.path.basename(f.rstrip("/")) for f in files),
            "solve_dir": solve_dir, "data_dir": data_dir, "freqs": cols["freqs"],
            "times": np.unique(cols["time"]), "n_rows_antflag": nflag, "aoflagger": stats, "timings": tim}


def stage_and_prepare_subband(args) -> Dict:
    """Stage one band's archive files into the input directory, then prepare_subband (worker, arrival mode)."""
    from . import arrival
    archive_files, input_dir, rest = args[0], args[1], args[2:]
    t0 = time.time()
    arrival.stage_files([Path(f) for f in archive_files], Path(input_dir))
    staged = [os.path.join(input_dir, arrival.staged_name(f)) for f in archive_files]
    out = prepare_subband((staged,) + tuple(rest))
    out["timings"] = {"stage": time.time() - t0 - sum(out["timings"].values()), **out["timings"]}
    out["prepared_at"] = time.time()
    return out


def resolve_bad_antennas(ctx: Dict, opts: Options) -> List[int]:
    if opts.bad_antennas is not None:
        ctx["bad_antennas_source"] = opts.bad_antennas_source
        if opts.bad_antennas_log:
            # verbatim, so that the QA report's run summary quotes the same lookup messages as production's
            log.info("Bad-antenna lookup as logged by the production run:\n%s", opts.bad_antennas_log)
        log.info("Bad antennas (%s): %s", opts.bad_antennas_source, sorted(set(opts.bad_antennas)))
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
    # add_sky_model names the file <YYYYMMDD>_LST_<lst>_model.cl with the date of the model epoch (the
    # integration nearest the midpoint), which can differ from the midpoint's date
    pattern = re.compile(rf"^\d{{8}}_LST_{re.escape(str(ctx['obs_info']['lst_hour']))}_model\.cl$")
    found = [f for f in os.listdir(ctx["qa_dir"]) if pattern.match(f)]
    if len(found) != 1:
        raise RuntimeError(f"Sky model step: expected one <date>_LST_<lst>_model.cl in {ctx['qa_dir']}, found {found}")
    return model.read_component_list(os.path.join(ctx["qa_dir"], found[0]))


# ---------------------------------------------------------------- step 3: bandpass

def solve_subband(args) -> Dict:
    """Model prediction, CASA's model division and time averaging, and the CASA-replica solve for one
    subband (worker, --solver cpu)."""
    ms, data_dir, sources, uvrange, nant, refant, minsnr = args
    t0 = time.time()
    v = prepare.read_visibilities(ms, data_dir)
    t1 = time.time()
    ra0, dec0 = v["phase_dir"]
    mdl = model.predict(sources, v["uvw"], v["freqs"], ra0, dec0)
    t2 = time.time()
    sel = selection.select_rows(v["uvw"], v["ref_freq"], uvrange)
    keep = sel | (v["antenna1"] == v["antenna2"])
    sd = solvedata.average_spw(v["data"][keep], mdl[keep], v["flag"][keep], solvedata.weights_from_sigma(v["sigma"][keep]),
                               v["antenna1"][keep], v["antenna2"][keep], v["time"][keep],
                               v["time_centroid"][keep], nant)
    t3 = time.time()
    sol = bandpass.solve_spw(sd["vis"], sd["model"], sd["w"], sd["a1"], sd["a2"], nant, refant, minsnr=minsnr)
    t4 = time.time()
    return {"ms": ms, "cparam": sol["cparam"], "flag": sol["flag"], "paramerr": sol["paramerr"], "snr": sol["snr"],
            "time": sd["time"], "ant_xyz": v["ant_xyz"], "info": sol["info"],
            "timings": {"read": t1 - t0, "model": t2 - t1, "average": t3 - t2, "solve": t4 - t3}}


def bandpass_flagging(ctx: Dict, bp_path: str) -> Optional[str]:
    """Production run_bandpass_flagging without its plots (plots.BandpassPlots draws them in the background)."""
    bpc = production.module("bandpass_calibration")
    saved = bpc.PLOTTING_AVAILABLE
    bpc.PLOTTING_AVAILABLE = False
    try:
        return bpc.run_bandpass_flagging(bp_path, ctx["tables_dir"], ctx)
    finally:
        bpc.PLOTTING_AVAILABLE = saved


class ScratchCleaner(threading.Thread):
    """Removes scratch directories in the background at the lowest priority, as soon as the pipeline no
    longer needs them, so that freeing tens of GB of RAM-disk pages overlaps the remaining steps
    instead of following them.  Disabled (remove() ignored) when the scratch directory is kept."""

    def __init__(self, enabled: bool):
        super().__init__(name="scratch-cleaner", daemon=True)
        self.enabled = enabled
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        if enabled:
            self.start()

    def remove(self, paths: Sequence[Optional[str]]) -> None:
        if self.enabled:
            for p in paths:
                if p:
                    self._queue.put(p)

    def run(self) -> None:
        _pin_thread(None, 19)
        while True:
            path = self._queue.get()
            if path is None:
                return
            shutil.rmtree(path, ignore_errors=True)

    def close(self) -> None:
        if self.enabled and self.is_alive():
            self._queue.put(None)
            self.join()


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
        req = {"inputs": [solve_dirs[i] for i in idx], "uvrange": uvrange, "nant": nant,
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
    """Refant phasing (all SPWs, bandpass.apply_refant) and the .B table (production name and location)."""
    params, flags, used = bandpass.apply_refant([r["cparam"] for r in results], [r["flag"] for r in results],
                                                results[0]["ant_xyz"], refant)
    for spw, u in enumerate(used):
        if u is None:
            log.warning("SPW %d: no antenna with unflagged solutions in every polarisation to reference to; "
                        "all its solutions flagged (CASA applyRefAnt)", spw)
        elif u != refant:
            log.info("SPW %d: refant %d flagged, using alternate refant %d", spw, refant, u)
    sols = caltable.Solutions(spw_ids=np.arange(len(results)), times=np.array([r["time"] for r in results]),
                              param=np.stack(params), paramerr=np.stack([r["paramerr"] for r in results]),
                              snr=np.stack([r["snr"] for r in results]), flag=np.stack(flags),
                              antenna2=np.array([-1 if u is None else u for u in used], np.int32))
    path = os.path.join(ctx["tables_dir"], f"calibration_{ctx['obs_info']['obs_date']}_{ctx['obs_info']['lst_hour']}.B")
    caltable.write_caltable(path, sols, subband_ms[0], [os.path.join(m, "SPECTRAL_WINDOW") for m in subband_ms],
                            "B Jones", os.path.basename(ctx["concat_ms"]))
    log.info("Wrote %s (refant used per spw: %s)", path, used)
    return path


def apply_subband(args) -> Dict:
    """applycal of the .B(.flagged) table to one subband's data directory, in place, and its entry of the
    imager's Stokes-I set (`stokes_i`, None: none) while the data are in memory (worker)."""
    ms, data_dir, table_path, spw, calibrated_ms, stokes_i, ms_files = args
    from casacore.tables import table
    t0 = time.time()
    t = table(table_path, ack=False)
    q = t.query(f"SPECTRAL_WINDOW_ID=={spw}", sortlist="ANTENNA1")
    cp, fl = q.getcol("CPARAM"), q.getcol("FLAG")
    t.close()
    s = table(os.path.join(table_path, "SPECTRAL_WINDOW"), ack=False)
    sol_freq = s.getcell("CHAN_FREQ", spw)
    s.close()
    with open(os.path.join(data_dir, "meta.json")) as f:
        freqs = np.asarray(json.load(f)["freqs"])
    J, bad = applycal.jones_at(cp, fl, sol_freq, freqs)
    n = applycal.apply_to_subband_data(data_dir, ms, J, bad, calibrated_ms, ms_files)
    if stokes_i:
        from . import _msread
        _msread.convert_subband_data(data.SubbandData.load(data_dir), stokes_i)
    return {"data": data_dir, "new_flags": n, "seconds": time.time() - t0}


# ---------------------------------------------------------------- driver

class RecordBuffer(logging.Handler):
    """Keeps the log records of a step that runs before the production log file exists."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.records: List[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def write_to_production_log(records: Sequence[logging.LogRecord]) -> None:
    """Write earlier records to the production log file only (the console already showed them)."""
    for h in logging.getLogger("OVRO_Pipeline").handlers:
        if isinstance(h, logging.FileHandler):
            for r in records:
                if r.levelno >= h.level:
                    h.handle(r)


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


def delay_step(ctx: Dict, sources: Sequence[model.PointSource], ms_list: Sequence[str], nant: int,
               cpus: Optional[Sequence[int]] = None, nice: int = 0) -> None:
    """Step 4: K diagnostic on the first integration of DATA (with the applycal flags), on `cpus`, at
    `nice` lower priority (it runs alongside imaging and is not on the critical path)."""
    _pin_thread(cpus, nice)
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


def _stokes_entry(stokes_dir: str, index: int) -> str:
    from ._msread import stokes_i_entry
    os.makedirs(stokes_dir, exist_ok=True)
    return stokes_i_entry(stokes_dir, index)


def imaging_step(ctx: Dict, cal_data: Sequence[str], metadata_ms: str, opts: Options,
                 stokes_i_set: Optional[str] = None) -> bool:
    """Step 5: production's QA images from the calibrated subband data (data.SubbandData directories).

    With opts.imager_cpus the imager processes and the Stokes-I conversion (this thread) run on that
    share, so the CPU parts of imaging are not slowed by the delay step, QA and plots."""
    from . import imaging
    _pin_thread(opts.imager_cpus)
    config = imaging.ImagingConfig.from_production(**opts.imaging_overrides)
    obs = ctx["obs_info"]
    res = imaging.run_imaging(cal_data, Path(ctx["website_dir"]), date_str=obs["obs_date"], lst_str=obs["lst_hour"],
                              config=config, sources=ctx.get("model_sources"), metadata_ms=metadata_ms,
                              stokes_i_set=stokes_i_set)
    return bool(res.get("success"))


PREPARED_FILE = "prepared.json"


def save_prepared(scratch: str, subbands: Sequence[Dict], bad: Sequence[int], bad_source: Optional[str],
                  t_flagdata: float) -> str:
    """Record the preparation results in the scratch directory (for --from-stage solve)."""
    keep = ("ms", "files", "solve_dir", "data_dir", "n_rows_antflag", "timings")
    rec = {"subbands": [dict({k: s[k] for k in keep if k in s}, freqs=np.asarray(s["freqs"]).tolist(),
                             times=np.asarray(s["times"]).tolist()) for s in subbands],
           "bad_antennas": list(bad), "bad_antennas_source": bad_source, "t_flagdata": t_flagdata}
    path = os.path.join(scratch, PREPARED_FILE)
    with open(path, "w") as f:
        json.dump(rec, f)
    return path


def restore_uncalibrated(args) -> str:
    """Rebuild one subband's data directory as the preparation left it (worker, --from-stage solve).

    applycal calibrates the directory in place and adds its flags to the MS; DATA of the MS is
    unchanged and the flags before applycal are kept as the flag backup, so both are restored.  A direct
    preparation's MS holds only the first integration: the data are read and rotated again from `files`."""
    ms, data_dir, spw_id, files, ctx_obs, direct = args
    from casacore.tables import table
    prefix = ms.replace(".ms", "_flags_preapply")
    with table(ms, ack=False) as t:
        partial = t.nrows() < np.load(os.path.join(data_dir, "time.npy"), mmap_mode="r").shape[0]
    if partial:      # direct preparation: the visibilities are read and rotated again from the input files
        shutil.rmtree(data_dir, ignore_errors=True)
        cols = read_and_rephase(files, ms, data_dir, ctx_obs, direct or {})
        cols["flag"][:] = np.load(f"{prefix}.flag.npy")
        cols["flag_row"] = np.load(f"{prefix}.flag_row.npy")
        for k in prepare.DIRECT_EXTRA_ARRAYS:
            np.save(os.path.join(data_dir, f"{k}.npy"), cols[k])
    else:
        cols = prepare.read_subband(ms)
        cols["flag"], cols["flag_row"] = np.load(f"{prefix}.flag.npy"), np.load(f"{prefix}.flag_row.npy")
        shutil.rmtree(data_dir, ignore_errors=True)
    prepare.write_ms_flags(ms, cols["flag"], cols["flag_row"])
    return data.SubbandData.from_columns(cols, spw_id, os.path.basename(ms)).save(data_dir)


def load_prepared(scratch: str, pool, groups: Optional[Dict[str, List[str]]] = None, obs_info: Optional[Dict] = None,
                  opts: Optional["Options"] = None) -> Dict:
    """Preparation results of a kept scratch directory, with the data directories made uncalibrated again
    (`groups`, `obs_info`: the input files per subband and the observation, for a direct preparation)."""
    with open(os.path.join(scratch, PREPARED_FILE)) as f:
        rec = json.load(f)
    subbands = rec["subbands"]
    for s in subbands:
        s["freqs"], s["times"] = np.asarray(s["freqs"]), np.asarray(s["times"])
    calibrated = []
    for i, s in enumerate(subbands):
        with open(os.path.join(s["data_dir"], "meta.json")) as f:
            if json.load(f).get("calibrated"):
                calibrated.append((s["ms"], s["data_dir"], i, list(groups.values())[i] if groups else [], obs_info,
                                   _direct_options(opts) if opts else None))
    if calibrated:
        log.info("Restoring %d calibrated data directories to their state before applycal", len(calibrated))
        pool.map(restore_uncalibrated, calibrated)
    rec["subbands"] = subbands
    return rec


def _prepare_jobs(groups: Dict[str, List[str]], scratch: str, obs: Dict, bad, opts: Options,
                  cfg) -> List[tuple]:
    """prepare_subband arguments per subband (SPW id = position in frequency order); `bad` is the
    bad-antenna list or the file the main process will write it to."""
    bad = bad if isinstance(bad, str) else list(bad)
    flagger = _flagger(opts, cfg, obs)
    return [(files, os.path.join(scratch, f"{sb}.ms"), i, obs, bad, flagger)
            for i, (sb, files) in enumerate(groups.items())]


def _flagger(opts: Options, cfg, obs: Optional[Dict] = None) -> Dict:
    """Preparation settings for prepare_subband: AOFlagger (production executable and strategy from
    pipeline_config) and, for the direct preparation, its options with the chgcentre command of `obs`."""
    return {"executable": cfg.AOFLAGGER_EXECUTABLE, "strategy": cfg.AOFLAGGER_STRATEGY_PATH,
            "threads": opts.aoflagger_threads, "python": opts.aoflagger_python,
            "gpu_queue": getattr(opts, "_aoflag_queue", None), "gpu_timeout": opts.aoflag_gpu_timeout,
            "gpu_start_timeout": opts.aoflag_start_timeout, "direct": _direct_options(opts, obs)}


def _direct_options(opts: Options, obs: Optional[Dict] = None) -> Optional[Dict]:
    """Settings of the direct preparation (prepare_subband_direct), or None for the MS path.  The direct path
    needs the array-based AOFlagger (Python bindings or GPU servers); with the aoflagger executable, which
    works on an MS, the MS path is used.  With `obs` the chgcentre command production would run is computed
    here once (it depends only on the observation) instead of in every worker."""
    if opts.prepare_mode != "direct" or not opts.aoflagger_python:
        return None
    out = {"uvw_engine": opts.uvw_engine, "read_threads": opts.read_threads, "rotate_threads": opts.rotate_threads}
    if obs is not None:
        out["chgcentre"] = production.chgcentre_command(obs)
    return out


def resolve_aoflagger_engine(requested: str, gpu_python: Optional[str], aoflag_gpu_path: str,
                             aoflagger_python: Optional[str]) -> Tuple[str, str]:
    """The AOFlagger engine of a run ("gpu" or "cpu") and the reason, from --aoflagger-engine.

    auto (the command line's default): the GPU when a GPU environment is given, i.e. a GPU Python
    (--gpu-python) and the GPU AOFlagger kernels (--aoflag-gpu-path or OVRO_FASTCAL_AOFLAG_GPU_PATH); the
    CPU otherwise.  The GPU engine works on the arrays that the AOFlagger Python bindings would flag, so
    with the aoflagger executable (--aoflagger-python '') the engine is the CPU whatever was asked.  The GPU
    engine falls back to the CPU per subband (same flags) when its servers are not available."""
    if not aoflagger_python:
        return "cpu", "aoflagger executable on each subband MS (--aoflagger-python '')"
    if requested in ("cpu", "gpu"):
        return requested, f"--aoflagger-engine {requested}"
    if requested != "auto":
        raise ValueError(f"unknown AOFlagger engine {requested!r}")
    missing = [name for name, v in (("--gpu-python", gpu_python), ("--aoflag-gpu-path", aoflag_gpu_path)) if not v]
    if missing:
        return "cpu", f"auto: no GPU environment ({', '.join(missing)} not given)"
    return "gpu", "auto: GPU environment given (--gpu-python, --aoflag-gpu-path)"


def run_configuration(opts: Options) -> Dict:
    """The choices that change how a run works (not its products): AOFlagger engine and its kernels, the
    preparation path and the full-sky w bins.  Logged to run.log and kept in the run record."""
    from . import imaging
    direct = _direct_options(opts)
    out: Dict = {"aoflagger_engine": opts.aoflagger_engine,
                 "aoflagger_engine_reason": opts.aoflagger_engine_reason or "Options.aoflagger_engine"}
    if opts.aoflagger_engine == "gpu":
        out.update(aoflag_gpu_path=opts.aoflag_gpu_path or "the GPU Python's ttcalx_imager",
                   aoflag_gpu_pin=opts.aoflag_gpu_pin or None,
                   aoflag_gpus=str(opts.aoflag_gpus or opts.gpu_device))
    out["prepare"] = "direct" if direct else "ms"
    if direct:
        out.update(uvw_engine=opts.uvw_engine, read_threads=opts.read_threads, rotate_threads=opts.rotate_threads)
    elif opts.prepare_mode == "direct":
        out["prepare_reason"] = "the aoflagger executable works on subband MSs (--aoflagger-python '')"
    out["fullsky_w_bins"] = int(opts.imaging_overrides.get("fullsky_w_bins", imaging.ImagingConfig.fullsky_w_bins))
    return out


def _log_configuration(conf: Dict) -> None:
    eng = f"AOFlagger engine {conf['aoflagger_engine']} ({conf['aoflagger_engine_reason']})"
    if conf["aoflagger_engine"] == "gpu":
        eng += (f", GPU(s) {conf['aoflag_gpus']}, kernels from {conf['aoflag_gpu_path']}, "
                f"kernel pin {conf['aoflag_gpu_pin'] or 'none'}")
    prep = f"preparation {conf['prepare']}"
    if conf["prepare"] == "direct":
        prep += f" (UVW engine {conf['uvw_engine']})"
    elif conf.get("prepare_reason"):
        prep += f" ({conf['prepare_reason']})"
    log.info("Configuration: %s; %s; full-sky w bins %d", eng, prep, conf["fullsky_w_bins"])


class GpuFlaggers:
    """The GPU flagging servers of --aoflagger-engine gpu (gpu_aoflag.serve), one per GPU, for the duration of
    the preparation.  They start before the first subband is ready (CUDA, kernels and work buffers are then
    warm; subbands that arrive earlier wait for them), share a file queue in the scratch directory and are
    stopped once every subband is prepared, so the GPU solver and the imager get the devices' memory back."""

    def __init__(self, opts: Options, scratch: str, strategy: str):
        from . import gpu_aoflag
        self.queue = os.path.join(scratch, "aoflag_gpu_queue")
        shutil.rmtree(self.queue, ignore_errors=True)
        os.makedirs(self.queue)
        self.devices = [d.strip() for d in str(opts.aoflag_gpus or opts.gpu_device).split(",") if d.strip()]
        cache = opts.imaging_overrides.get("scratch_dir") or os.path.join(scratch, "gpucache")
        self.logs = {d: os.path.join(scratch, f"aoflag_gpu_{d}.log") for d in self.devices}
        self.procs = []
        for d in self.devices:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=d, **WORKER_ENV,
                       PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       CUPY_CACHE_DIR=os.path.join(cache, "cupy"),
                       AOFLAG_GPU_CACHE_DIR=os.path.join(cache, "aoflag_gpu"))
            out = open(self.logs[d], "w")
            p = subprocess.Popen(
                [opts.gpu_python, "-m", "ovro_fastcal.gpu_aoflag", "serve", self.queue, d, strategy,
                 opts.aoflag_gpu_path, opts.aoflag_gpu_pin or ""], env=env, stdout=out, stderr=subprocess.STDOUT)
            # at once, not after the server's imports: workers ready before then queue instead of falling back
            gpu_aoflag.write_starting_marker(self.queue, d, p.pid)
            self.procs.append((d, out, p))
        log.info("GPU AOFlagger servers on GPU(s) %s, queue %s, kernels from %s%s", ",".join(self.devices),
                 self.queue, opts.aoflag_gpu_path or "the GPU Python's ttcalx_imager",
                 f", pin {opts.aoflag_gpu_pin}" if opts.aoflag_gpu_pin else "")
        self._halt = threading.Event()
        self._reaper = threading.Thread(target=self._reap, name="aoflag-gpu-reaper", daemon=True)
        self._reaper.start()

    def _reap(self, interval: float = 0.5) -> None:
        """Reap servers that exit before stop() (no zombie looks alive to the workers), remove their
        .starting and .alive markers and log it: the workers then fall back to the CPU AOFlagger at once."""
        from . import gpu_aoflag
        reported = set()
        while not self._halt.wait(interval):
            for d, _out, p in list(self.procs):
                if d not in reported and p.poll() is not None:
                    reported.add(d)
                    for suffix in (gpu_aoflag.STARTING, gpu_aoflag.ALIVE):
                        try:
                            os.remove(os.path.join(self.queue, f"server_{d}{suffix}"))
                        except OSError:
                            pass
                    log.warning("GPU AOFlagger server on GPU %s exited early (code %s); see %s",
                                d, p.returncode, self.logs[d])

    def servers(self) -> List[Dict]:
        """Each server's record (server_<d>.json: device, pid, kernels' provenance or the error)."""
        out = []
        for d in self.devices:
            try:
                with open(os.path.join(self.queue, f"server_{d}.json")) as f:
                    out.append(json.load(f))
            except (OSError, ValueError):
                out.append({"device": d, "error": "no server record (did not start)"})
        return out

    def stop(self, timeout: float = 60.0) -> List[Dict]:
        """Stop the servers; their status lines go to the run log; returns servers()."""
        self._halt.set()
        open(os.path.join(self.queue, "stop"), "w").close()
        for d, out, p in self.procs:
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            out.close()
            try:
                with open(self.logs[d]) as f:
                    lines = [ln.rstrip() for ln in f if "GPU_AOFLAG ready" in ln or "GPU_AOFLAG stop" in ln
                             or "unavailable" in ln or "Error" in ln]
            except OSError:
                lines = []
            for ln in lines[-20:]:
                log.info("GPU AOFlagger server %s (exit %s): %s", d, p.returncode, ln)
        self.procs = []
        return self.servers()


def aoflagger_summary(engine: str, subbands: Sequence[Dict], servers: Optional[List[Dict]] = None) -> Dict:
    """The run record's AOFlagger section: engine requested, per subband the engine that ran (and why the CPU
    ran when the GPU was requested), the GPU servers with their kernels' provenance.  Fallbacks are logged."""
    per = {}
    for s in subbands:
        st = s.get("aoflagger") or {}
        name = os.path.basename(s.get("ms", "?"))
        per[name] = {k: st[k] for k in ("engine", "gpu_fallback", "seconds", "wait_s", "device") if k in st}
    rec: Dict = {"engine": engine, "subbands": per}
    if servers is not None:
        rec["servers"] = servers
    if engine == "gpu":
        fell = {k: v.get("gpu_fallback") for k, v in per.items() if v.get("engine") != "gpu"}
        for k, why in fell.items():
            log.warning("AOFlagger %s ran on the CPU: %s", k, why)
        kern = next((sv["kernels"] for sv in (servers or []) if "kernels" in sv), {})
        log.info("AOFlagger engine gpu: %d / %d subbands on the GPU; kernels %s (source %s, commit %s)",
                 len(per) - len(fell), len(per), kern.get("module"), str(kern.get("source_sha256"))[:12],
                 kern.get("git_commit"))
    return rec


def prepare_on_arrival(opts: Options, scratch: str, pool) -> Dict:
    """Arrival mode: stage and prepare every subband as soon as its files are complete in the archive.

    The phase centre (zenith at the observation midpoint) and the bad-antenna lookup need the
    midpoint, which production derives from the names of all input files; here it is taken from the
    first complete subband (all subbands share the integration timestamps) and checked against the
    full input in adopt_arrival.  Returns the subband results and the arrival timeline."""
    from . import arrival
    utils = production.module("pipeline_utils")
    cfg = production.module("pipeline_config")
    a = opts.arrival
    os.makedirs(opts.input_dir, exist_ok=True)
    os.makedirs(scratch, exist_ok=True)
    state: Dict = {"obs": None, "bad": None, "ctx": {}, "t_flagdata": None}
    pending: Dict[int, object] = {}
    t_start = time.time()

    def on_ready(band: int, files: List[Path]) -> None:
        if state["obs"] is None:
            staged = [os.path.join(opts.input_dir, arrival.staged_name(f)) for f in files]
            state["obs"] = utils.analyze_observation_metadata(staged)
            state["ctx"] = {"obs_info": state["obs"]}
            # the production log file does not exist yet: keep the lookup's records for it (run())
            pkg = logging.getLogger("ovro_fastcal")
            buf = RecordBuffer()
            pkg.addHandler(buf)
            try:
                state["bad"] = resolve_bad_antennas(state["ctx"], opts)
            finally:
                pkg.removeHandler(buf)
            state["bad_log"] = buf.records
            state["t_flagdata"] = time.time()
            state["flagger"] = _flagger(opts, cfg, state["obs"])
            log.info("Arrival: provisional midpoint %s from %d MHz; bad antennas (%d): %s",
                     state["obs"]["obs_mid_time"].isot, band, len(state["bad"]), state["bad"])
        expected = watcher.expected_bands()
        spw = sorted(expected).index(band) if band in expected else len(expected)
        job = ([str(f) for f in files], opts.input_dir, os.path.join(scratch, f"{band}MHz.ms"), spw, state["obs"],
               state["bad"], state["flagger"])
        pending[band] = pool.apply_async(stage_and_prepare_subband, (job,))

    watcher = arrival.ArrivalWatcher(a.slow_dir, a.date, a.t0, on_ready, poll_seconds=a.poll_seconds,
                                     stable_polls=a.stable_polls)
    ready = watcher.run(deadline=t_start + a.timeout_seconds)
    t_all_ready = time.time()
    results = {band: pending[band].get() for band in sorted(pending)}
    if not results:
        raise RuntimeError("Arrival mode: no subband became ready")
    return {"subbands": results, "obs": state["obs"], "bad": state["bad"], "t_flagdata": state["t_flagdata"],
            "bad_source": state["ctx"].get("bad_antennas_source"), "bad_log": state.get("bad_log", []),
            "timeline": {"start": t_start, "ready": {b: watcher.ready_at[b] for b in ready},
                         "all_ready": t_all_ready, "prepared": {b: r["prepared_at"] for b, r in results.items()},
                         "all_prepared": time.time()}}


def adopt_arrival(ctx: Dict, pre: Dict, groups: Dict[str, List[str]], scratch: str, opts: Options,
                  pool) -> List[Dict]:
    """Check the arrival-mode preparation against the full context; redo the preparation if they differ."""
    cfg = production.module("pipeline_config")
    subbands = [pre["subbands"][b] for b in sorted(pre["subbands"])]
    same_files = [s["files"] for s in subbands] == [sorted(os.path.basename(f) for f in files)
                                                     for files in groups.values()]
    same_mid = pre["obs"]["obs_mid_time"].isot == ctx["obs_info"]["obs_mid_time"].isot
    if same_files and same_mid:
        return subbands
    log.warning("Arrival-mode preparation does not match the full input (midpoint %s vs %s, files %s); "
                "preparing all subbands again.", pre["obs"]["obs_mid_time"].isot,
                ctx["obs_info"]["obs_mid_time"].isot, "same" if same_files else "differ")
    return pool.map(prepare_subband, _prepare_jobs(groups, scratch, ctx["obs_info"], ctx["bad_antennas"], opts, cfg))


def run(opts: Options) -> Dict:
    """Run the pipeline on opts.input_dir; returns the production-style context (plus 'success')."""
    utils = production.module("pipeline_utils")
    cfg = production.module("pipeline_config")
    tim = opts.timings
    resume = opts.from_stage == "solve"
    if resume and not opts.resume_scratch:
        raise ValueError("from_stage 'solve' needs resume_scratch (a --keep-scratch run's scratch directory)")
    if resume:
        scratch = opts.resume_scratch
    else:
        os.makedirs(opts.scratch_dir, exist_ok=True)
        scratch = tempfile.mkdtemp(prefix=time.strftime("%Y%m%d_%H%M%S_"), dir=opts.scratch_dir)
    commit = _version.commit()
    log.info("ovro_fastcal commit %s; scratch %s", commit, scratch)
    pre = None
    flaggers = None
    aoflag_servers = None
    if opts.aoflagger_engine == "gpu" and not resume and opts.aoflagger_python:
        flaggers = GpuFlaggers(opts, scratch, production.module("pipeline_config").AOFLAGGER_STRATEGY_PATH)
        opts._aoflag_queue = flaggers.queue
    worker_env = None
    if _direct_options(opts) and opts.uvw_engine == "measures":
        # casacore's measures data of chgcentre for the workers' UVW (the CASA environment's own are stale)
        worker_env = {"CASARCFILES": opts.imaging_overrides.get("extra_env", {}).get("CASARCFILES")
                      or _write_casarc(scratch)}
    workers = _pool(opts.nproc, worker_env)   # preparation, (CPU solve) and applycal workers, spawned once
    if opts.arrival is not None:
        try:
            pre = prepare_on_arrival(opts, scratch, workers)
        except BaseException:
            workers.terminate()
            if flaggers is not None:
                flaggers.stop()
            raise
        tl = pre["timeline"]
        tim["0_arrival_to_all_ready"] = tl["all_ready"] - tl["start"]
        tim["1_data_preparation_after_all_ready"] = tl["all_prepared"] - tl["all_ready"]
    ctx = utils.initialize_context(opts.input_dir, opts.output_base, str(production.VENDOR_DIR))
    _share_production_log_handlers()
    log.info("ovro_fastcal commit %s", commit)
    conf = run_configuration(opts)
    _log_configuration(conf)
    casarc = opts.imaging_overrides.get("extra_env", {}).get("CASARCFILES")
    if casarc:
        log.info("Imager casarc %s: %s", casarc, open(casarc).read().strip() if os.path.isfile(casarc) else "missing")
    ok = True
    plotter = None
    fv_future = None
    cleaner = ScratchCleaner(enabled=not opts.keep_scratch and not resume)
    try:
        ctx["antenna_mapping"] = utils.load_antenna_mapping()
        groups = prepare.group_by_subband(ctx["obs_info"]["ms_files"])
        os.makedirs(scratch, exist_ok=True)
        prepared = load_prepared(scratch, workers, groups, ctx["obs_info"], opts) if resume else None
        t0 = time.time()
        if prepared is not None:
            bad, t_flagdata = prepared["bad_antennas"], prepared["t_flagdata"]
            ctx["bad_antennas_source"] = prepared["bad_antennas_source"]
            subbands = prepared["subbands"]
            if [s["files"] for s in subbands] != [sorted(os.path.basename(f) for f in fl) for fl in groups.values()]:
                raise RuntimeError(f"{scratch} was prepared from other input files than {opts.input_dir}")
            log.info("Preparation reused from %s", scratch)
        elif pre is not None:
            write_to_production_log(pre["bad_log"])
            bad, t_flagdata = pre["bad"], pre["t_flagdata"]
            ctx["bad_antennas_source"] = pre["bad_source"]
            ctx["bad_antennas"] = bad
            subbands = adopt_arrival(ctx, pre, groups, scratch, opts, workers)
            tl = pre["timeline"]
            log.info("Arrival mode: subbands ready at +%s s, all ready +%.1f s, all prepared +%.1f s after start",
                     ", ".join(f"{b}:{t - tl['start']:.0f}" for b, t in sorted(tl["ready"].items())),
                     tl["all_ready"] - tl["start"], tl["all_prepared"] - tl["start"])
        else:
            # the bad-antenna lookup (seconds) overlaps the build and chgcentre of the subband MSs; the
            # workers wait for its answer in bad_file before flagging
            bad_file = os.path.join(scratch, BAD_ANTENNAS_FILE)
            pending = workers.map_async(prepare_subband,
                                        _prepare_jobs(groups, scratch, ctx["obs_info"], bad_file, opts, cfg))
            try:
                bad = resolve_bad_antennas(ctx, opts)
            except BaseException as exc:
                _write_json_atomic(bad_file, {"error": f"{type(exc).__name__}: {exc}"})
                raise
            t_flagdata = time.time()
            _write_json_atomic(bad_file, {"bad_antennas": list(bad)})
            subbands = pending.get()
        if flaggers is not None:             # the solver and the imager get the GPUs' memory back
            aoflag_servers = flaggers.stop()
            flaggers = None
        aoflag_rec = (aoflagger_summary(opts.aoflagger_engine, subbands, aoflag_servers)
                      if prepared is None else None)      # reused: the earlier run's record has it
        log.info("Bad antennas (%d): %s", len(bad), bad)
        ctx["bad_antennas"] = bad
        ms_list = [s["ms"] for s in subbands]
        tim["1_data_preparation"] = time.time() - t0
        if opts.keep_scratch and not resume:
            save_prepared(scratch, subbands, bad, ctx.get("bad_antennas_source"), t_flagdata)
        steps = list(subbands[0].get("timings", {}))
        log.info("Preparation per subband [s], median / max: %s", ", ".join(
            f"{k} {np.median([s['timings'][k] for s in subbands]):.1f} / "
            f"{max(s['timings'][k] for s in subbands):.1f}" for k in steps))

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
            jobs = [(m, s["data_dir"], sources, uvrange, nant, refant, cfg.BANDPASS_MIN_SNR)
                    for m, s in zip(ms_list, subbands)]
            results = workers.map(solve_subband, jobs)
        tim["3a_bandpass_solve"] = time.time() - t0
        cleaner.remove([s["solve_dir"] for s in subbands])
        t0 = time.time()
        bp_path = write_bandpass(ctx, results, ms_list, refant)
        tim["3a_bandpass_table_write"] = time.time() - t0

        t0 = time.time()
        flagged = bandpass_flagging(ctx, bp_path)
        if flagged and os.path.exists(flagged):
            table_to_apply = flagged
            log.info("Using flagged bandpass table for application: %s", os.path.basename(flagged))
            ctx["calibration_tables"]["bandpass_flagged"] = flagged
            plotter = plots.BandpassPlots(bp_path, flagged, ctx, n_workers=opts.plot_workers,
                                           cpus=side_cpus(opts), nice=opts.side_nice).start()
        else:   # production's message and fallback (bandpass_calibration.run_bandpass_calibration)
            log.warning("Bandpass flagging failed or produced no output. Applying original, unflagged table.")
            table_to_apply = bp_path
        ctx["calibration_tables"]["bandpass"] = table_to_apply
        tim["3b_bandpass_flagging"] = time.time() - t0

        t0 = time.time()
        cal_data = [s["data_dir"] for s in subbands]
        cal_ms = [m.replace(".ms", "_cal.ms") if opts.write_calibrated_ms else None for m in ms_list]
        stokes_dir = None if opts.skip_imaging else os.path.join(scratch, "stokes_i")
        jobs = [(m, d, table_to_apply, i, c, stokes_dir and _stokes_entry(stokes_dir, i), files)
                for i, (m, d, c, files) in enumerate(zip(ms_list, cal_data, cal_ms, groups.values()))]
        applied = workers.map(apply_subband, jobs)
        workers.close()
        log.info("applycal: %d visibilities newly flagged (antenna-polarisations without solutions)",
                 sum(a["new_flags"] for a in applied))
        ctx["calibrated_data"] = cal_data
        tim["3c_applycal"] = time.time() - t0
        fv_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagversions")
        fv_future = fv_pool.submit(write_flag_versions, ctx, groups, ms_list, t_flagdata, time.time())

        # delay (CPU, MS reads) and imaging (GPU subprocesses) are independent: run them concurrently;
        # QA of each image starts as soon as the imager has written it
        qa_pool = None if opts.skip_qa else qa.QAWorkerPool(ctx, n_workers=opts.qa_workers, cpus=side_cpus(opts),
                                                          nice=opts.side_nice)
        watcher = None
        if qa_pool is not None and not opts.skip_imaging:
            # the imager writes each FITS file atomically, so a short poll interval is safe
            watcher = FitsWatcher([ctx["web_spec_dir"], ctx["web_scint_dir"], ctx["web_allsky_dir"]], qa_pool.submit,
                                  interval=0.5)
            watcher.start()

        def timed(name, fn, *args):
            t = time.time()
            r = fn(*args)
            tim[name] = time.time() - t
            return r

        with ThreadPoolExecutor(max_workers=2) as ex:
            fut_delay = None if opts.skip_delay else ex.submit(timed, "4_delay", delay_step, ctx, sources, ms_list,
                                                                 nant, side_cpus(opts), opts.side_nice)
            fut_img = None if opts.skip_imaging else ex.submit(timed, "5_imaging", imaging_step, ctx, cal_data,
                                                                ms_list[0], opts, stokes_dir)
            if fut_delay is not None:
                fut_delay.result()
            if fut_img is not None and not fut_img.result():
                log.warning("Imaging step failed, but calibration tables may still be valid.")
        if watcher is not None:
            watcher.stop()
        cleaner.remove(list(cal_data) + list(ms_list) + list(cal_ms) + [stokes_dir])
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
        record = {"commit": commit, "input_dir": opts.input_dir, "working_dir": ctx.get("working_dir"),
                  "imager_casarc": casarc, "configuration": conf,
                  "timings": tim, "bad_antennas": bad, "bad_antennas_source": ctx.get("bad_antennas_source"),
                  "model_sources": ctx.get("model_sources"), "aoflagger": aoflag_rec,
                  "subbands": {os.path.basename(s["ms"]): s["timings"] for s in subbands},
                  "solve": {os.path.basename(r["ms"]): r["timings"] for r in results}}
        record_path = opts.run_record or scratch.rstrip("/") + "_fastcal_run.json"
        with open(record_path, "w") as f:
            json.dump(record, f, indent=1, default=str)
        log.info("Run record (commit, timings, bad-antenna source): %s", record_path)
        log.info("Step wall times [s]: %s", ", ".join(f"{k} {v:.1f}" for k, v in tim.items()))
    except Exception:
        log.exception("Fast calibration failed")
        ok = False
    finally:
        workers.terminate()                  # no-op after a normal close; stops workers after a failure
        if flaggers is not None:
            flaggers.stop()
        cleaner.close()
        production.finalize(ctx, ok, skip_cleanup=opts.skip_cleanup, no_move_results=opts.no_move_results)
        if ok and not opts.keep_scratch and not resume:
            shutil.rmtree(scratch, ignore_errors=True)
    ctx["success"] = ok
    return ctx
