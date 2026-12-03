"""The camera-mode band worker (``gsi camera``; docs/v6_camera.md).

One process per band, on one GPU, for as long as its source yields snapshots (across LST hours):

  source --arrival--> feeder threads: stage + prep (v3 prep pool) into a shm slot
         --in order--> zest daemon peels the slot
         --> stream engine camera_push: the slot's |V| + input flags into the streaming flagger (TTCalX
             ttcalx_imager.camera_flag; GPU state); its reply names the snapshots whose flags became final
         --> post threads: stream engine image_slot {camera: true} (the final mask OR-ed into a copy of the
             slot's flags; CLEAN I + pilot V FITS; the input-flag record + camera bit planes into the band-hour's
             store file) -> slot released -> in stream order: causal pilot V QA, trailing movie scale, frame,
             fpack, archive move (Worker._post_image)
         --> products engine (a second engine process, camera.products_gpu): every 10-min interval of an LST
             hour (hour mode's membership on a predicted snapshot count, schedule.HourBook; the causal QA's
             exclusions) as soon as its snapshots are archived, made again at the end of the hour if the count or
             hour mode's hour-relative QA changed it; then the QA files, the 1-h images (hour-relative QA; one
             request per image product) and the movie, provenance and the band-hour metrics; with
             camera.two_stage the whole-hour GPU AOFlagger on the hour's flag buffer, hour mode's QA on the
             snapshots with its mask (its values and decision in the QA files) and the archive-identical 10-min /
             1-h images (one request per interval / image product), each step queued behind the real-time
             products (ProductsQueue, StepChain): a 10-min interval waits for at most one step.

The stream engine's flagger state cannot be rebuilt after a crash: an engine failure stops the run (the
snapshots already archived stay; the hours it stopped in get no products, status incomplete).  A snapshot that
fails prep or peel, or that the flagger refuses, is skipped; one that fails imaging twice is left out of the
products.  The products engine is stateless and restarted (docs/v6_camera.md section 11).
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import logging
import os
import queue
import shutil
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .. import lst
from ..config import Config, cadence_speed, resolve_badants_python, v3_params
from . import products as cproducts
from .metrics import Metrics, high_water, write_json
from .qa import Sequencer, TrailingQA, TrailingScale, frame_rms, hour_reject, write_camera_qa
from .schedule import Hour, HourBook, Interval, interval_bounds
from .source import Arrival, InputSource, list_inputs, make_source, read_manifest

log = logging.getLogger("gsi.camera")

TWO_STAGE_MAX_SNAPSHOTS = 380     # flag-buffer time steps per LST hour (an LST hour has <= 360 10-s snapshots)
# the products engine is stateless (it reads the record files): it is restarted after a death, a timeout or a GPU
# out of memory and the request is made once more; more than this many restarts in a row (no request succeeding in
# between) and its requests fail for the rest of the run
PRODUCTS_MAX_RESTARTS = 3
MAX_PUSH_ERRORS = 3               # camera_push failures in a row (inputs refused or undecided) that stop the run


REALTIME, TWO_STAGE = 0, 1         # products-queue priorities
TWO_STAGE_QA_CHUNK = 60           # snapshots per two-stage QA request (a real-time request may run between them)


class ProductsQueue:
    """The products thread: one task at a time (the products engine serves one request at a time), real-time
    tasks (10-min intervals, the hour end) before two-stage ones, first in, first out within a priority.  A task
    may submit more; ``join`` waits until no task is queued or running."""

    def __init__(self, name: str = "camera-products"):
        self._q: "queue.PriorityQueue" = queue.PriorityQueue()
        self._seq = itertools.count()
        self._cv = threading.Condition()
        self._pending = 0
        self._t = threading.Thread(target=self._loop, name=name, daemon=True)
        self._t.start()

    def submit(self, priority: int, fn, *args) -> Future:
        f: Future = Future()
        with self._cv:
            self._pending += 1
        self._q.put((int(priority), next(self._seq), f, fn, args))
        return f

    def _loop(self) -> None:
        while True:
            _, _, f, fn, args = self._q.get()
            if fn is None:
                return
            try:
                if f.set_running_or_notify_cancel():
                    try:
                        f.set_result(fn(*args))
                    except BaseException as e:           # noqa: BLE001 (kept in the future)
                        f.set_exception(e)
            finally:
                with self._cv:
                    self._pending -= 1
                    self._cv.notify_all()

    def join(self) -> None:
        with self._cv:
            while self._pending:
                self._cv.wait()

    def shutdown(self) -> None:
        self.join()
        self._q.put((1 << 30, next(self._seq), None, None, ()))
        self._t.join()


class StepChain:
    """Steps of one products-queue task each: step k + 1 is queued (at the chain's priority) only when step k has
    ended, so every task of a higher priority, and every task of the same priority queued meanwhile, runs between
    two steps -- a real-time request waits for at most one step.  steps: [(name, fn)], fn() each.  A step that
    raises is passed to on_error(name, exc); with stop_on_error no later step runs.  done(ok) runs once, after the
    last step (or the failed one with stop_on_error); ok: no step failed."""

    def __init__(self, pq: ProductsQueue, priority: int, steps: List[tuple], done, on_error=None,
                 stop_on_error: bool = False):
        self.pq, self.priority, self.steps = pq, int(priority), list(steps)
        self.done, self.on_error, self.stop_on_error = done, on_error, bool(stop_on_error)
        self.ok = True

    def start(self) -> None:
        if not self.steps:
            self.done(True)
            return
        self.pq.submit(self.priority, self._run, 0)

    def _run(self, k: int) -> None:
        name, fn = self.steps[k]
        failed = False
        try:
            fn()
        except Exception as e:                           # noqa: BLE001 (reported; the chain decides what follows)
            failed = True
            self.ok = False
            if self.on_error is not None:
                try:
                    self.on_error(name, e)
                except Exception as e2:                  # noqa: BLE001
                    log.error("step chain: on_error of %s: %s", name, e2)
        queued = False
        try:
            if k + 1 < len(self.steps) and not (failed and self.stop_on_error):
                self.pq.submit(self.priority, self._run, k + 1)
                queued = True
        finally:
            if not queued:
                self.done(self.ok)


class CameraStopped(RuntimeError):
    """The run cannot go on (stream engine failed, its flagger state is gone)."""


@dataclass
class Snap:
    """One snapshot in flight."""

    arrival: Arrival
    stamp: str
    stem: str
    group: str
    lst_hour: int
    slot: Path
    stats: dict = field(default_factory=dict)
    index: int = -1                     # stream index (push order)
    fill: Optional[Future] = None       # two-stage flag-buffer fill
    t: int = -1                         # two-stage buffer time index


@dataclass
class HourState:
    """What the worker keeps per LST hour until its products are done."""

    group: str
    lst_hour: int
    bdir: Path
    store: Path
    rows: Dict[str, dict] = field(default_factory=dict)      # ts -> pilot QA row (with camera_qa)
    qa_hour: Optional[tuple] = None                          # hour_reject(rows) once the hour is complete
    products: Dict[str, list] = field(default_factory=dict)  # kind -> files
    intervals: Dict[int, List[str]] = field(default_factory=dict)   # 10-min interval -> its placed files
    errors: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)          # stems left out after the flagger
    buffer: object = None                                    # two-stage HourFlagBuffer
    buf_index: Dict[str, int] = field(default_factory=dict)  # stem -> buffer time index
    buf_error: Optional[str] = None
    flagger_start: dict = field(default_factory=dict)        # flagger counters at the hour's first push
    in_flight_at_stop: List[str] = field(default_factory=list)   # stems never imaged after a fatal stop
    t_first: float = 0.0


class CameraRun:
    """The streaming band worker: ``CameraRun(cfg, band, gpu, source).run()``."""

    def __init__(self, cfg: Config, band: int, gpu: int, source: InputSource, products_gpu: Optional[int] = None):
        from ..worker import Worker
        self.cfg, self.band, self.gpu, self.source = cfg, int(band), int(gpu), source
        self.pl = cfg.pipeline
        self.cam = cfg.pipeline.camera
        self.v3 = v3_params(cfg.pipeline)
        if self.pl.mode != "camera":
            raise ValueError("CameraRun needs pipeline mode: camera")
        self.w = Worker(cfg, band, 0, gpu)
        self.w.work = Path(cfg.cluster.work_root) / f"camera_{band}"     # not an hour-mode batch's b<band>_<n>
        pg = self.cam.products_gpu if products_gpu is None else int(products_gpu)   # None: the config's
        self.products_gpu = self.gpu if pg < 0 else pg
        self.metrics = Metrics()
        self.book = HourBook(causal_qa=self._causal_rejected, hour_qa=self._hour_rejected)
        self._arch_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-archive")
        self._arch_futs: List[Future] = []
        self.seq: Sequencer = Sequencer(0, emit=self._emit_archive)
        self.skipped: Dict[str, List[str]] = {}       # group -> stamps dropped before the flagger
        self.qa = TrailingQA(self.cam.qa_window, self.cam.qa_min_history)
        self.scale = TrailingScale(self.pl.movie.rms_scale, self.cam.movie_window, self.cam.movie_scale)
        self.hours: Dict[str, HourState] = {}
        self.snaps: Dict[str, Snap] = {}               # stem -> in flight (pushed, not archived)
        self.fatal: Optional[str] = None
        self.engine = None
        self.products = None
        self.daemon = None
        self.ring = None
        self._lock = threading.Lock()
        self._post_futs: List[Future] = []
        self._pq = ProductsQueue()
        self._fill_ex = ThreadPoolExecutor(max_workers=2, thread_name_prefix="camera-fill")
        self._badants: Dict[str, str] = {}
        self._badants_info: Dict[str, dict] = {}         # where each hour's list came from (provenance.json)
        self._ba_lock = threading.Lock()               # one bad-antenna lookup per hour (feeder threads)
        self.products_restarts = 0                     # products-engine restarts (retried requests)
        self._n_pushed = 0
        self._n_peeled = 0
        self._flag_last: Dict[str, float] = {}
        self._group: Optional[str] = None             # the hour of the newest pushed snapshot (stores, products)
        self._flag_group: Optional[str] = None        # ... that the flagger took (its new_hour)
        self._push_errors = 0                          # camera_push failures in a row
        self._ended: set = set()                       # hours ended (until the same LST hour begins again)
        self.summary: Dict[str, object] = {}

    # ------------------------------------------------------------------ setup / teardown
    def _engine_env(self, gpu: int, pool_gb: Optional[float] = None):
        from .. import hour_image
        python = self.pl.imaging.gpu_python or str(Path(self.pl.hour_imaging.ttcalx_image).parent / "python")
        env = hour_image.imager_env(self.cfg)
        env.update(self.pl.imaging.gpu_env)
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        if pool_gb is not None:
            env["GSI_GPU_IMAGER_MEM_GB"] = str(pool_gb)
        return python, env

    def _start_engine(self, gpu: int, what: str, pool_gb: Optional[float] = None, max_restarts: int = 0):
        from ..v3 import engine_client
        python, env = self._engine_env(gpu, pool_gb)
        c = engine_client.EngineClient(python, engine_client.engine_py(), env,
                                       start_timeout=self.v3.engine_start_timeout_s, max_restarts=max_restarts)
        log.info("camera %sMHz: %s engine pid %s on GPU %s (%s, imager %s)", self.band, what, c.pid, gpu,
                 c.info.get("backend"), c.info.get("imager"))
        return c

    def _setup(self) -> None:
        from ..v3 import slots
        w = self.w
        if self.products_gpu == self.gpu and not self.cam.allow_shared_gpu:
            raise CameraStopped(f"the products engine would share GPU {self.gpu} with the stream (camera.products_gpu "
                                f"{self.cam.products_gpu}): a 16 GB GPU cannot hold the stream engine's pool "
                                f"({self.cam.engine_pool_gb} GB), the zest daemon and the products engine's pool "
                                f"({self.cam.products_pool_gb} GB). Put the products on the node's other GPU "
                                f"(camera.products_gpu, gsi camera --products-gpu) or set camera.allow_shared_gpu: "
                                f"true on a GPU that holds both")
        self._check_measures()
        w.work.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        w._bp = w._stage_cal(self.pl.cal.bp)
        w._xy = w._stage_cal(self.pl.cal.xy)
        log.info("timing %sMHz camera phase=stage_cal elapsed=%.2f s", self.band, time.perf_counter() - t0)
        n_ring = self.v3.lookahead + self.cam.block + self.cam.lookahead + 2 * self.cam.block + 2
        self.ring = slots.SlotRing(n_ring)
        w._v3_sweep_untar()
        w._v3_start_pool()
        self.daemon = w._start_daemon()
        self.engine = self._start_engine(self.gpu, "stream", self.cam.engine_pool_gb)
        r = self.engine.request("camera_open", timeout=self.v3.engine_start_timeout_s,
                                config=self.cam.flagger_config(), module=self.cam.kernels_module,
                                pin=self.cam.kernels_pin, strategy=self.pl.cal.aoflagger_strategy,
                                budget=self._budget_request())
        self.flagger_info = {k: r.get(k) for k in ("key", "config", "kernels", "backend")}
        k = r.get("kernels") or {}
        log.info("camera %sMHz: streaming flagger %s (%s), kernels %s (ttcalx_imager %s, commit %s); ring of %d slots",
                 self.band, r.get("key"), r.get("backend"), str(k.get("source_sha256"))[:12], k.get("package_version"),
                 k.get("git_commit"), n_ring)

    def _check_measures(self) -> None:
        """casacore's measures tables (casarc.py): without them the prep and record rotations lose precision and
        the products differ from production's.  Logged (CAMERA_MEASURES) and kept in the run summary; the run
        goes on."""
        from ..casarc import measures_directory
        md = measures_directory()
        self.summary["measures_directory"] = md
        if md is None:
            log.error("CAMERA_MEASURES %sMHz: casacore finds no measures tables (leap seconds, IERS) through "
                      "CASARCFILES / ~/.casarc: rotations lose precision and the products differ from production's; "
                      "set CASARCFILES as deploy/nightly/gsi_env.sh does", self.band)
        else:
            log.info("camera %sMHz: casacore measures tables in %s", self.band, md)

    def _budget_request(self) -> Dict[str, object]:
        """What the stream engine checks at the first snapshot (camera/budget.py); camera.imaging_gpu_gb 0: the
        snapshot imager's peak for this band's image size."""
        from .budget import ENGINE_CONTEXT_GB, NUFFT_OUTSIDE_POOL_GB, imaging_peak_gb
        shared = self.products_gpu == self.gpu
        imaging = self.cam.imaging_gpu_gb or imaging_peak_gb(self.w.geom.pixels)
        return dict(mode=self.cam.budget_check, pool_gb=self.cam.engine_pool_gb, imaging_gb=imaging,
                    zest_gb=self.cam.zest_gpu_gb, pixels=self.w.geom.pixels,
                    products_gb=(self.cam.products_pool_gb + ENGINE_CONTEXT_GB + NUFFT_OUTSIDE_POOL_GB) if shared
                    else 0.0)

    def _products_engine(self):
        if self.products is None:
            self.products = self._start_engine(self.products_gpu, "products", self.cam.products_pool_gb,
                                               max_restarts=PRODUCTS_MAX_RESTARTS)
        return self.products

    def _products_request(self, op: str, timeout: float, **kw) -> dict:
        """One products-engine request, made once more after the engine died, timed out (killed) or ran out of
        GPU memory (restarted first; the engine is stateless).  Other errors and a second failure raise."""
        from ..v3 import engine_client as ec
        for attempt in (1, 2):
            eng = self._products_engine()
            try:
                r = eng.request(op, timeout=timeout, **kw)
                eng.restarts = 0                         # PRODUCTS_MAX_RESTARTS counts restarts in a row
                return r
            except ec.EngineFailed:
                raise
            except (ec.EngineDied, ec.EngineTimeout) as e:
                if attempt == 2:
                    raise
                why = f"{type(e).__name__}: {e}"
            except ec.EngineError as e:
                if attempt == 2 or not _out_of_memory(str(e)):
                    raise
                why = f"out of GPU memory: {e}"
                eng.restart(f"out of GPU memory in {op}")
            self.products_restarts += 1
            log.error("CAMERA_PRODUCTS_RETRY %sMHz: %s: %s; the products engine is restarted, request made again",
                      self.band, op, why[:300])
        raise AssertionError("unreachable")

    def _teardown(self) -> None:
        for name in ("daemon", "engine", "products"):
            obj = getattr(self, name)
            if obj is not None:
                try:
                    obj.close()
                except Exception as e:                       # noqa: BLE001 (teardown goes on)
                    log.error("camera %sMHz: closing the %s: %s", self.band, name, e)
                setattr(self, name, None)
        self.w._v3_stop_pool()
        self._fill_ex.shutdown(wait=True)              # two-stage fills read slots: before the ring goes
        self._sweep_buffers()
        if self.ring is not None:
            self.ring.close()
            self.ring = None
        shutil.rmtree(self.w.work, ignore_errors=True)
        root = self.w._untar_root(configured=True)
        if root is not None and not root.is_symlink():
            shutil.rmtree(root, ignore_errors=True)

    def _sweep_buffers(self) -> None:
        """Two-stage flag buffers (~19 GB of /dev/shm per band-hour) of hours that did not end (a stop, an
        incomplete hour): closed and removed with every other gsi_cam_<pid>_<band>_* directory of this process.
        (Those of a dead process are removed by slots.cleanup_stale when the next ring starts.)"""
        from ..v3 import slots
        for h in list(self.hours.values()):
            if h.buffer is not None:
                try:
                    h.buffer.close()
                except Exception as e:                   # noqa: BLE001
                    log.error("camera %sMHz %s: closing the flag buffer: %s", self.band, h.group, e)
                h.buffer = None
        for d in Path(slots.SHM_ROOT).glob(f"gsi_cam_{os.getpid()}_{self.band}_*"):
            shutil.rmtree(d, ignore_errors=True)
            log.info("camera %sMHz: flag buffer %s removed", self.band, d)

    # ------------------------------------------------------------------ per hour
    def _badants_for(self, group: str, stamp: str) -> str:
        with self._ba_lock:
            return self._badants_locked(group, stamp)

    def _badants_locked(self, group: str, stamp: str) -> str:
        if group not in self._badants:
            fixed = self.pl.cal.badants_for(self.band, group)
            if fixed is not None:
                val = fixed
                info = {"source": "config cal.badants", "n": len([x for x in fixed.split(",") if x.strip()])}
            elif getattr(self.pl, "do_badants", True):
                # a failed or empty lookup is logged as a warning by flag.lookup_badants; the hour goes on
                from ..stages import flag
                from ..worker import _mjd
                python = resolve_badants_python(self.pl.env.dev_env, getattr(self.pl.env, "badants_python", ""))
                res = flag.lookup_badants(_mjd(stamp), python, label=f"camera {self.band}MHz {group}")
                val, info = res.csv, res.as_dict()
            else:
                val, info = "", {"source": "off (do_badants false)", "n": 0}
            self._badants[group] = val
            self._badants_info[group] = info
            log.info("bad antennas %sMHz %s (%s): %s", self.band, group, "config" if fixed is not None else "anthealth",
                     val)
        return self._badants[group]

    def _store_dir(self) -> Path:
        d = self.cam.store_dir or next(d for d in self.v3.spill_dirs if d)
        return Path(d) / self.pl.run_key / "camera"

    def _begin_hour(self, s: Snap) -> HourState:
        from ..v3 import hourstore
        bdir = self.w.band_dir(s.stamp)
        store = self._store_dir() / f"{self.band}MHz-{self.pl.date}-{s.group}.gsiv"
        self._sweep_hour(s.group, bdir, store)
        store.parent.mkdir(parents=True, exist_ok=True)
        h = HourState(s.group, s.lst_hour, bdir, store, t_first=time.time())
        with self._lock:
            self._ended.discard(s.group)
        hdr = hourstore.header_for(self.band, self.pl.date, s.group, lst.phase_centre(s.lst_hour), self.pl.run_label,
                                   batch=0, layout="lst", cal_bp=str(self.pl.cal.bp), cal_xy=str(self.pl.cal.xy))
        hdr["mode"] = "iv"
        hdr["camera"] = self.flagger_info.get("key")
        self.engine.request("store_open", timeout=600.0, key=s.group, path=str(store), backend="memmap", header=hdr,
                            phase_centre=lst.phase_centre(s.lst_hour))
        if self.cam.two_stage:
            self._two_stage_buffer(h, s)
        with self._lock:
            self.hours[s.group] = h
        log.info("camera %sMHz: LST hour %s begins at %s (store %s, products in %s)", self.band, s.group, s.stamp,
                 store, bdir)
        return h

    def _sweep_hour(self, group: str, bdir: Path, store: Path) -> None:
        """Files of an earlier run of a band-hour this run begins (a restart in the middle of the hour, a crash,
        the same LST hour a sidereal day earlier under the same date): its record file is replaced -- unless a live
        process on this node still writes it (its lock), which stops the run (another camera worker of this
        band?) -- and the camera's 10-min / 1-h images are moved to camera/superseded/<UTC time>/, so the hour's
        camera products are this run's only.  Snapshots, QA rows and hour mode's places (two-stage) are left."""
        from ..v3 import hourstore
        lk = Path(f"{store}.lock")
        try:
            other = json.loads(lk.read_text() or "{}")
        except (OSError, ValueError):
            other = {}
        pid = int(other.get("pid", -1) or -1)
        ours = {getattr(self.engine, "pid", None), os.getpid()}
        if other.get("host") == os.uname().nodename and pid not in ours and hourstore._pid_alive(pid):
            raise CameraStopped(f"{store} is being written by pid {pid} on this node (lock {lk}): another camera "
                                f"worker of {self.band} MHz for this date and run?")
        stale = [p for p in (store, hourstore.idx_path(store), lk) if Path(p).exists()]
        for p in stale:
            try:
                Path(p).unlink()
            except OSError:
                pass
        if stale:
            log.warning("CAMERA_STALE_STORE %sMHz %s: the record file of an earlier run (%s) is replaced", self.band,
                        group, store)
        cam = bdir / cproducts.CAMERA_DIR
        old = [f for sub in ("I/10min", "V/10min", "I/deep", "V/deep") for f in sorted((cam / sub).glob("*.fits"))]
        if old:
            dest = cam / "superseded" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
            for f in old:
                dst = dest / f.relative_to(cam)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(dst))
            log.warning("CAMERA_STALE_PRODUCTS %sMHz %s: %d camera images of an earlier run moved to %s", self.band,
                        group, len(old), dest)

    def _two_stage_buffer(self, h: HourState, s: Snap) -> None:
        from ..v3 import aoflag_gpu_path, slots
        try:
            hdr = slots.read_header(s.slot)
            n_rows, nchan = (int(x) for x in hdr["arrays"]["data"]["shape"][:2])
            need = aoflag_gpu_path.buffer_bytes(TWO_STAGE_MAX_SNAPSHOTS, n_rows, nchan)
            free = shutil.disk_usage(slots.SHM_ROOT).free
            if free - need < self.v3.ram_reserve_gb * 1e9:
                raise OSError(f"/dev/shm has {free / 1e9:.0f} GB free, the flag buffer needs {need / 1e9:.0f} GB "
                              f"+ ram_reserve_gb {self.v3.ram_reserve_gb:.0f}")
            root = Path(slots.SHM_ROOT) / f"gsi_cam_{os.getpid()}_{self.band}_{h.group}"
            shutil.rmtree(root, ignore_errors=True)
            h.buffer = aoflag_gpu_path.HourFlagBuffer.for_slot(root, TWO_STAGE_MAX_SNAPSHOTS, s.slot)
        except Exception as e:                           # noqa: BLE001 (the camera products still come)
            h.buf_error = f"no flag buffer: {e}"
            log.error("CAMERA_TWO_STAGE %sMHz %s: %s -> no archive products for this hour", self.band, h.group,
                      h.buf_error)

    # ------------------------------------------------------------------ feeding
    def _feed(self, a: Arrival, slot: Path) -> Optional[Snap]:
        """Stage + prep one input into `slot`; None when skipped (no data / failed), the slot given back."""
        from ..v3 import fastprep
        w = self.w
        stamp = a.stamp
        d = w.work / stamp
        udir = w._untar_dir(stamp, configured=True)
        try:
            group = w.group(stamp)
            lst_hour = w.lst_hour(stamp)
            t0 = time.perf_counter()
            ms = w._stage(a.path, d, stamp)
            t_stage = time.perf_counter() - t0
            peel = self.pl.peel_for_band(self.band)
            args = (str(ms), w._bp, w._xy, self._badants_for(group, stamp), self.pl.chanbin, self.pl.fix_uvw,
                    peel.quality_sample_rows, peel.min_visibility_amplitude)
            t0 = time.perf_counter()
            res = w._v3_run(fastprep.prep_slot_task, *args, str(slot), float(peel.min_visibility_nonzero_fraction))
            t_prep = time.perf_counter() - t0
            log.info("timing %sMHz camera stamp=%s phase=stage_ms elapsed=%.2f s", self.band, stamp, t_stage)
            log.info("timing %sMHz camera stamp=%s phase=prep elapsed=%.2f s", self.band, stamp, t_prep)
            if not res["slot_written"]:
                st = res["stats"]
                log.warning("skipping %sMHz stamp=%s before peeling: visibility nonzero_fraction %.6g is below %.6g",
                            self.band, stamp, st["nonzero_fraction"], peel.min_visibility_nonzero_fraction)
                self._skip(stamp, slot, "no data")
                return None
            s = Snap(a, stamp, w._kept_stem(stamp), group, lst_hour, slot, dict(res["stats"]))
            s.stats.update(stage_s=t_stage, prep_s=t_prep)
            self.metrics.mark(s.stem, "arrival", a.arrival, group=group)
            self.metrics.mark(s.stem, "prepped")
            self.metrics.add_stage(group, "cpu:prep", t_prep)
            return s
        except Exception as e:                           # noqa: BLE001 (a bad input is skipped, the stream goes on)
            log.error("camera %sMHz: preprocess %s failed: %s", self.band, stamp, e)
            self._skip(stamp, slot, f"prep: {e}")
            return None
        finally:
            shutil.rmtree(d, ignore_errors=True)
            if udir is not None:
                shutil.rmtree(udir, ignore_errors=True)

    def _dropped(self, stamp: str, why: str) -> None:
        """An arrival dropped before staging: listed in its hour's skipped_inputs unless that hour has ended."""
        try:
            group = self.w.group(stamp)
        except Exception:                                # noqa: BLE001 (an unparsable name)
            return
        with self._lock:
            if group not in self._ended:
                self.skipped.setdefault(group, []).append(f"{stamp}: {why}")

    def _skip(self, stamp: str, slot: Path, why: str) -> None:
        """An input dropped before the flagger (no data, prep or peel failure): its slot back, counted."""
        try:
            self.ring.release(slot)
        except Exception as e:                           # noqa: BLE001
            log.error("slot release %s: %s", slot, e)
        try:
            group = self.w.group(stamp)
        except Exception:                                # noqa: BLE001 (an unparsable name)
            group = "?"
        with self._lock:
            self.skipped.setdefault(group, []).append(f"{stamp}: {why}"[:300])

    def _producer(self, feeders: ThreadPoolExecutor, out: "queue.Queue") -> None:
        """Source -> feeder futures, in arrival order; the ring's free slots bound how far ahead it runs.  An
        arrival not later than every one before it (a duplicate, or a late snapshot of a time already passed) is
        dropped: the flagger, the hour bookkeeping and the record stores need time order."""
        last = None
        try:
            for a in self.source:
                if self.fatal:
                    break
                if last is not None and a.obs_time <= last:
                    log.warning("CAMERA_LATE %sMHz: %s arrived after %s: a duplicate or late snapshot, dropped",
                                self.band, a.stamp, last.strftime("%Y%m%d_%H%M%S"))
                    self._dropped(a.stamp, "late or duplicate arrival")
                    continue
                last = a.obs_time
                slot = None
                while slot is None and not self.fatal:
                    try:
                        slot = self.ring.acquire(timeout=5.0)
                    except TimeoutError:
                        continue
                if self.fatal:
                    if slot is not None:
                        self.ring.release(slot)
                    break
                out.put((a, feeders.submit(self._feed, a, slot)))
        except Exception as e:                           # noqa: BLE001
            self._stop(f"input source failed: {e}")
        finally:
            out.put(None)

    def request_stop(self, why: str) -> None:
        """Graceful stop (SIGTERM): no new inputs; what is in flight is peeled, decided with the look-ahead there is
        (flush), imaged and archived, and the products of the intervals / hours that are complete are made."""
        log.warning("CAMERA_STOP_REQUEST %sMHz: %s: no new inputs, finishing what is in flight", self.band, why)
        self.summary["stop_request"] = why
        try:
            self.source.close()
        except Exception:                                # noqa: BLE001
            pass

    def _stop(self, why: str) -> None:
        if self.fatal is None:
            self.fatal = why
            log.critical("CAMERA_STOP %sMHz: %s", self.band, why)
            try:
                self.source.close()
            except Exception:                            # noqa: BLE001
                pass

    # ------------------------------------------------------------------ the stream loop
    def _peel(self, s: Snap) -> None:
        from ..v3 import slots
        t0 = time.perf_counter()
        self.daemon.zest_slot(s.slot, timeout=self.v3.peel_timeout_s)
        state = slots.get_state(s.slot)
        if state != slots.PEELED:
            try:
                self.daemon.reset_warm()
            except Exception as e:                       # noqa: BLE001
                log.error("RESET_WARM failed: %s", e)
            raise RuntimeError(f"slot {s.slot} is {slots.STATE_NAMES.get(state, state)} after ZESTED")
        dt = time.perf_counter() - t0
        log.info("timing %sMHz camera stamp=%s phase=zest elapsed=%.2f s", self.band, s.stamp, dt)
        self.metrics.mark(s.stem, "peeled")
        self.metrics.add_stage(s.group, "gpu:peel", dt)

    def _push(self, s: Snap) -> None:
        """The peeled snapshot into the streaming flagger, then the snapshots it decided to imaging.  A snapshot the
        flagger refuses without taking it (another row layout, ...; the engine's state untouched) is skipped like a
        failed peel; one it took but could not decide yet (an error after appending; a GPU out of memory is retried
        once in the engine) stays in flight and is decided with a later push.  MAX_PUSH_ERRORS failures in a row,
        an error that left the flagger inconsistent, or an engine death / timeout stop the run."""
        from ..v3 import engine_client as ec
        if s.group != self._group:
            self._begin_hour(s)
            self._group = s.group
        h = self.hours[s.group]
        new_hour = s.group != self._flag_group           # the flagger's hour (not advanced by a refused input)
        index = self._n_pushed
        # camera.first_block: the stream's first block is that short (a replay aligned to an emulation's blocks)
        new_block = bool(self.cam.first_block) and index == self.cam.first_block
        err = None
        try:
            r = self.engine.request("camera_push", timeout=self.v3.engine_timeout_s, slot=str(s.slot), stem=s.stem,
                                    new_hour=new_hour, new_block=new_block)
        except ec.EngineError as e:
            if not e.reply.get("recoverable") or e.reply.get("fatal"):
                raise CameraStopped(f"stream engine failed at camera_push {s.stamp}: {e}") from e
            r, err = e.reply, e
        except (ec.EngineDied, ec.EngineTimeout) as e:
            raise CameraStopped(f"stream engine failed at camera_push {s.stamp}: {e}") from e
        if err is not None:
            self._push_errors += 1
            if self._push_errors >= MAX_PUSH_ERRORS:
                raise CameraStopped(f"stream engine: {self._push_errors} camera_push failures in a row, the last "
                                    f"{s.stamp}: {err}")
            if not r.get("appended"):
                log.error("CAMERA_PUSH_REFUSED %sMHz: the flagger refused %s (%s): skipped", self.band, s.stamp, err)
                self._skip(s.stamp, s.slot, f"flagger: {err}")
                return
            log.error("CAMERA_PUSH_ERROR %sMHz: the flagger took %s but failed deciding (%s): its decisions come with "
                      "the next push", self.band, s.stamp, err)
        else:
            self._push_errors = 0
            if r.get("retried"):
                log.warning("camera %sMHz: camera_push %s ran out of GPU memory and succeeded on the retry (%s)",
                            self.band, s.stamp, r["retried"])
        # the flagger holds the snapshot: in flight from here on
        s.index = index
        self._n_pushed += 1
        self._flag_group = s.group
        if h.buffer is not None and h.buf_error is None:
            t = len(h.buf_index)
            if t >= TWO_STAGE_MAX_SNAPSHOTS:
                h.buf_error = f"more than {TWO_STAGE_MAX_SNAPSHOTS} snapshots in the hour"
            else:
                h.buf_index[s.stem] = t
                s.t = t
                s.fill = self._fill_ex.submit(h.buffer.add, t, s.slot)
        with self._lock:
            self.book.add(s.stem, s.arrival.obs_time, s.group, s.lst_hour)
            self.snaps[s.stem] = s
        self.metrics.mark(s.stem, "pushed")
        if err is None:
            self._account_flagger(s.group, r)
            self._decided(r)

    def _account_flagger(self, group: str, r: dict) -> None:
        """Flagger time since the last reply (its cumulative timings) -> the pushed snapshot's band-hour."""
        tm = r.get("timing") or {}
        for k, v in tm.items():
            dv = float(v) - self._flag_last.get(k, 0.0)
            self._flag_last[k] = float(v)
            if dv > 0:
                self.metrics.add_stage(group, f"gpu:flag_{k}", dv)
        fm = r.get("flagger_memory") or {}
        self.metrics.memory(device_used_GB=high_water(r, "gpu_used_GB"), stream_pool_GB=high_water(r, "pool_GB"),
                            stream_pool_used_GB=high_water(r, "pool_used_GB"),
                            flagger_device_GB=(fm.get("device") or 0) / 1e9, flagger_host_GB=(fm.get("host") or 0) / 1e9)
        if r.get("budget"):
            self._log_budget(r["budget"])
        h = self.hours.get(group)
        if h is not None and not h.flagger_start:
            h.flagger_start = self._flag_counts(r)
        self._flag_now = self._flag_counts(r)

    @staticmethod
    def _flag_counts(r: dict) -> dict:
        return dict(flags=dict(r.get("flags") or {}), store_overflow=r.get("store_overflow", 0),
                    store_underflow=r.get("store_underflow", 0), lane_truncated=r.get("lane_truncated", 0))

    def _log_budget(self, b: dict) -> None:
        """The stream engine's GPU budget check at the first snapshot (camera/budget.py)."""
        self.summary["gpu_budget"] = b
        log.info("camera %sMHz: GPU budget: stream pool %.1f of %.1f GB (flagger %.1f + kept %.1f + max(step %.1f + "
                 "imager resident %.1f, imaging peak %.1f) + %.1f), device worst case %.1f of %s GB (free %s), "
                 "flagger host ring %.1f GB", self.band, b.get("pool_need_GB", 0), b.get("pool_limit_GB", 0),
                 b.get("flagger_state_GB", 0), b.get("flagger_kept_GB", 0), b.get("flagger_step_GB", 0),
                 b.get("imaging_resident_GB", 0), b.get("imaging_GB", 0), b.get("fragmentation_GB", 0),
                 b.get("device_need_GB", 0), _r(b.get("device_total_GB")), _r(b.get("device_free_GB")),
                 b.get("flagger_host_GB", 0))
        for w in b.get("warnings") or []:
            log.warning("CAMERA_BUDGET %sMHz: %s", self.band, w)
        for e in b.get("errors") or []:
            log.warning("CAMERA_BUDGET %sMHz: %s (camera.budget_check: %s)", self.band, e, self.cam.budget_check)

    def _decided(self, r: dict) -> None:
        now = time.time()
        for d in r.get("decided") or []:
            with self._lock:
                s = self.snaps.get(d["stem"])
            if s is None:                                # never expected; keep the archive order moving
                log.error("camera %sMHz: the flagger decided %s, which is not in flight", self.band, d["stem"])
                self.seq.skip(int(d["index"]))
                continue
            self.metrics.mark(s.stem, "decided", now)
            s.stats["lookahead"] = d.get("lookahead")
            try:
                self._post_futs.append(self._post_ex.submit(self._image, s))
            except Exception as e:                       # noqa: BLE001 (never expected: keep the archive order)
                log.error("camera %sMHz: imaging of %s not queued: %s", self.band, s.stamp, e)
                self._image_done(s, None, False)

    def _image(self, s: Snap) -> None:
        """Engine image_slot (camera mask + record), slot back to the ring, then the ordered archive step.  Every
        exit (any exception included, e.g. ENOSPC creating the work directory) gives the slot back -- unless the
        engine may still read it -- and puts or skips the snapshot's index in the sequencer, so the archive order
        never waits for it."""
        item = None
        hold = [False]                                   # after a timeout / death the engine may still read the slot
        try:
            item = self._image_snap(s, hold)
        except CameraStopped as e:
            self._stop(str(e))
        except Exception as e:                           # noqa: BLE001 (this snapshot is left out)
            log.error("camera %sMHz: image %s failed: %s", self.band, s.stamp, e)
        finally:
            self._image_done(s, item, hold[0])

    def _image_snap(self, s: Snap, hold: List[bool]):
        """The snapshot's images and record (stream engine) and their statistics: the archive item, or None when
        it has no image (all flagged, engine error)."""
        from ..v3 import engine_client as ec
        from ..stages import image as image_stage
        w = self.w
        prefix = w.work / s.stamp / f"img_{s.stamp}"
        prefix.parent.mkdir(parents=True, exist_ok=True)
        geom, ip = w.geom, self.pl.imaging
        req = dict(slot=str(s.slot), prefix=str(prefix), pixels=geom.pixels, scale=geom.scale, niter=ip.clean_niter,
                   phase_centre=lst.phase_centre(s.lst_hour), record_phase_centre=lst.phase_centre(s.lst_hour),
                   image=True, record=True, stem=s.stem, path=f"{s.stem}.ms", camera=True, store_key=s.group)
        t0 = time.perf_counter()
        r = None
        for attempt in (1, 2):                           # the engine keeps the mask until the image is done
            try:
                r = self.engine.request("image_slot", timeout=self.v3.engine_timeout_s, **req)
                break
            except ec.EngineError as e:                  # this snapshot (the engine is fine)
                if e.reply.get("fatal"):
                    raise CameraStopped(f"stream engine fatal error imaging {s.stamp}: {e}") from e
                if attempt == 2 or e.reply.get("permanent"):
                    log.error("camera %sMHz: image %s failed: %s", self.band, s.stamp, e)
                    return None
                log.warning("camera %sMHz: image %s failed (%s): made once more", self.band, s.stamp, e)
            except (ec.EngineDied, ec.EngineTimeout) as e:
                hold[0] = True
                raise CameraStopped(f"stream engine failed imaging {s.stamp}: {e}") from e
        img = r.get("image") or {}
        t_img = float((img.get("timing") or {}).get("TOTAL", 0.0))
        self.metrics.add_stage(s.group, "gpu:image", t_img)
        log.info("timing %sMHz camera stamp=%s phase=image elapsed=%.2f s gpu=%.2f s", self.band, s.stamp,
                 time.perf_counter() - t0, t_img)
        if img.get("status") == "empty":
            log.warning("V3_EMPTY %sMHz stamp=%s: all visibilities flagged, no image", self.band, s.stamp)
            return None
        files = [Path(f"{prefix}-I-image.fits"), Path(f"{prefix}-V-image.fits")]
        missing = [str(f) for f in files if not f.exists()]
        if missing:
            log.error("camera %sMHz: engine reported ok but %s are missing", self.band, missing)
            return None
        self.metrics.mark(s.stem, "imaged")
        try:
            return (s, files, image_stage.v_stats(files[1]),
                    frame_rms(str(files[0]), self.pl.movie.max_px, self.pl.movie.horizon_mask,
                              self.pl.movie.horizon_radius_fraction))
        except Exception as e:                           # noqa: BLE001
            log.error("camera %sMHz: statistics of %s failed: %s", self.band, s.stamp, e)
            return None

    def _image_done(self, s: Snap, item, hold: bool) -> None:
        """The slot back to the ring (after the two-stage fill has read it), then the snapshot's index into the
        sequencer: put (archived in stream order by the single archive thread) or skip (left out)."""
        try:
            if s.fill is not None:                       # two-stage: the buffer has the slot's input first
                try:
                    s.fill.result()
                except Exception as e:                   # noqa: BLE001
                    h = self.hours.get(s.group)
                    if h is not None and h.buf_error is None:
                        h.buf_error = f"flag buffer fill {s.stamp}: {e}"
            if not hold:
                try:
                    self.ring.release(s.slot)
                except Exception as e:                   # noqa: BLE001
                    log.error("slot release %s: %s", s.slot, e)
            if item is None:
                if not hold:
                    self._drop_mask(s)
                self._finish(s, False)
        except Exception as e:                           # noqa: BLE001 (the sequencer must still hear of it)
            log.error("camera %sMHz: after imaging %s: %s", self.band, s.stamp, e)
        finally:
            if item is None:
                self.seq.skip(s.index)
            else:
                self.seq.put(s.index, item)

    def _drop_mask(self, s: Snap) -> None:
        """A decided snapshot that will not be imaged: the engine frees its final mask (kept until the image is
        done, so that a failed image can be made again)."""
        try:
            if self.engine is not None and self.engine.alive and not self.fatal:
                self.engine.request("camera_drop", timeout=120.0, stems=[s.stem])
        except Exception as e:                           # noqa: BLE001 (only memory: ~3 MB per mask)
            log.warning("camera %sMHz: camera_drop %s: %s", self.band, s.stamp, e)

    def _emit_archive(self, i: int, item) -> None:
        """Sequencer emit: the next snapshot in stream order to the archive thread; one that cannot be queued is
        finished as failed (so its hour still completes)."""
        try:
            self._arch_futs.append(self._arch_ex.submit(self._archive, *item))
        except Exception as e:                           # noqa: BLE001 (e.g. the executor is shut down)
            log.error("camera %sMHz: archive %s not queued: %s", self.band, item[0].stamp, e)
            self._finish(item[0], False)

    def _archive(self, s: Snap, files: List[Path], vst: dict, frms: float) -> None:
        """In stream order: the causal QA decision, the trailing movie scale, then frame + fpack + archive."""
        ok = False
        try:
            dec = self.qa.decide(vst["rms"])
            vmax = self.scale.vmax(frms) if (self.pl.movie.enabled and self.pl.movie.scale_mode == "adaptive_i") \
                else self.pl.movie.fixed_vmax
            t0 = time.perf_counter()
            self.w._post_image(s.stamp, files, qa_extra=dict(camera_qa=dec, frame_rms=frms, movie_vmax=vmax),
                               vmax=vmax, v_stats=vst)
            self.metrics.add_stage(s.group, "cpu:archive", time.perf_counter() - t0)
            row = dict(self.w._qa[-1]) if self.w._qa else None
            if row is not None and row.get("stamp") == s.stamp:
                with self._lock:
                    h = self.hours.get(s.group)
                    if h is not None:
                        h.rows[row["ts"]] = row
            self.w._qa.clear()                           # rows are kept per hour here (and persisted per row)
            self.metrics.mark(s.stem, "archived")
            ok = True
        except Exception as e:                           # noqa: BLE001
            log.error("camera %sMHz: archive %s failed: %s", self.band, s.stamp, e)
        finally:
            shutil.rmtree(self.w.work / s.stamp, ignore_errors=True)
            self._finish(s, ok)

    def _finish(self, s: Snap, ok: bool) -> None:
        with self._lock:
            self.snaps.pop(s.stem, None)
            if not ok:
                h = self.hours.get(s.group)
                if h is not None:
                    h.failed.append(s.stem)
            self.book.done(s.stem, ok)
            for kind, hour, iv in self.book.events():    # submitted in order (one products thread)
                self._pq.submit(REALTIME, self._product_event, kind, hour, iv, time.time())

    # ------------------------------------------------------------------ products
    def _product_event(self, kind: str, hour: Hour, iv: Optional[Interval], t_ready: Optional[float] = None) -> None:
        """A real-time products event (t_ready: when it was queued; the wait until it starts is logged and kept
        in the hour's metrics, products_wait_s)."""
        if t_ready is not None:
            wait = time.time() - t_ready
            what = f"interval-{iv.index}" if kind == "interval" and iv is not None else kind
            log.info("timing %sMHz camera lst=%s phase=wait-%s elapsed=%.2f s", self.band, hour.group, what, wait)
            self.metrics.add_wait(hour.group, "interval" if kind == "interval" else kind, wait)
        try:
            if kind == "interval":
                self._interval_products(hour, iv)
            elif kind == "incomplete":
                self._hour_incomplete(hour)
            else:
                self._hour_done(hour)
        except Exception as e:                           # noqa: BLE001 (products never stop the stream)
            log.error("camera %sMHz %s: %s products failed: %s", self.band, hour.group, kind, e)
            h = self.hours.get(hour.group)
            if h is not None:
                h.errors.append(f"{kind}: {e}")

    # The two QA callbacks run inside HourBook.events, i.e. with self._lock held (_finish, run): no locking here,
    # and no exception may leave them (the bookkeeping would stop: no archive order, no teardown).
    def _causal_rejected(self, hour: Hour, stems: List[str]) -> set:
        """The stems of an interval made before its hour is complete that the causal QA rejected."""
        h = self.hours.get(hour.group)
        if h is None or not getattr(self.pl.hour_imaging, "qa_exclude", True):
            return set()
        return self._causal(h, stems)

    @staticmethod
    def _causal(h: HourState, stems: List[str]) -> set:
        out = set()
        for st in stems:
            try:
                if ((h.rows.get(lst.timestamp(st)) or {}).get("camera_qa") or {}).get("rejected"):
                    out.add(st)
            except Exception:                            # noqa: BLE001 (an unreadable row: not rejected)
                pass
        return out

    def _hour_rejected(self, hour: Hour) -> set:
        """A complete hour: hour mode's QA decision on its snapshots (kept for the QA files); the stems the
        10-min and 1-h products leave out.  Should the decision fail, the causal rejections stand (logged, in
        provenance hour.errors)."""
        h = self.hours.get(hour.group)
        if h is None:
            return set()
        qa_exclude = getattr(self.pl.hour_imaging, "qa_exclude", True)
        try:
            h.qa_hour = hour_reject(list(h.rows.values()))
            return {st for st in hour.done_ok() if lst.timestamp(st) in h.qa_hour[0]} if qa_exclude else set()
        except Exception as e:                           # noqa: BLE001
            log.error("camera %sMHz %s: hour-relative QA failed (%s): the causal rejections stand", self.band,
                      hour.group, e)
            h.errors.append(f"hour QA: {e}")
            h.qa_hour = None
            return self._causal(h, hour.done_ok()) if qa_exclude else set()

    def _argv(self, out: Path, products: List[str], lst_hour: int, exclude: List[str]) -> List[str]:
        hi = self.pl.hour_imaging
        argv = ["--band", str(self.band), "--out", str(out), "--products", ",".join(products), "--lst-hour",
                str(lst_hour), "--qa", "none", "--nproc", str(hi.nproc), "-v"]
        if exclude:
            out.parent.mkdir(parents=True, exist_ok=True)
            lf = out.parent / "exclude-stems.txt"
            lf.write_text("\n".join(exclude) + "\n")
            argv += ["--exclude-stems", f"@{lf}"]
        return argv + list(hi.extra_args)

    def _run_products(self, h: HourState, job: str, stems: List[str], exclude: List[str], products: List[str],
                      single: bool, mask, dest: Path, place) -> List[str]:
        """One products-engine call on `stems` without `exclude`; the files placed under dest.  Returns the placed
        files."""
        work = h.bdir / ".camera_work" / job
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        try:
            argv = self._argv(work / f"{self.band}MHz", products, h.lst_hour, exclude)
            t0 = time.perf_counter()
            r = self._products_request(
                "camera_products", timeout=self.pl.hour_imaging.timeout_seconds or 7200, store=str(h.store),
                stems=list(stems), argv=argv, single_interval=single, mask=mask,
                device_cache=self.cam.products_device_cache,
                log=str(h.bdir / "QA" / f"{self.band}MHz-camera-products.log"))
            wall = time.perf_counter() - t0
            self.metrics.memory(products_device_used_GB=high_water(r, "gpu_used_GB"),
                                products_pool_GB=high_water(r, "pool_GB"),
                                products_pool_used_GB=high_water(r, "pool_used_GB"))
            files = place(work, dest, stems)
            load = (r.get("timing") or {}).get("load + derive (CPU)")
            log.info("timing %sMHz camera lst=%s phase=%s elapsed=%.2f s n_snap=%d excluded=%d files=%d load=%s s "
                     "products=%s", self.band, h.group, job, wall, len(stems), len(exclude), len(files), _r(load),
                     ",".join(products))
            self.metrics.add_stage(h.group, f"gpu:{job.split('-')[0]}", wall)
            return files
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _interval_products(self, hour: Hour, iv: Interval) -> None:
        """One 10-min interval (hour mode's membership and name, schedule.HourBook; iv.exclude: the causal or, at the
        end of the hour, the hour-relative QA's rejections); an interval made again at the end of the hour replaces
        the files it was made with before."""
        if not self.cam.interval_products:
            return
        h = self.hours[hour.group]
        prods = cproducts.split_products(self.pl.hour_imaging.products)["interval"]
        if not prods:
            return
        old = list(h.intervals.get(iv.index, [])) if iv.replaces else []
        new: List[str] = []
        if iv.stems:                                     # made in a work directory, then renamed into place: a
            new = self._run_products(h, f"interval-{iv.index}", iv.stems, iv.exclude, prods, True,   # failure
                                     "camera", h.bdir / cproducts.CAMERA_DIR, cproducts.place_interval)  # keeps old
            h.intervals[iv.index] = new
        else:
            h.intervals.pop(iv.index, None)
        if iv.replaces:
            stale = [f for f in old if f not in set(new)]
            for f in stale:
                Path(f).unlink(missing_ok=True)
            why = "the hour-relative QA changed its exclusions" if iv.qa_redo else "its snapshots changed"
            log.info("CAMERA_INTERVAL_REDO %sMHz %s interval %d: %s by the end of the hour (%d snapshots, %d "
                     "excluded); %d earlier files replaced, %d removed", self.band, hour.group, iv.index, why,
                     len(iv.stems), len(iv.exclude), len(old) - len(stale), len(stale))

    def _step(self, h: HourState, name: str, fn, *a, **kw):
        """One hour-end step: its exception is logged and kept in provenance (hour.errors), the next steps run."""
        try:
            return fn(*a, **kw)
        except Exception as e:                           # noqa: BLE001 (one product never wedges the hour)
            log.error("camera %sMHz %s: %s failed: %s", self.band, h.group, name, e)
            h.errors.append(f"{name}: {e}")
            return None

    def _hour_done(self, hour: Hour) -> None:
        """Every snapshot of the hour is archived: store closed, QA files (hour-relative), then, one products-queue
        task each (StepChain: the next hour's 10-min intervals go between them), the 1-h images without hour
        mode's QA rejections (one request per image product, cproducts.product_groups) and the movie; then
        two-stage, provenance, metrics and the bookkeeping (_hour_steps_done, _hour_finish).  Each step has its
        own try (a failure is logged and kept in provenance hour.errors); the bookkeeping always runs, so a failed
        product never keeps the hour (or the same LST hour a sidereal day later) from ending."""
        h = self.hours.get(hour.group)
        if h is None:                                    # never expected: drop the hour's bookkeeping
            log.error("camera %sMHz %s: hour done without its state", self.band, hour.group)
            with self._lock:
                self.book.forget(hour.group)
            return
        end = dict(hour=hour, h=h, t_all=time.perf_counter(), stems=hour.done_ok(),
                   flag_now=dict(getattr(self, "_flag_now", {}) or {}))
        steps: List[tuple] = []
        try:
            end["excl"] = [s for s in end["stems"] if s in (hour.rejected or set())]
            end["rec"] = self._hour_record(hour, h, end["stems"], end["excl"])
            self._store_close(hour.group)
            end["rec"]["qa"] = self._step(h, "QA files", self._hour_qa_files, h, end["excl"], end["stems"]) or \
                {"error": "failed"}
            deep = cproducts.split_products(self.pl.hour_imaging.products)["deep"]
            if self.cam.hour_products and deep and end["stems"]:
                steps += [(f"hour products {g[0]}", functools.partial(self._hour_products, end, i, g))
                          for i, g in enumerate(cproducts.product_groups(deep))]
            if self.pl.movie.enabled:
                steps.append(("movie", functools.partial(self._hour_movie, end)))
        except Exception as e:                           # noqa: BLE001 (never expected; the bookkeeping still runs)
            log.error("camera %sMHz %s: hour end: %s", self.band, hour.group, e)
            h.errors.append(f"hour end: {e}")
        finally:
            StepChain(self._pq, REALTIME, steps, done=lambda ok: self._hour_steps_done(end),
                      on_error=functools.partial(self._step_failed, h)).start()

    def _step_failed(self, h: HourState, name: str, e: BaseException) -> None:
        log.error("camera %sMHz %s: %s failed: %s", self.band, h.group, name, e)
        h.errors.append(f"{name}: {e}")

    def _hour_products(self, end: Dict[str, object], i: int, products: List[str]) -> None:
        """One 1-h product (an I image with its V) of the camera, from the camera records."""
        h = end["h"]
        files = self._run_products(h, f"hour-{i}", end["stems"], end["excl"], products, False, "camera",
                                   h.bdir / cproducts.CAMERA_DIR, cproducts.place_deep)
        h.products.setdefault("deep", []).extend(files)

    def _hour_movie(self, end: Dict[str, object]) -> None:
        end["rec"]["movie"] = None
        end["rec"]["movie"] = self._movie(end["hour"].group, end["h"])

    def _hour_steps_done(self, end: Dict[str, object]) -> None:
        """The camera's hour-end steps are done: two-stage (its own chain, ending in _hour_finish) or the end."""
        handed = False
        try:
            if self.cam.two_stage and "rec" in end:
                handed = self._two_stage_start(end)
        except Exception as e:                           # noqa: BLE001 (never expected; the bookkeeping still runs)
            log.error("camera %sMHz %s: two-stage start: %s", self.band, end["h"].group, e)
            end["h"].errors.append(f"two-stage start: {e}")
        finally:
            if not handed:
                if self.cam.two_stage:
                    self._step(end["h"], "flag buffer", self._close_buffer, end["h"])
                self._hour_finish(end)

    def _store_close(self, group: str) -> None:
        try:
            self.engine.request("store_close", timeout=600.0, key=group)
        except Exception as e:                           # noqa: BLE001 (the file is complete either way)
            log.warning("camera %sMHz %s: store_close: %s", self.band, group, e)

    def _hour_incomplete(self, hour: Hour) -> None:
        """An hour the stream stopped in (fatal error): its 10-min and 1-h images would be made from part of the
        hour under hour mode's names, so none are made.  The intervals already made are moved to
        camera/incomplete/<UTC time>/, the record file is kept (a remake can use it), and provenance says
        status: incomplete with the reason and the snapshots that were in flight."""
        h = self.hours.get(hour.group)
        if h is None:
            with self._lock:
                self.book.forget(hour.group)
            return
        end = dict(hour=hour, h=h, t_all=time.perf_counter(), stems=hour.done_ok())
        try:
            end["rec"] = rec = self._hour_record(hour, h, end["stems"], [])
            rec["incomplete"] = dict(reason=self.fatal, in_flight=sorted(h.in_flight_at_stop))
            if self.engine is not None and self.engine.alive:
                self._store_close(hour.group)
            self._step(h, "flag buffer", self._close_buffer, h)
            moved = self._step(h, "quarantine", self._quarantine, h)
            rec["incomplete"]["quarantined"] = moved or []
            log.error("CAMERA_HOUR_INCOMPLETE %sMHz %s: the stream stopped in this hour (%s): no 10-min / 1-h "
                      "products; %d earlier interval files moved to %s/incomplete/, record file %s kept", self.band,
                      hour.group, self.fatal, len(moved or []), cproducts.CAMERA_DIR, h.store)
        except Exception as e:                           # noqa: BLE001 (the bookkeeping still runs)
            log.error("camera %sMHz %s: incomplete hour: %s", self.band, hour.group, e)
            h.errors.append(f"incomplete hour: {e}")
        finally:
            self._hour_finish(end)

    def _quarantine(self, h: HourState) -> List[str]:
        """Move the hour's products made so far (10-min intervals) to <band dir>/camera/incomplete/<UTC time>/,
        keeping their paths under camera/."""
        cam = h.bdir / cproducts.CAMERA_DIR
        dest = cam / "incomplete" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        moved = []
        for files in list(h.intervals.values()) + list(h.products.values()):
            for f in files:
                src = Path(f)
                if not src.exists():
                    continue
                try:
                    rel = src.relative_to(cam)
                except ValueError:
                    rel = Path(src.name)
                dst = dest / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                moved.append(str(dst))
        h.intervals.clear()
        h.products.clear()
        return moved

    def _hour_record(self, hour: Hour, h: HourState, stems: List[str], excl: List[str]) -> Dict[str, object]:
        return dict(band=self.band, date=self.pl.date, lst_label=hour.group, mode="camera",
                    run_label=self.pl.run_label, host=os.uname().nodename, gpu=self.gpu,
                    products_gpu=self.products_gpu, n_snapshots=len(stems),
                    skipped_inputs=list(self.skipped.get(hour.group, [])), failed_after_flagger=sorted(h.failed),
                    store=str(h.store), start_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(h.t_first)))

    def _hour_qa_files(self, h: HourState, excl: List[str], stems: List[str]) -> Dict[str, object]:
        _, qa_sum = write_camera_qa(h.bdir / "QA", self.band, list(h.rows.values()), h.qa_hour)
        qa_sum["excluded_from_hour"] = len(excl)
        qa_sum["rejected_stems"] = self._hour_rule_stems(h, stems)
        qa_sum["rejected_causal_stems"] = sorted(self._causal(h, stems))
        qa_sum["files_decision"] = "camera"              # two_stage after two-stage's exact QA replaced them
        return qa_sum

    @staticmethod
    def _hour_rule_stems(h: HourState, stems: List[str]) -> List[str]:
        """The stems hour mode's rule rejected on the camera snapshots' pilot V (the hour-relative decision)."""
        bad = (h.qa_hour or (set(), None, None))[0]
        return sorted(st for st in stems if lst.timestamp(st) in bad)

    def _movie(self, group: str, h: HourState):
        from .. import hour_lst
        mv, dt = hour_lst.movie_step(self.cfg, self.band, group, h.bdir)
        self.metrics.add_stage(group, "cpu:movie", dt)
        return mv

    def _hour_finish(self, end: Dict[str, object]) -> None:
        """Provenance, metrics and the record file of a finished hour (each step on its own), then, always, the
        bookkeeping: the hour's state, metrics, bad antennas and HourBook entry are dropped."""
        from .. import hour_lst
        hour, h = end["hour"], end["h"]
        stems = end["stems"]
        rec = end.get("rec") or dict(band=self.band, lst_label=hour.group, mode="camera")
        summ = None
        try:
            if h.intervals:
                h.products["interval"] = [f for k in sorted(h.intervals) for f in h.intervals[k]]
            qa_sum = rec.get("qa") or {}
            rec["products"] = {k: v for k, v in h.products.items()}
            rec["intervals_redone"] = hour.redone
            rec["intervals_redone_qa"] = hour.redone_qa
            fl0, fl1 = h.flagger_start, end.get("flag_now", {})
            rec["flagger"] = dict(getattr(self, "flagger_info", {}), counts_at_start=fl0, counts_at_end=fl1)
            qa_dir = h.bdir / "QA"
            summ = self._step(h, "metrics", self._hour_metrics, hour, stems, qa_dir, rec)
            if summ is not None:
                rec["metrics"] = str(qa_dir / f"{self.band}MHz-camera-metrics.json")
            rec["timing_s"] = dict(hour_stage=time.perf_counter() - end["t_all"])
            rec["errors"] = list(h.errors)
            rec["status"] = "incomplete" if hour.incomplete else ("ok" if not h.errors else "errors")
            v3b = dict(mode="camera", snapshot_io=self.v3.snapshot_io, peel_io=self.v3.peel_io,
                       prep_inmem=self.v3.prep_inmem, store_path=str(h.store), camera=vars(self.cam))
            with self._ba_lock:
                if hour.group in self._badants_info:
                    v3b["bad_antennas"] = self._badants_info[hour.group]
            if self._step(h, "provenance", hour_lst.write_provenance, self.cfg, self.band, hour.group, self.gpu, rec,
                          v3b) is None:
                rec["status"] = "errors"
            lat = (summ or {}).get("latency_s", {}).get("latency", {})
            log.info("camera %sMHz %s: hour done, %d snapshots, latency median %s s p90 %s s, products %s, errors %d, "
                     "QA rejected %d (causal %d) intervals_redone %d intervals_redone_qa %d", self.band, hour.group,
                     len(stems), _r(lat.get("median")), _r(lat.get("p90")), {k: len(v) for k, v in h.products.items()},
                     len(h.errors), qa_sum.get("rejected", 0), qa_sum.get("rejected_causal", 0), hour.redone,
                     hour.redone_qa)
            if not self.cam.keep_store and not h.errors and not hour.incomplete:
                self._delete_store(h.store)
            self.summary.setdefault("hours", {})[hour.group] = dict(
                n=len(stems), latency=lat, gpu_s=(summ or {}).get("gpu_s_total"), errors=len(h.errors),
                intervals_redone=hour.redone, intervals_redone_qa=hour.redone_qa, status=rec.get("status"))
        except Exception as e:                           # noqa: BLE001 (never expected)
            log.error("camera %sMHz %s: hour provenance: %s", self.band, hour.group, e)
        finally:
            self._forget_hour(hour, stems)

    def _hour_metrics(self, hour: Hour, stems: List[str], qa_dir: Path, rec: Dict[str, object]) -> dict:
        summ = self.metrics.hour_summary(hour.group, stems, dict(band=self.band, flagger_key=getattr(
            self, "flagger_info", {}).get("key"), two_stage=rec.get("two_stage")))
        write_json(qa_dir / f"{self.band}MHz-camera-metrics.json", summ)
        return summ

    @staticmethod
    def _delete_store(store: Path) -> None:
        from ..v3 import hourstore
        for p in (store, hourstore.idx_path(store), Path(f"{store}.lock")):
            try:
                Path(p).unlink()
            except OSError:
                pass

    def _forget_hour(self, hour: Hour, stems: List[str]) -> None:
        """Drop an ended hour's state (each part on its own: nothing may stop the rest)."""
        for what, fn in (("metrics", lambda: self.metrics.forget(stems, group=hour.group)),
                         ("bad antennas", lambda: self._forget_badants(hour.group))):
            try:
                fn()
            except Exception as e:                       # noqa: BLE001
                log.error("camera %sMHz %s: forgetting the %s: %s", self.band, hour.group, what, e)
        with self._lock:
            self.book.forget(hour.group)
            self.hours.pop(hour.group, None)
            self.skipped.pop(hour.group, None)
            self._ended.add(hour.group)

    def _forget_badants(self, group: str) -> None:
        with self._ba_lock:
            self._badants.pop(group, None)               # the same LST hour a sidereal day later looks up again
            self._badants_info.pop(group, None)

    # ------------------------------------------------------------------ two-stage
    def _two_stage_start(self, end: Dict[str, object]) -> bool:
        """Queue the hour's two-stage steps at TWO_STAGE priority, one products request per step (StepChain), so
        that the real-time products (the next hour's 10-min intervals) wait for at most one step: the whole-hour
        GPU AOFlagger on the hour's flag buffer; with camera.two_stage_qa exact, hour mode's pilot V statistic of
        every snapshot from its record with that mask (TWO_STAGE_QA_CHUNK snapshots per request); hour mode's QA
        decision (exact: also written to the QA files); each 10-min interval, then each 1-h product
        (cproducts.product_groups), in hour mode's places and names.  The last step, or a failed one, ends the
        hour (_hour_finish).  Returns False when nothing was queued (the caller ends it)."""
        h, stems = end["h"], end["stems"]
        ts: Dict[str, object] = dict(ok=False, qa_mode=self.cam.two_stage_qa)
        end["rec"]["two_stage"] = ts
        end["ts"] = ts
        end["t_ts"] = time.perf_counter()
        if h.buffer is None or h.buf_error:
            ts["error"] = h.buf_error or "no flag buffer"
            log.error("CAMERA_TWO_STAGE %sMHz %s: %s", self.band, h.group, ts["error"])
            self._close_buffer(h)
            return False
        p = functools.partial
        steps: List[tuple] = [("aoflag", p(self._ts_aoflag, end))]
        if self.cam.two_stage_qa == "exact":
            end["ts_rms"], end["ts_peak"] = {}, {}
            steps += [("qa", p(self._ts_qa, end, stems[i:i + TWO_STAGE_QA_CHUNK]))
                      for i in range(0, len(stems), TWO_STAGE_QA_CHUNK)]
        steps.append(("qa decision", p(self._ts_decide, end)))
        prods = cproducts.split_products(self.pl.hour_imaging.products)
        if prods["interval"]:
            b = interval_bounds(len(stems), self.book.n)
            steps += [(f"10-min products {k}", p(self._ts_interval, end, k, stems[b[k]:b[k + 1]], prods["interval"]))
                      for k in range(self.book.n) if b[k + 1] > b[k]]
        steps += [(f"1-h products {g[0]}", p(self._ts_deep, end, i, g))
                  for i, g in enumerate(cproducts.product_groups(prods["deep"]))]
        ts["steps"] = len(steps)
        StepChain(self._pq, TWO_STAGE, steps, done=p(self._ts_end, end), on_error=p(self._ts_failed, end),
                  stop_on_error=True).start()
        return True

    def _ts_failed(self, end: Dict[str, object], name: str, e: BaseException) -> None:
        end["ts"]["error"] = f"{name}: {e}"
        log.error("CAMERA_TWO_STAGE %sMHz %s: %s failed: %s", self.band, end["h"].group, name, e)

    def _ts_end(self, end: Dict[str, object], ok: bool) -> None:
        h, ts = end["h"], end["ts"]
        try:
            ts["ok"] = bool(ok)
            ts["two_stage_s"] = time.perf_counter() - end["t_ts"]
            self._close_buffer(h)
            if ok:
                log.info("timing %sMHz camera lst=%s phase=two_stage elapsed=%.2f s aoflag=%.2f s qa=%.2f s "
                         "products=%.2f s longest_step=%.2f s", self.band, h.group, ts["two_stage_s"],
                         ts.get("aoflag_s", 0.0), ts.get("qa_s", 0.0), ts.get("products_s", 0.0),
                         ts.get("longest_step_s", 0.0))
        except Exception as e:                           # noqa: BLE001 (the hour still ends)
            log.error("camera %sMHz %s: two-stage end: %s", self.band, h.group, e)
        finally:
            self._hour_finish(end)

    @staticmethod
    def _close_buffer(h: HourState) -> None:
        buf, h.buffer = h.buffer, None
        if buf is not None:
            try:
                buf.close()
            finally:
                shutil.rmtree(buf.root, ignore_errors=True)

    @staticmethod
    def _ts_mask(h: HourState, stems: List[str]) -> Dict[str, object]:
        buf = h.buffer
        return dict(whole_hour=dict(mask=str(buf.mask_path), n_alloc=buf.n_time, n_rows=buf.n_rows, nchan=buf.nchan,
                                    index={s: h.buf_index[s] for s in stems}, cross=[int(x) for x in buf.cross]))

    @staticmethod
    def _ts_step_time(ts: Dict[str, object], key: str, dt: float) -> None:
        ts[key] = ts.get(key, 0.0) + dt
        ts["longest_step_s"] = max(ts.get("longest_step_s", 0.0), dt)

    def _ts_aoflag(self, end: Dict[str, object]) -> None:
        """The whole-hour GPU AOFlagger on the hour's flag buffer: its mask file becomes the hour's mask."""
        h, ts = end["h"], end["ts"]
        t0 = time.perf_counter()
        req = dict(buffer=h.buffer.request(len(h.buf_index)), module=self.cam.kernels_module, pin=self.cam.kernels_pin,
                   strategy=self.pl.cal.aoflagger_strategy, mem_gb=self.v3.aoflag_gpu_mem_gb)
        r = self._products_request("aoflag", timeout=self.v3.aoflag_timeout_s, **req)
        ts["aoflag"] = r.get("stats")
        dt = time.perf_counter() - t0
        self._ts_step_time(ts, "aoflag_s", dt)
        self.metrics.add_stage(h.group, "gpu:two_stage_aoflag", dt)

    def _ts_qa(self, end: Dict[str, object], stems: List[str]) -> None:
        """camera.two_stage_qa exact: hour mode's pilot V statistics (rms: std of the central box of the
        snapshot's dirty Stokes V image with its own Briggs weights; peak: its max |V|) of these snapshots, from
        their records with the whole-hour mask (engine op camera_vqa)."""
        h, ts = end["h"], end["ts"]
        t0 = time.perf_counter()
        r = self._products_request("camera_vqa", timeout=self.pl.hour_imaging.timeout_seconds or 7200,
                                   store=str(h.store), stems=list(stems), mask=self._ts_mask(h, stems),
                                   band=self.band, phase_centre=lst.phase_centre(h.lst_hour))
        rms = r.get("rms") or {}
        peak = r.get("peak") or {}
        missing = [st for st in stems if st not in rms]
        if missing:
            raise RuntimeError(f"camera_vqa gave no value for {len(missing)} snapshots ({missing[0]} ...)")
        end["ts_rms"].update({st: float(rms[st]) for st in stems})
        end["ts_peak"].update({st: float(peak.get(st, float("nan"))) for st in stems})
        dt = time.perf_counter() - t0
        self._ts_step_time(ts, "qa_s", dt)
        self.metrics.add_stage(h.group, "gpu:two_stage_qa", dt)

    def _ts_decide(self, end: Dict[str, object]) -> None:
        """The two-stage products' QA exclusions.  exact: hour mode's QA files and decision (hour_lst.write_qa:
        its rule, columns, header and plot) on the whole-hour-flag statistics of every snapshot, written over the
        camera's QA/snapshot_qa_<band>MHz.csv, pilot_qa_rejected.txt and the plot, since the archive products in
        I/ and V/ leave out these snapshots (QA/camera_qa.jsonl keeps the camera's decisions); camera: the camera
        products' hour-relative decision (the camera snapshots' pilot V; the QA files hold it already).
        Provenance two_stage.qa lists the stems each rule rejected."""
        hour, h, ts, stems = end["hour"], end["h"], end["ts"], end["stems"]
        qa_exclude = getattr(self.pl.hour_imaging, "qa_exclude", True)
        camera = self._hour_rule_stems(h, stems)
        q: Dict[str, object] = dict(rule="hour", camera_rejected_stems=camera,
                                    causal_rejected_stems=sorted(self._causal(h, stems)))
        if self.cam.two_stage_qa == "exact":
            bad, qsum = self._ts_qa_files(h, stems, end["ts_rms"], end["ts_peak"])
            rejected = sorted(st for st in stems if lst.timestamp(st) in bad)
            q.update(statistics="pilot V of the snapshots with the whole-hour flags (their records)",
                     rejected_stems=rejected, median=qsum.get("median_rms"), mad_std=qsum.get("mad_std_rms"),
                     qa_s=ts.get("qa_s", 0.0),
                     files=[str(h.bdir / "QA" / f) for f in (f"snapshot_qa_{self.band}MHz.csv", "pilot_qa_rejected.txt")])
            if isinstance(end["rec"].get("qa"), dict):
                end["rec"]["qa"]["files_decision"] = "two_stage"
        else:
            _, med, sd = h.qa_hour or (set(), None, None)
            rejected = camera
            q.update(statistics="pilot V of the camera snapshots (camera flags)", rejected_stems=rejected,
                     median=med, mad_std=sd)
        q["rejected"] = len(rejected)
        q["excluded"] = list(rejected) if qa_exclude else []
        ts["qa"] = q
        log.info("camera %sMHz %s: two-stage QA (%s): %d rejected (camera hour-relative %d, causal %d)", self.band,
                 hour.group, self.cam.two_stage_qa, len(rejected), len(camera), len(q["causal_rejected_stems"]))

    def _ts_qa_files(self, h: HourState, stems: List[str], rms: Dict[str, float], peak: Dict[str, float]):
        """hour_lst.write_qa (hour mode's QA files, its decision) on the two-stage statistics: one row per
        snapshot in time order with the camera archive's pilot file name.  Returns (rejected timestamps,
        summary)."""
        from ..hour_lst import write_qa
        rows = []
        for st in stems:
            t = lst.timestamp(st)
            rows.append(dict(ts=t, rms=rms[st], peak=peak.get(st, float("nan")),
                             file=(h.rows.get(t) or {}).get("file") or lst.pilot_name(self.band, t)))
        rows.sort(key=lambda r: r["ts"])
        qa_dir = h.bdir / "QA"
        qa_dir.mkdir(parents=True, exist_ok=True)
        return write_qa(qa_dir, self.band, rows)

    def _ts_interval(self, end: Dict[str, object], k: int, stems: List[str], products: List[str]) -> None:
        """Hour mode's 10-min interval k (its snapshots: hour mode's membership of the hour's snapshots) from the
        camera records with the whole-hour mask, without the two-stage QA's exclusions, under hour mode's name in
        I/10min, V/10min."""
        h, ts = end["h"], end["ts"]
        excl = set(ts["qa"]["excluded"])
        t0 = time.perf_counter()
        files = self._run_products(h, f"two_stage_products-10min-{k}", stems, [s for s in stems if s in excl],
                                   list(products), True, self._ts_mask(h, stems), h.bdir, cproducts.place_interval)
        ts.setdefault("files", []).extend(files)
        self._ts_step_time(ts, "products_s", time.perf_counter() - t0)

    def _ts_deep(self, end: Dict[str, object], i: int, products: List[str]) -> None:
        """One of hour mode's 1-h products (an I image with its V) from the camera records with the whole-hour
        mask, without the two-stage QA's exclusions, in hour mode's places and names (hour_lst.place_products)."""
        h, ts, stems = end["h"], end["ts"], end["stems"]
        t0 = time.perf_counter()
        files = self._run_products(h, f"two_stage_products-deep-{i}", stems, list(ts["qa"]["excluded"]),
                                   list(products), False, self._ts_mask(h, stems), h.bdir, cproducts.place_deep)
        ts.setdefault("files", []).extend(files)
        self._ts_step_time(ts, "products_s", time.perf_counter() - t0)

    def _stop_hours(self) -> List[Hour]:
        """After a fatal stop (imaging and archiving have drained): the snapshots still in flight were never
        decided and will never be imaged, so they are failed (not counted as alive); every hour not ended yet is
        incomplete (HourBook.stop: no interval or hour events)."""
        with self._lock:
            inflight = list(self.snaps.values())
            self.snaps.clear()
            for s in inflight:
                if s.stem in self.book.where:
                    self.book.done(s.stem, False)
                h = self.hours.get(s.group)
                if h is not None:
                    h.failed.append(s.stem)
                    h.in_flight_at_stop.append(s.stem)
            stopped = self.book.stop()
        for s in inflight:
            self.seq.skip(s.index)
        if inflight:
            log.error("CAMERA_STOP %sMHz: %d snapshots in flight are left out (%s ... %s)", self.band, len(inflight),
                      inflight[0].stamp, inflight[-1].stamp)
        return stopped

    # ------------------------------------------------------------------ run
    def run(self) -> Dict[str, object]:
        """Process the source to its end (or until a fatal error).  Returns the run summary."""
        t_start = time.time()
        self._post_ex = ThreadPoolExecutor(max_workers=3, thread_name_prefix="camera-post")
        feeders = ThreadPoolExecutor(max_workers=max(1, self.cfg.cluster.max_feeders), thread_name_prefix="camera-feed")
        q: "queue.Queue" = queue.Queue()
        prod = None
        recycle = getattr(self.cfg.cluster, "zest_recycle_files", 25)
        try:
            self._setup()
            prod = threading.Thread(target=self._producer, args=(feeders, q), name="camera-source", daemon=True)
            prod.start()
            while True:
                x = q.get()
                if x is None:
                    break
                a, fut = x
                s = fut.result()
                if s is None or self.fatal:
                    if s is not None:
                        self.ring.release(s.slot)
                    continue
                if recycle and self._n_peeled and self._n_peeled % recycle == 0 and not self.v3.zest_persistent:
                    log.info("camera %sMHz: recycling zest daemon after %d files", self.band, self._n_peeled)
                    self.daemon.close()
                    self.daemon = self.w._start_daemon()
                try:
                    self._peel(s)
                    self._n_peeled += 1
                except Exception as e:                   # noqa: BLE001 (this snapshot is skipped)
                    log.error("camera %sMHz: zest %s failed: %s", self.band, s.stamp, e)
                    self._skip(s.stamp, s.slot, f"peel: {e}")
                    continue
                self._push(s)
            if not self.fatal:
                r = self.engine.request("camera_flush", timeout=self.v3.engine_timeout_s)
                self._account_flagger(self._group or "", r)
                self._decided(r)
        except CameraStopped as e:
            self._stop(str(e))
        except BaseException as e:
            self._stop(f"{type(e).__name__}: {e}")
            raise
        finally:
            for f in list(self._post_futs):
                try:
                    f.result()
                except Exception as e:                   # noqa: BLE001
                    log.error("camera %sMHz: post: %s", self.band, e)
            self._post_ex.shutdown(wait=True)
            for f in list(self._arch_futs):
                try:
                    f.result()
                except Exception as e:                   # noqa: BLE001
                    log.error("camera %sMHz: archive: %s", self.band, e)
            self._arch_ex.shutdown(wait=True)
            feeders.shutdown(wait=True)
            if prod is not None:
                prod.join(timeout=60)
            if self.fatal:
                for hour in self._stop_hours():
                    self._pq.submit(REALTIME, self._product_event, "incomplete", hour, None)
            else:
                with self._lock:
                    self.book.close_all()
                    for kind, hour, iv in self.book.events():
                        self._pq.submit(REALTIME, self._product_event, kind, hour, iv, time.time())
            self._pq.shutdown()                        # every product, two-stage steps included
            try:
                if self.engine is not None and self.engine.alive:
                    info = self.engine.request("camera_info", timeout=120)
                    self.summary["flagger"] = info.get("flagger")
            except Exception:                            # noqa: BLE001
                pass
            self._teardown()
        self.summary.update(band=self.band, source=self.source.describe(), pushed=self._n_pushed,
                            wall_s=time.time() - t_start, stopped=self.fatal, memory_high_water_GB=self.metrics.mem,
                            products_engine_restarts=self.products_restarts,
                            products_wait_max_s=dict(self.metrics.wait_max))
        return self.summary


def _r(x) -> str:
    return "-" if x is None else f"{x:.1f}"


def _out_of_memory(text: str) -> bool:
    """A GPU (CuPy / CUDA) or host out-of-memory error, from its message."""
    t = text.lower()
    return "outofmemory" in t.replace(" ", "") or "out of memory" in t or "memoryerror" in t


def build_source(cfg: Config, band: int, source: Optional[str], manifest: Optional[str],
                 cadence: Optional[str]) -> InputSource:
    """The configured input source, the command line's choices first."""
    cam = cfg.pipeline.camera
    kind = source or cam.source
    speed = cadence_speed(cadence if cadence is not None else cam.cadence)
    if kind != "replay":
        return make_source(kind, [], speed)
    mf = manifest or cam.manifest
    if mf:
        paths = read_manifest(mf)
    else:
        pl = cfg.pipeline
        paths = list_inputs(pl.data_root, band, pl.date, pl.hours, pl.lst_hours, pl.sun_cut)
    if not paths:
        raise SystemExit(f"camera {band}MHz: no inputs ({'manifest ' + mf if mf else 'data_root listing'})")
    return make_source("replay", paths, speed)


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m gpu_subband_imaging.camera.worker CONFIG_DIR BAND --gpu N`` (workers/run_camera.sh)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ap = argparse.ArgumentParser(prog="gsi-camera-worker")
    ap.add_argument("config_dir")
    ap.add_argument("band", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--products-gpu", type=int, default=None, help="GPU of the products engine (default: config)")
    ap.add_argument("--source", choices=["replay", "stream"], default=None)
    ap.add_argument("--manifest", default=None, help="replay: file with one input per line")
    ap.add_argument("--cadence", default=None, help="replay pacing: realtime | asap | speed factor")
    ap.add_argument("--summary", default=None, help="write the run summary JSON here")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config_dir)
    if cfg.pipeline.mode != "camera":
        raise SystemExit(f"{a.config_dir}: pipeline.yaml mode is {cfg.pipeline.mode!r}; camera runs need mode: camera")
    if a.band not in cfg.pipeline.bands:
        raise SystemExit(f"band {a.band} is not in pipeline.yaml bands {cfg.pipeline.bands}")
    src = build_source(cfg, a.band, a.source, a.manifest, a.cadence)
    pg = a.products_gpu if a.products_gpu is not None else cfg.pipeline.camera.products_gpu
    run = CameraRun(cfg, a.band, a.gpu, src, products_gpu=pg)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: run.request_stop("SIGTERM"))
    summ = run.run()
    text = json.dumps(summ, indent=1, default=str)
    if a.summary:
        Path(a.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(a.summary).write_text(text)
    log.info("camera %sMHz run summary: %s", a.band, text)
    return 1 if summ.get("stopped") else 0


if __name__ == "__main__":
    sys.exit(main())
