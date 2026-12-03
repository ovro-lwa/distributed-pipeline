"""gsi v3 engine: snapshot imaging from a shm slot + the band-hour store + the hour products,
on the worker's GPU (docs/v3_design.md 3.1, 3.3, 3.4; steps 4 and 6).

Runs in the ttcalx_imager venv (CuPy, cuFINUFFT, python-casacore) with the pipeline's src on
PYTHONPATH (v3.slots, v3.hourstore).  A superset of ttcalx_snapshot_daemon.py: one JSON request
per stdin line, one reply line "GSI_V3 <json>" per request on stdout, every reply carries the
request's "id".  The protocol owns the original stdout; everything a library prints goes to
stderr (the worker log).

Ops
  store_open  {path|null, backend ram|memmap, header{}}   open (resume) the hour store: records
              already in the GSIV file are loaded (checkpoint restart) -> {stems, n, nbytes}
  image_slot  {slot, prefix, pixels, scale, niter, phase_centre, record_phase_centre, image, record,
               stem, path, peel}
              image the PEELED slot at the LST-hour phase centre in memory, exactly as v2's
              chgcentre copy + MS read (rotate.chgcentre_uvw, snapshot.rephase, gpu_select,
              SnapshotImager.compute / write: <prefix>-I-image.fits, -V-image.fits, -qa.json)
              and/or turn it into the compact hour record (hourstore.records_from_snap: the
              record load_samples gives for the kept MS).  The reply comes once nothing reads
              the slot any more (FITS written, record stored): the caller may then reuse it.
  spill       {path}             RAM store -> memory-mapped GSIV file (V3_MEM_SPILL)
  camera_open {config, module, pin, strategy, budget}   camera mode (gsi v6, docs/v6_camera.md): the streaming
              flagger's settings (ttcalx_imager.camera_flag) and its GPU AOFlagger kernels (pinned); budget: the GPU
              budget checked at the first push (camera/budget.py; refused there with mode "refuse")
  camera_push {slot, stem, new_hour, new_block}   the peeled slot's cross-row amplitudes + OR-ed input flags into the
              streaming flagger -> {decided: [snapshots whose flags are now final]}; their masks wait in the
              engine for image_slot {camera: true}, which images the slot with the mask OR-ed into its flags
              (a copy; the slot keeps its input flags) and records the input-flag record + camera bit planes
  camera_flush {}                     end of the stream: every remaining snapshot decided
  camera_drop {stems}                 free the final masks of decided snapshots that will not be imaged (a mask
              stays until its image_slot succeeds, so a failed one can be made again)
  camera_info {}                      the flagger's summary (counts, timings, memory)
              Camera replies carry mem (now) and mem_peak (high-water since the previous camera reply, sampled
              every 0.25 s and before the products' memory is released)
  camera_products {store, stems, argv, single_interval, mask}   products engine: 10-min / 1-h images from
              the records of a camera band-hour store, derived with the camera's mask or (two-stage) the
              whole-hour AOFlagger's
  camera_vqa  {store, stems, mask, band, phase_centre}   products engine, two-stage QA: hour mode's pilot V
              statistics of each snapshot from its record with the whole-hour mask -> {rms: {stem: value},
              peak: {stem: value}}
  hour        {argv, expected, log}   the band-hour products from the store's records
              (ttcalx_imager.cli.run_hour_snaps: the same as ``ttcalx-image hour <argv>`` on the
              kept MSes / archive), the newest record of each expected stem; -> summary
  info / close

The GPU thread is the main loop (requests in order).  Records are built in a store thread and
FITS written in a writer thread while the GPU images the next snapshot.  casacore measures calls
(the rotations) stay on the main thread.

Backends: "gpu" (default) or "fake" (GSI_V3_ENGINE_BACKEND=fake, tests: no CuPy; writes tiny
FITS images, the records are real).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

PREFIX = "GSI_V3 "
FATAL_MARKERS = ("cudaErrorIllegalAddress", "cudaErrorLaunchFailure", "CUDA_ERROR_ILLEGAL_ADDRESS",
                 "cudaErrorMisaligned", "CUDA_ERROR_LAUNCH_FAILED", "an illegal memory access")


class Out:
    """The protocol stream (a dup of the original stdout); stdout itself goes to stderr."""

    def __init__(self):
        fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        self._f = os.fdopen(fd, "w")
        self._lock = threading.Lock()

    def reply(self, d):
        with self._lock:
            self._f.write(PREFIX + json.dumps(d, default=_jsonable) + "\n")
            self._f.flush()


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


# ----------------------------------------------------------------------------- rotation
def rotation(snap, image_centre, record_centre):
    """The rotations of a slot snapshot, None if neither centre is given:

    uvw_new, pd_image  (image_centre) the UVW of every row as chgcentre writes them and the PHASE_DIR
                       it writes: chgcentre's own (ra, dec) parse and per-antenna UVW at TIME
                       (bit-identical PHASE_DIR, UVW within 2e-7 m: scripts/v3_engine/chgcentre_check.py);
    R, pd_record       (record_centre) the hour record's R: rotate.snapshot_rotation with
                       rotate.parse_phase_centre -- the call load_samples / the v2 hour job make."""
    if not image_centre and not record_centre:
        return None
    from ttcalx_imager import rotate
    a1, a2 = np.asarray(snap.antenna1), np.asarray(snap.antenna2)
    pos = np.asarray(snap.meta["ant_pos"], np.float64)
    t0 = float(snap.time[0])
    out = dict(uvw_new=None, pd_image=None, R=None, pd_record=None)
    if image_centre:
        ra_c, dec_c = rotate.parse_phase_centre_chgcentre(image_centre)
        out.update(uvw_new=rotate.chgcentre_uvw(pos, a1, a2, t0, ra_c, dec_c), pd_image=(ra_c, dec_c))
    if record_centre:
        keep = a1 != a2
        ra_h, dec_h = rotate.parse_phase_centre(record_centre)
        R = rotate.snapshot_rotation(np.asarray(snap.uvw)[keep].astype(np.float64), a1[keep], a2[keep], pos, t0,
                                     ra_h, dec_h)
        out.update(R=np.asarray(R, np.float64), pd_record=(ra_h, dec_h))
    return out


def small_of(snap, req, rot):
    """The RawLoader 'small' dict of a slot snapshot (snapload._raw_to_shm's values), rotated.
    A rotated snapshot also carries its stored UVW (``uvw_stored``): an imager with zenith-frame snapshot
    gridding (ttcalx_imager.zenith, TTCALX_SNAP_ZEN=1 in imaging.gpu_env) grids in that frame; others ignore it."""
    m = snap.meta
    t = np.asarray(snap.time)
    rotated = rot is not None and rot["uvw_new"] is not None
    pd = rot["pd_image"] if rotated else (float(m["phase_dir"][0]), float(m["phase_dir"][1]))
    return dict(a1=np.asarray(snap.antenna1), a2=np.asarray(snap.antenna2),
                uvw=rot["uvw_new"] if rotated else np.asarray(snap.uvw, np.float64), wcol=np.asarray(snap.weight),
                time=float(t[0]), tstart=float(t.min()), tmid=float(t.mean()),
                freqs=np.array(m["freqs"], np.float64), chan_width=np.array(m["chan_width"], np.float64),
                phase_dir=(float(pd[0]), float(pd[1])), telescope=str(m.get("telescope") or "OVRO-LWA"),
                observer=str(m.get("observer") or ""), field_name=str(m.get("field_name") or ""),
                path=str(req.get("path") or req.get("slot")), stem=str(req.get("stem") or snap.stem), column="DATA",
                uvw_stored=np.asarray(snap.uvw, np.float64) if rotated else None)


def prepare(snap, req, rot, xp=np, h2d=None):
    """(small, DATA) of a slot snapshot as the imager would read them from v2's chgcentre'd MS copy:
    the rotated UVW of every row in ``small`` and DATA re-phased with rotate.rephase (on ``xp``:
    CuPy in the GPU backend, numpy in the fake one -- the same code).  h2d: the imager's host-to-device
    copy (ttcalx_imager.snapshot.h2d: through a page-locked staging buffer with TTCALX_PINNED_H2D=1, opt-in only;
    the same bytes as cp.asarray)."""
    from ttcalx_imager import rotate
    small = small_of(snap, req, rot)
    d = h2d(snap.data)[0] if h2d is not None else xp.asarray(snap.data)
    if rot is not None and rot["uvw_new"] is not None:
        d = rotate.rephase(d, np.asarray(snap.uvw)[:, 2], rot["uvw_new"][:, 2], small["freqs"], xp=xp)
    return small, d


# ----------------------------------------------------------------------------- backends
class GpuBackend:
    name = "gpu"

    def __init__(self):
        import ttcalx_imager
        # the imager's speed settings, as validated for v3 (ttcalx_imager.FAST_ENV: gram SVD, circulant local
        # RMS, chunk cache store, kept cuFFT plans, reserve auto, OOM fallback, ...; a variable already set in
        # the engine's environment wins).  An imager without use_fast_settings has them on by default.
        if hasattr(ttcalx_imager, "use_fast_settings"):
            ttcalx_imager.use_fast_settings()
        import cupy as cp
        from ttcalx_imager import gridder, snapshot
        from ttcalx_imager.snapshot import SnapshotImager
        self.cp, self.snapshot, self.gridder = cp, snapshot, gridder
        self.pool = cp.get_default_memory_pool()
        self.limit = int(float(os.environ.get("GSI_GPU_IMAGER_MEM_GB", "10")) * 1e9)
        self.pool.set_limit(size=self.limit)
        quantum = float(os.environ.get("GSI_SVD_QUANTUM", "0"))
        if quantum > 0:
            snapshot.snapshot_svd = _reuse_svd(quantum, self.pool, gridder)
        self.im = SnapshotImager()
        self.geom = None
        import ttcalx_imager
        self.imager = ttcalx_imager.__file__

    def _band_change(self, N, sc):
        """A new snapshot geometry (another band) without an hour stage in between: the zenith-frame gridder's
        tables / plans of the previous band go (ttcalx_imager.zenith, TTCALX_SNAP_ZEN; before_hour / after_hour clear
        them with gridder.clear_caches).  The production gridder's caches are keyed by geometry and kept as before."""
        if self.geom is not None and self.geom != (N, sc):
            zen = sys.modules.get("ttcalx_imager.zenith")
            if zen is not None and hasattr(zen, "clear"):
                zen.clear()
        self.geom = (N, sc)

    def image(self, snap, req, rot):
        """GPU part: (info, host products, t0)."""
        from ttcalx_imager import bands
        cp, snapshot = self.cp, self.snapshot
        t0 = time.perf_counter()
        T = {}
        t1 = time.perf_counter()
        small, d = prepare(snap, req, rot, xp=cp, h2d=getattr(snapshot, "h2d", None))
        cp.cuda.Device().synchronize()
        T["H2D + rephase"] = time.perf_counter() - t1
        N, sc = bands.wsclean_size(int(req["pixels"])), float(req["scale"])
        self._band_change(N, sc)
        L = snapshot.gpu_select(small, {"DATA": d, "FLAG": snap.flag}, sc, "IV")
        del d
        L["timing"].update(T)
        params = bands.SNAPSHOT_CLEAN_I.with_(niter=int(req.get("niter", 50000)))
        try:
            info, prods = self.im.compute(L, N, sc, req["prefix"], "IV", params)
        finally:
            del L
            self.pool.free_all_blocks()
        return info, prods, t0

    def write(self, info, prods, t0):
        return self.im.write(info, prods, t0)

    def free(self):
        """Cached GPU memory back (the engine's out-of-memory retry, the hour stage): the CuPy pools and the zenith-frame
        gridder's tables / plans (TTCALX_SNAP_ZEN; rebuilt by the next zenith-path snapshot), which otherwise stay
        resident while a snapshot routed to the production path runs."""
        zen = sys.modules.get("ttcalx_imager.zenith")
        if zen is not None and hasattr(zen, "clear"):
            zen.clear()
        self.pool.free_all_blocks()
        self.cp.get_default_pinned_memory_pool().free_all_blocks()

    def before_hour(self):
        """The snapshot imager's caches go (cuFINUFFT plans, w-term tables / factors / geometry, local-RMS
        circulant matrices, cuFFT plans); the hour stage gets the whole GPU (no pool limit), as v2's separate hour job.  At 82 MHz
        the cached snapshot plans left cuFINUFFT too little memory for the hour's setpts."""
        import gc
        self.gridder.clear_caches()
        circ = getattr(sys.modules.get("ttcalx_imager.clean"), "_CIRC_CACHE", None)
        if circ is not None:
            circ.clear()
        self.cp.fft.config.get_plan_cache().clear()
        gc.collect()
        self.free()
        self.pool.set_limit(size=0)

    def after_hour(self):
        """The hour's caches go before the next band-hour's snapshots: cuFINUFFT plans and w-term tables /
        factors / geometry (gridder.clear_caches), the local-RMS circulant matrices, the cuFFT plans."""
        import gc
        self.gridder.clear_caches()
        circ = getattr(sys.modules.get("ttcalx_imager.clean"), "_CIRC_CACHE", None)
        if circ is not None:
            circ.clear()
        self.cp.fft.config.get_plan_cache().clear()
        gc.collect()
        self.free()
        self.pool.set_limit(size=self.limit)

    def gpu_info(self):
        free, total = self.cp.cuda.runtime.memGetInfo()
        return dict(gpu_free_GB=free / 1e9, gpu_total_GB=total / 1e9, pool_GB=self.pool.total_bytes() / 1e9,
                    pool_used_GB=self.pool.used_bytes() / 1e9)


def _reuse_svd(quantum, pool, gridder):
    """ttcalx_snapshot_daemon.reuse_svd: snapshot_svd with wmax rounded up to ``quantum``."""
    def svd(N, sc, wf, tol):
        wq = math.ceil((float(wf) * 1.0001 + 1e-6) / quantum) * quantum
        key = (N, round(sc, 12), round(wq, 3), tol, 600)
        if key not in gridder._SVD_CACHE:
            gridder._SVD_CACHE.clear()
            pool.free_all_blocks()
            gridder._SVD_CACHE[key] = gridder.SvdWTerm(N, sc, wq, tol, nw=600)
        return gridder._SVD_CACHE[key]
    return svd


def is_permanent_input_failure(err) -> bool:
    """The imager marks errors that are a property of the input data (ttcalx_imager.beam.
    DegeneratePSFError: a snapshot whose uv coverage cannot give a usable PSF / restoring beam) with
    permanent_input_failure = True: a retry gives the same result, the worker gives the input up at once."""
    return bool(getattr(err, "permanent_input_failure", False))


def _degenerate_psf_error():
    try:
        from ttcalx_imager.beam import DegeneratePSFError
        return DegeneratePSFError
    except ImportError:                       # an imager without it: the same contract
        class DegeneratePSFError(ValueError):
            permanent_input_failure = True
        return DegeneratePSFError


class FakeBackend:
    """Tests: no GPU.  'Images' the selected Stokes I / V sums into 8 x 8 FITS files.  Test hooks
    by environment: GSI_V3_FAKE_SLEEP (s per image), GSI_V3_FAKE_FAIL (stem: error reply),
    GSI_V3_FAKE_DIE (stem: the process exits), GSI_V3_FAKE_FATAL (stem: a fatal CUDA-like error),
    GSI_V3_FAKE_DEGENERATE (stem: the imager's DegeneratePSFError, a permanent input failure),
    GSI_V3_FAKE_ZEN (any value: the info keys of the v5 imager's zenith router, every snapshot on the zenith path
    except stem GSI_V3_FAKE_ZEN_FAR, a ZenFar fallback), GSI_V3_FAKE_AOFLAG (op aoflag keeps the buffer's input mask
    instead of failing without a GPU), GSI_V3_FAKE_GPU_MEM (any value: gpu_info reports a 16 GB device whose pool
    holds 2 GB from before_hour to after_hour and nothing otherwise)."""
    name = "fake"
    imager = "fake"
    _pool_gb = 0.0

    def image(self, snap, req, rot):
        t0 = time.perf_counter()
        stem = str(req.get("stem") or snap.stem)
        time.sleep(float(os.environ.get("GSI_V3_FAKE_SLEEP", "0")))
        if os.environ.get("GSI_V3_FAKE_DIE") == stem:
            os._exit(17)
        if os.environ.get("GSI_V3_FAKE_FAIL") == stem:
            raise RuntimeError(f"fake failure for {stem}")
        if os.environ.get("GSI_V3_FAKE_FATAL") == stem:
            raise RuntimeError("CUDARuntimeError: cudaErrorIllegalAddress: an illegal memory access")
        if os.environ.get("GSI_V3_FAKE_DEGENERATE") == stem:
            raise _degenerate_psf_error()(f"degenerate PSF: max|uvw| = 21.7 lambda over 672 samples (fake, {stem})")
        small, d = prepare(snap, req, rot, xp=np)
        if os.environ.get("GSI_V3_FAKE_DUMP"):            # tests: what the GPU imager would get
            np.savez(f"{req['prefix']}-prep.npz", uvw=small["uvw"], data=d, phase_dir=np.array(small["phase_dir"]),
                     a1=small["a1"], a2=small["a2"])
        f = np.asarray(snap.flag)
        ok = ~(f[:, :, 0] | f[:, :, 3]) & (small["a1"] != small["a2"])[:, None]
        i_img = np.full((8, 8), float(np.abs(0.5 * (d[:, :, 0] + d[:, :, 3]))[ok].sum()), np.float32)
        v_img = np.full((8, 8), float(np.abs(0.5j * (d[:, :, 2] - d[:, :, 1]))[ok].sum()), np.float32)
        info = dict(ms=small["path"], stem=small["stem"], status="ok", timing={"fake": 0.0},
                    phase_dir=list(small["phase_dir"]), uvw_new_sum=float(np.abs(small["uvw"]).sum()))
        if os.environ.get("GSI_V3_FAKE_ZEN"):             # as ttcalx_imager.snapshot.image_arrays with TTCALX_SNAP_ZEN
            far = os.environ.get("GSI_V3_FAKE_ZEN_FAR") == stem
            info["zen_router"] = dict(K_h=20, K_z=11, routed=True, used=not far)
            if far:
                info["zen_far_n_min"] = -0.2
            else:
                info["zen"] = dict(K=11, Nz=1528, Nz_psf=2274)
        prods = [(f"{req['prefix']}-I-image.fits", i_img, "I"), (f"{req['prefix']}-V-image.fits", v_img, "V")]
        return info, prods, t0

    def write(self, info, prods, t0):
        from astropy.io import fits
        files = []
        for p, a, st in prods:
            h = fits.Header()
            h["CRVAL1"] = math.degrees(info["phase_dir"][0])
            h["CRVAL2"] = math.degrees(info["phase_dir"][1])
            fits.PrimaryHDU(a[None, None], header=h).writeto(p, overwrite=True)
            files.append(p)
        info["files"] = files
        info["timing"]["TOTAL"] = time.perf_counter() - t0
        return info

    def free(self):
        pass

    def before_hour(self):
        if os.environ.get("GSI_V3_FAKE_HOUR"):
            sys.modules["ttcalx_imager.hour"] = _fake_hour_module()
        self._pool_gb = 2.0

    def after_hour(self):
        self._pool_gb = 0.0

    def gpu_info(self):
        if not os.environ.get("GSI_V3_FAKE_GPU_MEM"):
            return {}
        return dict(gpu_free_GB=16.0 - 0.5 - self._pool_gb, gpu_total_GB=16.0, pool_GB=self._pool_gb,
                    pool_used_GB=self._pool_gb)


def _fake_hour_module():
    """Tests (GSI_V3_FAKE_HOUR): ttcalx_imager.hour with an image_hour_snaps that writes one tiny
    FITS per product image (the file names of the real one) and the summary JSON."""
    import types
    m = types.ModuleType("ttcalx_imager.hour")

    def _want_v(products, pols, qa):
        return True

    def image_hour_snaps(snaps, band, out_prefix, ra, dec, products=(), exclude_stems=(), timing=None, t0=None,
                         **kw):
        from astropy.io import fits
        mode = os.environ.get("GSI_V3_FAKE_HOUR")
        if mode == "fail":
            raise RuntimeError("fake hour failure")
        if mode.startswith("die_once:"):                  # tests: the first engine dies in the hour
            marker = Path(mode.split(":", 1)[1])
            if not marker.exists():
                marker.write_text(str(os.getpid()))
                os._exit(9)
        if mode.startswith("fail_once:"):                 # tests: fails in the first engine only
            marker = Path(mode.split(":", 1)[1])
            if not marker.exists():
                marker.write_text(str(os.getpid()))
                raise RuntimeError("Error setting non-uniform points. (fake, first engine)")
        snaps.sort(key=lambda x: x["time"])
        xs = set(exclude_stems)
        drop = [i for i, x in enumerate(snaps) if x["stem"] in xs]
        keep = [x for x in snaps if x["stem"] not in xs]
        val = float(sum(np.abs(np.asarray(x["I"])).sum() for x in keep))
        out = {}
        for p in products:
            files = []
            for k in range(p.n_intervals):
                sfx = "" if p.n_intervals == 1 else f"-t{k:04d}"
                names = ([f"{out_prefix}-{p.tag}{sfx}-image.fits"] if p.image_i else []) + \
                    ([f"{out_prefix}-{p.v_tag}{sfx}-image.fits"] if p.v_tag else [])
                for n in names:
                    fits.PrimaryHDU(np.full((1, 1, 4, 4), val, np.float32)).writeto(n, overwrite=True)
                files += names
            out[p.tag if p.image_i else p.v_tag] = [dict(name=f"{out_prefix}-{p.tag}", n_snap=len(keep), files=files)]
        summary = dict(band=band, n_loaded=len(snaps), rejected=drop, phase_centre=[math.degrees(ra), math.degrees(dec)],
                       qa=[dict(stem=x["stem"], time=x["time"]) for x in snaps], timing=dict(timing or {}),
                       products=out, n_samples=int(sum(x.n for x in keep)),
                       env={k: os.environ.get(k) for k in ("TTCALX_CHUNK_CACHE", "TTCALX_CACHE_RESERVE",
                                                            "TTCALX_CACHE_DEVICE")})
        if mode == "cache_fallback":                      # tests: as the imager after a GPU OOM fallback
            summary["cache_fallback"] = [dict(name=f"{out_prefix}-1h", error="OutOfMemoryError: fake",
                                              device_cache_GB=1.0)]
        json.dump(summary, open(f"{out_prefix}-summary.json", "w"), default=float)
        return summary
    m._want_v = _want_v
    m.image_hour_snaps = image_hour_snaps
    return m


# ----------------------------------------------------------------------------- camera mode
class CameraInputError(RuntimeError):
    """A snapshot the streaming flagger cannot take (another row layout or channel count, the wrong stem in the
    slot, an unreadable slot): refused before the flagger's state is touched."""


class CameraPushError(RuntimeError):
    """camera_push failed in the flagger.  appended: the flagger holds the snapshot (its decision comes with a
    later push / flush); recoverable: the flagger's state is consistent (TTCalX >= the failure-safe push)."""

    def __init__(self, err: BaseException, appended: bool, recoverable: bool):
        super().__init__(repr(err))
        self.err, self.appended, self.recoverable = err, bool(appended), bool(recoverable)


def is_out_of_memory(err: BaseException) -> bool:
    """A GPU (CuPy / CUDA) or host out-of-memory error."""
    return isinstance(err, MemoryError) or "OutOfMemory" in type(err).__name__ or "out of memory" in str(err).lower()


class CameraState:
    """The streaming flagger of a camera-mode engine (TTCalX ttcalx_imager.camera_flag.StreamingFlagger) and the
    final masks waiting for their snapshots' image_slot.  GPU backend: the AOFlagger kernels of q.module (or the
    installed ttcalx_imager.aoflag_gpu), checked against q.strategy and q.pin as v3.aoflag_engine gpu does; fake
    backend (tests): the numpy flagger with camera_flag.ThresholdStrategy."""

    def __init__(self, q, fake: bool, gpu_info=None, free=None):
        from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
        from ttcalx_imager import camera_flag
        self.cf = camera_flag
        self.free = free                      # the backend's cached GPU memory back (the out-of-memory retry)
        self.config = camera_flag.CameraFlagConfig(**dict(q.get("config") or {}))
        self.fake = fake
        self.budget_req = dict(q.get("budget") or {})
        self.gpu_info = gpu_info
        self.budget = None                    # the check's numbers, sent once with the first push's reply
        self._budget_sent = False
        self.kernels = None
        self.ag = None
        if not fake:
            agp.use_kernel_cache()
            self.ag = agp.load_flagger(q.get("module") or "", q.get("strategy"), q.get("pin") or "")
            if not hasattr(self.ag, "flag_window_amp"):
                raise agp.FlaggerUnavailable("the GPU AOFlagger has no flag_window_amp (TTCalX < 0.6.0)")
            self.kernels = agp.kernel_provenance(self.ag)
        self.flagger = None
        self.cross = None
        self.masks = {}                       # stem -> final mask (n_cross, nchan) bool, until its image_slot
        self.lock = threading.Lock()

    def describe(self):
        return dict(key=self.config.key(), config=self.config.as_dict(), kernels=self.kernels,
                    backend="numpy" if self.fake else "cupy")

    def _check_budget(self, n_rows: int, n_chan: int) -> None:
        """The band's GPU budget (gpu_subband_imaging.camera.budget) before the flagger allocates its state;
        mode "refuse" raises when the stream pool cannot hold the flagger and snapshot imaging."""
        from gpu_subband_imaging.camera import budget as cb
        b = self.budget_req
        mode = b.get("mode", "off")
        if mode == "off":
            return
        est = getattr(self.cf, "estimate_memory", None)
        if est is None:
            print("camera GPU budget: not checked (ttcalx_imager.camera_flag has no estimate_memory)", file=sys.stderr,
                  flush=True)
            return
        info = (self.gpu_info() if self.gpu_info else None) or {}
        rep = cb.check(est(n_rows, n_chan, self.config), pool_gb=float(b["pool_gb"]),
                       imaging_gb=float(b.get("imaging_gb", 0.0)), zest_gb=float(b.get("zest_gb", 0.0)),
                       products_gb=float(b.get("products_gb", 0.0)), device_total_gb=info.get("gpu_total_GB"),
                       host_available_gb=cb.mem_available_gb())
        rep.update(mode=mode, n_rows=int(n_rows), n_chan=int(n_chan), store=self.config.store)
        self.budget = rep
        for m in rep["errors"] + rep["warnings"]:
            print(f"camera GPU budget: {m}", file=sys.stderr, flush=True)
        if rep["errors"] and mode == "refuse":
            raise RuntimeError("camera GPU budget (camera.budget_check: refuse): " + "; ".join(rep["errors"]))

    def _start(self, snap):
        a1, a2 = np.asarray(snap.antenna1), np.asarray(snap.antenna2)
        cross = np.flatnonzero(a1 != a2)
        nf = int(np.asarray(snap.data).shape[1])
        self._check_budget(cross.size, nf)
        self.a1, self.a2 = a1.copy(), a2.copy()
        self.cross = cross
        if self.fake:
            self.flagger = self.cf.StreamingFlagger(self.cross.size, nf, self.config, backend="numpy",
                                                    strategy=self.cf.ThresholdStrategy())
        else:
            self.flagger = self.cf.StreamingFlagger(self.cross.size, nf, self.config, backend="cupy",
                                                    aoflag_module=self.ag)

    def _reply(self, ds, t0):
        out = []
        for d in ds:
            self.masks[str(d.tag)] = d.mask
            out.append(dict(stem=str(d.tag), index=int(d.index), block=int(d.block), lookahead=int(d.lookahead)))
        f = self.flagger
        st = f.stats if f is not None else {}
        r = dict(status="ok", decided=out, pending=f.pending() if f is not None else 0,
                 wall=time.perf_counter() - t0, timing=dict(st.get("timing", {})), flags=dict(st.get("flags", {})),
                 store_overflow=st.get("store_overflow", 0), store_underflow=st.get("store_underflow", 0),
                 lane_truncated=st.get("lane_truncated", 0), flagger_memory=f.memory() if f is not None else {})
        if self.budget is not None and not self._budget_sent:
            r["budget"] = self.budget
            self._budget_sent = True
        return r

    def push(self, slot, stem, new_hour, new_block=False):
        """One snapshot into the flagger.  CameraInputError: refused, the state untouched (the worker skips the
        input).  A GPU out of memory in the flagger is retried once after freeing the cached memory: the push again
        when nothing was appended, else the decisions (TTCalX's failure-safe push, StreamingFlagger.decide).
        Anything else, or a second failure: CameraPushError (appended / recoverable for the worker)."""
        from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
        from gpu_subband_imaging.v3 import slots
        t0 = time.perf_counter()
        try:
            snap = slots.view_slot(slot, writable=False)
        except Exception as e:
            raise CameraInputError(f"slot {slot}: {e!r}") from e
        if snap.stem not in stem and stem not in snap.stem:
            raise CameraInputError(f"slot {slot} holds {snap.stem}, request is for {stem}")
        if self.fake and os.environ.get("GSI_V3_FAKE_PUSH_BAD") == stem:
            raise CameraInputError(f"{stem}: rows differ from the stream's first snapshot (fake)")
        with self.lock:
            if self.flagger is None:
                self._start(snap)
            elif not (np.array_equal(snap.antenna1, self.a1) and np.array_equal(snap.antenna2, self.a2)):
                raise CameraInputError(f"{stem}: rows differ from the stream's first snapshot (one row layout per "
                                       f"stream)")
            elif int(np.asarray(snap.data).shape[1]) != self.flagger.n_chan:
                raise CameraInputError(f"{stem}: {np.asarray(snap.data).shape[1]} channels, the stream has "
                                       f"{self.flagger.n_chan}")
            d = np.asarray(snap.data)[self.cross]
            amp = np.empty(d.shape, np.float32)
            agp.amplitude_into(d, amp, np.empty(d.shape, np.float32))   # |V| as the kernels / the hour-mode buffer
            mask = np.asarray(snap.flag)[self.cross].any(axis=2)
            del d, snap
            f = self.flagger
            safe = hasattr(f, "decide")       # TTCalX's failure-safe push (an exception leaves the state usable)
            n0 = f.n
            self._fake_failure(stem)
            retried = None
            try:
                ds = f.push(amp, mask, new_hour=new_hour, new_block=new_block, tag=stem)
            except Exception as e:
                if not (safe and is_out_of_memory(e)):
                    raise CameraPushError(e, appended=f.n > n0, recoverable=safe) from e
                retried = repr(e)[:300]
                print(f"camera_push {stem}: GPU out of memory in the flagger ({retried}): freeing the cached memory, "
                      f"retrying once", file=sys.stderr, flush=True)
                self._free_memory()
                try:
                    ds = f.decide() if f.n > n0 else f.push(amp, mask, new_hour=new_hour, new_block=new_block,
                                                              tag=stem)
                except Exception as e2:
                    raise CameraPushError(e2, appended=f.n > n0, recoverable=True) from e2
            r = self._reply(ds, t0)
            if retried:
                r["retried"] = retried
            return r

    def _free_memory(self):
        try:
            self.flagger.strategy.release()
        except Exception:
            pass
        if self.free is not None:
            self.free()
        time.sleep(1.0)

    def _fake_failure(self, stem):
        """Tests (fake backend): GSI_V3_FAKE_PUSH_OOM=<stem> makes that push's deciding run out of memory once;
        GSI_V3_FAKE_PUSH_FAIL=<stem> makes it fail (not out of memory) after the snapshot is appended."""
        if not self.fake or self.flagger is None:
            return
        f = self.flagger
        kind = "oom" if os.environ.get("GSI_V3_FAKE_PUSH_OOM") == stem else \
            "fail" if os.environ.get("GSI_V3_FAKE_PUSH_FAIL") == stem else None
        if kind is None:
            return
        real = f._decide_ready

        def once(final):
            f._decide_ready = real
            if kind == "oom":
                raise MemoryError(f"Out of memory allocating 1,073,741,824 bytes (fake, {stem})")
            raise RuntimeError(f"camera flagger: fake failure deciding after {stem}")
        f._decide_ready = once

    def flush(self):
        t0 = time.perf_counter()
        with self.lock:
            ds = self.flagger.flush() if self.flagger is not None else []
            return self._reply(ds, t0)

    def take(self, stem):
        """The snapshot's final mask; it stays until ``done`` (its image and record succeeded) or ``drop``, so a
        failed image_slot can be made again."""
        with self.lock:
            m = self.masks.get(stem)
        if m is None:
            raise RuntimeError(f"{stem}: no final camera mask (not decided yet, already imaged, or dropped)")
        return m

    def done(self, stem):
        with self.lock:
            return self.masks.pop(stem, None) is not None

    def flagged(self, snap, mask):
        """snap with a FLAG copy that has `mask` OR-ed into the 4 correlations of the cross rows (what
        v3/aoflag_gpu_path.apply_mask writes into a slot in hour mode)."""
        import dataclasses
        f = np.array(snap.flag, copy=True)
        f[self.cross] |= np.asarray(mask, bool)[:, :, None]
        return dataclasses.replace(snap, flag=f)

    def summary(self):
        s = self.flagger.summary() if self.flagger is not None else dict(key=self.config.key())
        s["waiting_masks"] = len(self.masks)
        s["kernels"] = self.kernels
        return s

    def close(self):
        if self.flagger is not None:
            self.flagger.close()
            self.flagger = None
        self.masks.clear()


# ----------------------------------------------------------------------------- engine
class Engine:
    def __init__(self, backend, out: Out):
        self.b, self.out = backend, out
        self.store = None
        self.store_lock = threading.Lock()
        self.store_ex = ThreadPoolExecutor(1, thread_name_prefix="v3-store")
        self.write_ex = ThreadPoolExecutor(1, thread_name_prefix="v3-write")
        self.outstanding = set()
        self._olock = threading.Lock()
        self.n_images = 0
        self.n_records = 0
        self.camera = None                    # camera mode: CameraState (op camera_open)
        self.memwatch = None                  # camera mode: GPU memory high-water between replies
        self.stores = {}                      # camera mode: band-hour key -> HourStore (op store_open with key)

    # -- helpers ------------------------------------------------------------------------------------
    def _track(self, fut: Future) -> Future:
        with self._olock:
            self.outstanding.add(fut)
        fut.add_done_callback(lambda f: self._untrack(f))
        return fut

    def _untrack(self, f):
        with self._olock:
            self.outstanding.discard(f)

    def drain(self):
        """Wait for every record / FITS write in flight."""
        while True:
            with self._olock:
                futs = list(self.outstanding)
            if not futs:
                return
            for f in futs:
                try:
                    f.result()
                except Exception:
                    pass

    def _when_done(self, futs, build):
        """Reply build(results) once every future is done (results: value or exception)."""
        futs = [f for f in futs if f is not None]
        if not futs:
            self.out.reply(build([]))
            return
        left = [len(futs)]
        lock = threading.Lock()

        def cb(_):
            with lock:
                left[0] -= 1
                last = left[0] == 0
            if last:
                res = []
                for f in futs:
                    e = f.exception()
                    res.append(e if e is not None else f.result())
                try:
                    r = build(res)
                except Exception as e:          # never lose a reply
                    r = dict(status="error", error=f"reply: {e!r}")
                self.out.reply(r)
        for f in futs:
            f.add_done_callback(cb)

    # -- ops ------------------------------------------------------------------------------------------
    def op_store_open(self, q):
        """Open (resume) the hour store; with q.key (camera mode) one of several keyed stores (one per band-hour,
        the others stay open for the snapshots still being imaged)."""
        from gpu_subband_imaging.v3 import hourstore
        key = q.get("key")
        if key is None:
            self.drain()
        path = q.get("path")
        header = dict(q.get("header") or {}) or None
        if header is not None:                   # as hourstore serve: pd_new from the imager's own parse
            import ttcalx_imager
            from ttcalx_imager.rotate import parse_phase_centre
            pc = q.get("phase_centre")
            header.setdefault("phase_centre", pc)
            header["pd_new"] = list(parse_phase_centre(pc)) if pc else None
            header["imager"] = ttcalx_imager.__file__
        with self.store_lock:
            if key is not None:
                old = self.stores.pop(str(key), None)
                if old is not None:
                    old.close()
            elif self.store is not None:
                self.store.close()
                self.store = None
            verify = True
            if path:
                _break_abandoned_lock(path, q.get("abandoned") or [])
            if path and Path(path).exists() and Path(path).stat().st_size > 0:
                # a killed engine may have left a torn tail / a dropped index line: truncate it
                # (the records before it are kept; the snapshot in flight is redone by the caller)
                hourstore.repair(path, log=lambda m: print(f"V3_STORE repair {path}: {m}", file=sys.stderr,
                                                           flush=True))
                verify = False                   # repair checked every crc
            st = hourstore.HourStore(path, backend=q.get("backend", "ram"), header_meta=header, verify=verify)
            if key is not None:
                self.stores[str(key)] = st
            else:
                self.store = st
            return dict(status="ok", path=str(st.path) if st.path else None, backend=st.backend, n=len(st),
                        stems=sorted(st.latest()), nbytes=st.nbytes())

    def _build_record(self, snap, req, rot, planes=None):
        """The snapshot's hour record; planes = (snap, camera mask): a camera record (the input flags + the
        camera bit planes, hourstore.camera_planes)."""
        from gpu_subband_imaging.v3 import hourstore
        t0 = time.perf_counter()
        if rot is not None and rot["R"] is not None:
            rec = hourstore.records_from_snap(snap, rot["pd_record"][0], rot["pd_record"][1], want_v=True,
                                              peel=req.get("peel"), stem=req.get("stem"), path=req.get("path"),
                                              R=rot["R"])
        else:
            rec = hourstore.records_from_snap(snap, None, None, want_v=True, peel=req.get("peel"),
                                              stem=req.get("stem"), path=req.get("path"))
        if planes is not None:
            rec.arrays.update(hourstore.camera_planes(*planes))
        t1 = time.perf_counter()
        with self.store_lock:
            key = req.get("store_key")
            st = self.store if key is None else self.stores.get(str(key))
            if st is None:
                raise RuntimeError(f"no hour store open{'' if key is None else ' for ' + str(key)} (store_open first)")
            rec = st.append(rec)
        self.n_records += 1
        return dict(stem=rec.stem, n_kept=rec.n, nbytes=rec.nbytes(), build_s=t1 - t0,
                    append_s=time.perf_counter() - t1, seq=rec.entry.get("seq"))

    def op_image_slot(self, q):
        """Not answered here: the reply comes from _when_done once the slot is free again."""
        from gpu_subband_imaging.v3 import slots
        rid = q.get("id")
        t0 = time.perf_counter()
        snap = slots.view_slot(q["slot"], writable=False)
        state = snap.meta["_slot"]["state"]
        want = q.get("require_state", slots.PEELED)
        if want is not None and state != want:
            raise RuntimeError(f"slot {q['slot']} is {slots.STATE_NAMES.get(state, state)}, "
                               f"expected {slots.STATE_NAMES.get(want, want)}")
        if q.get("stem") and snap.stem not in str(q["stem"]):
            raise RuntimeError(f"slot {q['slot']} holds {snap.stem}, request is for {q['stem']}")
        rot = rotation(snap, q.get("phase_centre"), q.get("record_phase_centre") if q.get("record") else None)
        t_rot = time.perf_counter() - t0
        snap_img, planes = snap, None
        if q.get("camera"):                   # camera mode: the streaming flagger's final mask of this snapshot
            if self.camera is None:
                raise RuntimeError("image_slot camera=true before camera_open")
            mask = self.camera.take(str(q.get("stem") or snap.stem))
            snap_img = self.camera.flagged(snap, mask)
            planes = (snap, mask) if q.get("record") else None
        rec_f = self._track(self.store_ex.submit(self._build_record, snap, q, rot, planes)) \
            if q.get("record") else None
        img_f = None
        err = None
        if q.get("image", True):
            try:
                info, prods, t_img = self._image_retry(snap_img, q, rot)
                img_f = self._track(self.write_ex.submit(self.b.write, info, prods, t_img))
                self.n_images += 1
            except Exception as e:              # reported after the record is done (slot in use)
                err = e
        del snap, snap_img, planes

        def build(res):
            r = dict(id=rid, op="image_slot", stem=q.get("stem"), timing=dict(rotation=t_rot))
            out = dict(zip([k for k, f in (("record", rec_f), ("image", img_f)) if f is not None], res))
            errors = []
            if err is not None:
                errors.append(f"image: {err!r}")
                r["fatal"] = any(m in repr(err) for m in FATAL_MARKERS)
                if is_permanent_input_failure(err):
                    r["permanent"] = True             # bad input data: the worker does not retry it
                    print(f"permanent input failure imaging {q.get('stem')}: {err!r}", file=sys.stderr, flush=True)
                elif not isinstance(err, MemoryError):
                    traceback.print_exception(type(err), err, err.__traceback__, file=sys.stderr)
            for k in ("record", "image"):
                v = out.get(k)
                if isinstance(v, BaseException):
                    errors.append(f"{k}: {v!r}")
                    r["fatal"] = r.get("fatal", False) or any(m in repr(v) for m in FATAL_MARKERS)
                elif v is not None:
                    r[k] = _image_summary(v) if k == "image" else v
            if q.get("image", True) and img_f is None and err is None:
                errors.append("image: not run")
            r["status"] = "error" if errors else "ok"
            if errors:
                r["error"] = "; ".join(errors)
            elif q.get("camera") and self.camera is not None:
                self.camera.done(str(q.get("stem") or ""))     # imaged and recorded: the mask goes
            r["timing"]["total"] = time.perf_counter() - t0
            return r
        self._when_done([rec_f, img_f], build)
        return None

    def _image_retry(self, snap, q, rot):
        try:
            return self.b.image(snap, q, rot)
        except Exception as e:
            if "OutOfMemory" not in type(e).__name__ and "out of memory" not in str(e).lower():
                raise
            print(f"GPU out of memory imaging {q.get('stem')}: freeing the pool, retrying once", file=sys.stderr,
                  flush=True)
            self.b.free()
            time.sleep(2.0)
            return self.b.image(snap, q, rot)

    def op_spill(self, q):
        self.drain()
        with self.store_lock:
            if self.store is None:
                raise RuntimeError("no hour store open")
            before = self.store.backend
            p = self.store.spill(q.get("path"))
            return dict(status="ok", path=str(p), before=before, backend=self.store.backend, n=len(self.store))

    def op_hour(self, q):
        from ttcalx_imager import cli, gsiv
        self.drain()
        t0 = time.perf_counter()
        with self.store_lock:
            if self.store is None:
                raise RuntimeError("no hour store open")
            latest = self.store.latest()
            src = str(self.store.path) if self.store.path else "ram"
        expected = q.get("expected")
        stems = sorted(latest) if expected is None else sorted(expected)
        missing = [s for s in stems if s not in latest]
        if missing:
            return dict(status="error", error=f"{len(missing)} expected snapshot(s) have no record: {missing[:10]}",
                        missing=missing)
        extra = sorted(set(latest) - set(stems))
        recs = [latest[s] for s in stems]
        self.b.before_hour()
        log = q.get("log")
        # the device chunk cache leaves the multiscale CLEAN the workspace it needs (ttcalx_imager hour.py
        # TTCALX_CACHE_RESERVE=auto, estimated from the image size and the scales; the 5 GB default margin
        # ran out of GPU memory at 64 / 69 MHz on a 16 GB card), and a GPU OOM despite that is imaged again
        # without the device cache (the imager's fallback, on by default).  The cache does not change the
        # products.  A TTCALX_CACHE_RESERVE in the engine's environment wins.
        own_reserve = "TTCALX_CACHE_RESERVE" not in os.environ
        if own_reserve:
            os.environ["TTCALX_CACHE_RESERVE"] = "auto"
        # device_cache=False (the worker's fresh-engine retry of an hour that ran out of GPU memory): no device chunk
        # cache at all, so the retry cannot run out the same way (same images; ~6.5 GB at 18 MHz instead of ~16)
        no_dev = q.get("device_cache") is False
        old_dev = os.environ.get("TTCALX_CACHE_DEVICE")
        if no_dev:
            os.environ["TTCALX_CACHE_DEVICE"] = "0"
        try:
            with (open(log, "a") if log else contextlib.nullcontext(sys.stderr)) as fh, \
                    contextlib.redirect_stdout(fh):
                T = {}
                s = cli.run_hour_snaps(list(q["argv"]), lambda ra, dec, want_v: gsiv.lazy_snaps(
                    [(r.meta, r.arrays, src) for r in recs], ra, dec, want_v=want_v), timing=T, t0=t0)
        finally:
            if own_reserve:
                os.environ.pop("TTCALX_CACHE_RESERVE", None)
            if no_dev:
                if old_dev is None:
                    os.environ.pop("TTCALX_CACHE_DEVICE", None)
                else:
                    os.environ["TTCALX_CACHE_DEVICE"] = old_dev
            self.b.after_hour()
        return dict(status="ok", n_loaded=s.get("n_loaded"), rejected=s.get("rejected"),
                    qa_stems=[x["stem"] for x in s.get("qa", [])], timing=s.get("timing"),
                    phase_centre=s.get("phase_centre"), extra_records=extra, wall=time.perf_counter() - t0,
                    cache_fallback=s.get("cache_fallback"),
                    products={k: [dict(name=o["name"], n_snap=o["n_snap"], beam=o.get("beam")) for o in v]
                              for k, v in s.get("products", {}).items()})

    def op_aoflag(self, q):
        """v3.aoflag_engine gpu: TTCalX's bit-exact GPU AOFlagger (flag_hour_amp; q.module or the installed
        ttcalx_imager.aoflag_gpu, checked against q.strategy and q.pin) on the band-hour flag buffer the worker
        filled in pass 1 (v3/aoflag_gpu_path.py); the buffer's mask file becomes the final mask.  The flagger's
        block and work buffers are freed before the reply, so pass 2 imaging has the memory.  Any error goes back
        to the worker, which runs the CPU flagger instead."""
        from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
        self.drain()
        t0 = time.perf_counter()
        if self.b.name == "fake" and os.environ.get("GSI_V3_FAKE_AOFLAG"):
            # tests (camera two-stage plumbing): no GPU flagger; the buffer's input mask is the final mask
            return dict(status="ok", stats=dict(engine="fake", n_snap=int(q["buffer"]["n_time"]),
                                                engine_s=round(time.perf_counter() - t0, 2)))
        if q.get("mem_gb"):
            os.environ["AOFLAG_GPU_MEM_GB"] = str(q["mem_gb"])
        agp.use_kernel_cache()
        ag = None
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            ag = agp.load_flagger(q.get("module") or "", q.get("strategy"), q.get("pin") or "")
            stats = agp.flag_buffer(ag, q["buffer"], block=int(q.get("block", 2048)))
            stats["kernels"] = agp.kernel_provenance(ag)
            stats["compile"] = agp.compile_info(ag)
        finally:
            agp.free(ag)
        stats["engine_s"] = round(time.perf_counter() - t0, 2)
        return dict(status="ok", stats=stats)

    def op_aoflag_check(self, q):
        """v3.aoflag_engine gpu, before the worker allocates a band-hour's flag buffer: can this engine run the GPU
        flagger (q.module or the installed ttcalx_imager.aoflag_gpu, checked against q.strategy and q.pin)?  Loads
        the module only, no GPU work; FlaggerUnavailable goes back to the worker, which then runs the CPU flagger."""
        from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
        prov = agp.check_flagger(q.get("module") or "", q.get("strategy"), q.get("pin") or "")
        return dict(status="ok", kernels=prov)

    # -- camera mode (gsi v6) -------------------------------------------------------------------------
    def op_store_close(self, q):
        """Close a keyed store (camera mode: a band-hour whose snapshots are all recorded); its file stays."""
        self.drain()
        with self.store_lock:
            st = self.stores.pop(str(q["key"]), None)
            if st is not None:
                st.close()
            return dict(status="ok", closed=st is not None, n=len(st) if st is not None else 0)

    def op_camera_open(self, q):
        """The streaming flagger's settings and kernels; the flagger itself starts at the first push (it needs the
        rows and channels of a snapshot).  An engine restart loses its state (the worker stops the run)."""
        self.drain()
        if self.camera is not None:
            self.camera.close()
        self.camera = CameraState(q, fake=self.b.name == "fake", gpu_info=self.b.gpu_info, free=self.b.free)
        self._watch()
        return dict(status="ok", **self.camera.describe())

    def _camera(self):
        if self.camera is None:
            raise RuntimeError("camera op before camera_open")
        return self.camera

    def op_camera_push(self, q):
        """-> the decisions; an error reply says whether the flagger holds the snapshot (appended) and whether the
        stream can go on (recoverable: an input refused before the flagger, or a failure that left its state
        consistent)."""
        try:
            r = self._camera().push(q["slot"], str(q["stem"]), bool(q.get("new_hour")), bool(q.get("new_block")))
        except CameraInputError as e:
            print(f"camera_push {q.get('stem')}: input refused: {e}", file=sys.stderr, flush=True)
            return dict(status="error", error=repr(e), input_error=True, appended=False, recoverable=True)
        except CameraPushError as e:
            traceback.print_exception(type(e.err), e.err, e.err.__traceback__, file=sys.stderr)
            return dict(status="error", error=repr(e.err), appended=e.appended, recoverable=e.recoverable,
                        fatal=any(m in repr(e.err) for m in FATAL_MARKERS))
        r.update(self._camera_mem())
        return r

    def op_camera_flush(self, q):
        r = self._camera().flush()
        r.update(self._camera_mem())
        return r

    def op_camera_drop(self, q):
        """The final masks of snapshots that will not be imaged (the worker gave them up after a failed image)."""
        cam = self._camera()
        return dict(status="ok", dropped=sum(int(cam.done(str(st))) for st in q.get("stems") or []),
                    waiting=len(cam.masks))

    def op_camera_info(self, q):
        return dict(status="ok", flagger=self._camera().summary(), **self._camera_mem())

    def _mem_info(self):
        d = dict(self.b.gpu_info())
        if "gpu_total_GB" in d and "gpu_free_GB" in d:
            d["gpu_used_GB"] = d["gpu_total_GB"] - d["gpu_free_GB"]
        return d

    def _watch(self):
        """Camera mode: sample the GPU memory in the background (the products engine's pool is released before
        its reply, so a reading at the reply alone misses it)."""
        if self.memwatch is None:
            from gpu_subband_imaging.camera.metrics import MemWatch
            self.memwatch = MemWatch(self._mem_info).start()
        return self.memwatch

    def _camera_mem(self):
        return dict(mem=self._mem_info(), mem_peak=self._watch().take())

    def op_camera_products(self, q):
        """Products engine: the 10-min (single_interval) or 1-h images of `stems` from a camera band-hour store,
        the records derived with the camera's mask (mask "camera") or the whole-hour AOFlagger's (two-stage:
        mask {"whole_hour": {mask, n_alloc, n_rows, nchan, index {stem: t}, cross}})."""
        import dataclasses
        import ttcalx_imager
        from ttcalx_imager import cli, gsiv
        from ttcalx_imager.rotate import parse_phase_centre
        self.drain()
        t0 = time.perf_counter()
        stems = list(q["stems"])
        derived = _derived_records(q["store"], stems, q.get("mask") or "camera")
        t_load = time.perf_counter() - t0
        own = {"TTCALX_CACHE_RESERVE": os.environ.get("TTCALX_CACHE_RESERVE", "auto")}
        if not q.get("device_cache", False):
            own["TTCALX_CACHE_DEVICE"] = "0"
        old = {k: os.environ.get(k) for k in own}
        os.environ.update(own)
        watch = self._watch()
        self.b.before_hour()
        try:
            log = q.get("log")
            with (open(log, "a") if log else contextlib.nullcontext(sys.stderr)) as fh, \
                    contextlib.redirect_stdout(fh):
                a = cli.parse_hour(list(q["argv"]))
                prods, pc, kw = cli.hour_setup(a)
                if q.get("single_interval"):
                    kw["products"] = [dataclasses.replace(p, n_intervals=1) for p in prods]
                if hasattr(ttcalx_imager, "use_fast_settings"):
                    ttcalx_imager.use_fast_settings()
                ra, dec = parse_phase_centre(pc)
                from ttcalx_imager import hour
                want_v = any(getattr(p, "v_tag", None) for p in kw["products"])
                snaps = gsiv.lazy_snaps([(r.meta, r.arrays, q["store"]) for r in derived], ra, dec, want_v=want_v)
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                T = {"load + derive (CPU)": t_load}
                s = hour.image_hour_snaps(snaps, a.band, a.out, ra, dec, timing=T, t0=t0, **kw)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            watch.sample()                    # the pool still holds the products' blocks
            self.b.after_hour()
        r = dict(status="ok", n_loaded=s.get("n_loaded"), rejected=s.get("rejected"), timing=s.get("timing"),
                 wall=time.perf_counter() - t0, cache_fallback=s.get("cache_fallback"),
                 products={k: [dict(name=o["name"], n_snap=o["n_snap"], files=o.get("files", [])) for o in v]
                           for k, v in s.get("products", {}).items()})
        r.update(self._camera_mem())
        return r

    def op_camera_vqa(self, q):
        """Products engine, two-stage QA (camera.two_stage_qa exact): hour mode's pilot V statistics of each
        snapshot -- the std of the central box of its dirty Stokes V image with its own Briggs weights and the
        image's max |V|, TTCalX hour.snapshot_v_stats (snapshot.v_stats_from_samples; the rms is the hour
        imager's --qa compute) -- from its camera record with q.mask (the whole-hour AOFlagger's) -> {rms: {stem:
        value}, peak: {stem: value}} (peak NaN with a ttcalx_imager before 0.6.0).  Fake backend: the std and
        the max of |V| over the derived record's samples."""
        self.drain()
        t0 = time.perf_counter()
        stems = list(q["stems"])
        derived = _derived_records(q["store"], stems, q["mask"])
        if self.b.name == "fake":
            av = {st: np.abs(np.asarray(r.arrays["V"])) for st, r in zip(stems, derived)}
            rms = {st: float(np.std(a)) if a.size else float("nan") for st, a in av.items()}
            peak = {st: float(np.max(a)) if a.size else float("nan") for st, a in av.items()}
            return dict(status="ok", rms=rms, peak=peak, wall=time.perf_counter() - t0)
        from ttcalx_imager import bands, gsiv
        from ttcalx_imager.rotate import parse_phase_centre
        ra, dec = parse_phase_centre(q["phase_centre"])
        N, sdeg = bands.geometry(int(q["band"]))
        snaps = gsiv.lazy_snaps([(r.meta, r.arrays, q["store"]) for r in derived], ra, dec, want_v=True)
        self.b.before_hour()
        try:
            from ttcalx_imager import hour
            if hasattr(hour, "snapshot_v_stats"):        # ttcalx_imager >= 0.6.0: rms and peak from one image
                vs = hour.snapshot_v_stats(snaps, N, sdeg, bands.SNAPSHOT_CLEAN_I)
            else:
                vs = [dict(rms=v, peak=float("nan"))
                      for v in hour.snapshot_qa(snaps, N, sdeg, bands.SNAPSHOT_CLEAN_I, qa="compute")]
        finally:
            self.b.after_hour()
        rms = {str(s["stem"]): float(v["rms"]) for s, v in zip(snaps, vs)}
        peak = {str(s["stem"]): float(v["peak"]) for s, v in zip(snaps, vs)}
        return dict(status="ok", rms=rms, peak=peak, wall=time.perf_counter() - t0)

    def op_info(self, q):
        import resource
        with self.store_lock:
            st = self.store
            d = dict(status="ok", backend=self.b.name, n_images=self.n_images, n_records=self.n_records,
                     store=None if st is None else dict(path=str(st.path) if st.path else None,
                                                        backend=st.backend, n=len(st), nbytes=st.nbytes()),
                     maxrss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9)
        d.update({k: v for k, v in self.b.gpu_info().items() if k != "pool_used_GB"})   # as before camera mode
        return d

    def close(self):
        self.drain()
        if self.memwatch is not None:
            self.memwatch.stop()
        if self.camera is not None:
            self.camera.close()
        self.store_ex.shutdown(wait=True)
        with self.store_lock:
            for st in self.stores.values():
                st.close()
            self.stores.clear()
        self.write_ex.shutdown(wait=True)
        with self.store_lock:
            if self.store is not None:
                self.store.close()


def _derived_records(store, stems, mask):
    """The records of `stems` in a camera band-hour store with a mask: "camera" (their camera bit planes) or
    {"whole_hour": {mask, n_alloc, n_rows, nchan, index {stem: t}, cross}} (the two-stage flag buffer's)."""
    from gpu_subband_imaging.v3 import hourstore
    recs = hourstore.read_for_products(store, stems)
    whole = None
    if mask != "camera":
        m = mask["whole_hour"]
        whole = (np.memmap(m["mask"], np.uint8, "r", shape=(int(m["n_alloc"]), int(m["n_rows"]), int(m["nchan"]))),
                 {str(k): int(v) for k, v in m["index"].items()}, np.asarray(m["cross"], np.int64))
    out = []
    for st in stems:
        r = recs[st]
        extra = hourstore.camera_mask(r) if whole is None else np.asarray(whole[0][whole[1][st]])[whole[2]] != 0
        out.append(hourstore.derive_record(r, extra))
    return out


def _break_abandoned_lock(path, pids):
    """The writer lock of an earlier engine of this worker that did not exit after SIGKILL (D state,
    'abandoned' by the client): it can never append again, so its lock must not block this one for
    the 30 min stale time.  Only locks of this host whose pid the client abandoned."""
    lk = Path(f"{path}.lock")
    try:
        other = json.loads(lk.read_text() or "{}")
    except (OSError, ValueError):
        return
    if other.get("host") == os.uname().nodename and int(other.get("pid", -1)) in {int(p) for p in pids}:
        print(f"V3_STORE {path}: removing the lock of abandoned engine pid {other.get('pid')}", file=sys.stderr,
              flush=True)
        try:
            lk.unlink()
        except OSError:
            pass


def zen_summary(info):
    """The zenith-frame router's decision of one snapshot (ttcalx_imager >= 0.5.0 with TTCALX_SNAP_ZEN on, i.e.
    imaging.gpu_env TTCALX_V5=1): dict(K_h, K_z, routed (the router chose the zenith path), used (it ran),
    zen_far (n_min of a ZenFar fallback), zen_bad_R (relative R-fit residual of a ZenBadR fallback), zen_oom
    (the out-of-memory message of an OOM fallback)); None when the router did not run (v5 switches off, an
    older imager, an empty snapshot), so replies and QA rows of such snapshots are unchanged."""
    r = info.get("zen_router")
    fallback = {k: info.get(src) for k, src in (("zen_far", "zen_far_n_min"), ("zen_bad_R", "zen_bad_R_rel"),
                                                ("zen_oom", "zen_oom"))}
    if not isinstance(r, dict):
        if not info.get("zen") and all(v is None for v in fallback.values()):
            return None
        # an imager that reports the path but not the router's K (zenith info / fallback keys only)
        z = info.get("zen") if isinstance(info.get("zen"), dict) else {}
        r = dict(K_h=None, K_z=z.get("K"), routed=True, used=bool(z))
    out = dict(K_h=r.get("K_h"), K_z=r.get("K_z"), routed=bool(r.get("routed")), used=bool(r.get("used")))
    out.update(fallback)
    return out


def _image_summary(info):
    s = dict(status=info.get("status"), files=info.get("files", []), timing=info.get("timing"),
             niter=info.get("niter"), beam=info.get("beam"), gpu_pool_GB=info.get("gpu_pool_GB"),
             V_rms_box=info.get("V_rms_box"))
    z = zen_summary(info)
    if z is not None:                         # key added only when the zenith router ran
        s["zen"] = z
    return s


def main() -> int:
    out = Out()
    try:
        backend = FakeBackend() if os.environ.get("GSI_V3_ENGINE_BACKEND") == "fake" else GpuBackend()
        import ttcalx_imager
        from ttcalx_imager import cli, gsiv, rotate  # noqa: F401  (fail at start, not at the hour)
        assert hasattr(cli, "run_hour_snaps") and hasattr(gsiv, "lazy_snaps") and \
            hasattr(rotate, "chgcentre_uvw"), "ttcalx_imager without the gsi v3 engine support"
        from gpu_subband_imaging.v3 import hourstore, slots  # noqa: F401
    except Exception as e:
        traceback.print_exc(file=sys.stderr)
        out.reply(dict(id=0, status="error", error=f"engine start: {e!r}"))
        return 1
    eng = Engine(backend, out)
    out.reply(dict(id=0, status="ready", pid=os.getpid(), backend=backend.name,
                   imager=getattr(ttcalx_imager, "__file__", "?"), host=os.uname().nodename))
    ops = dict(store_open=eng.op_store_open, image_slot=eng.op_image_slot, spill=eng.op_spill,
               hour=eng.op_hour, info=eng.op_info, aoflag=eng.op_aoflag,
               aoflag_check=eng.op_aoflag_check, camera_open=eng.op_camera_open, camera_push=eng.op_camera_push,
               camera_flush=eng.op_camera_flush, camera_info=eng.op_camera_info, camera_drop=eng.op_camera_drop,
               camera_vqa=eng.op_camera_vqa,
               camera_products=eng.op_camera_products, store_close=eng.op_store_close)
    for line in sys.stdin:
        if not line.strip():
            continue
        rid = None
        try:
            q = json.loads(line)
            rid = q.get("id")
            op = q.get("op")
            if op == "close":
                eng.close()
                out.reply(dict(id=rid, status="ok", op="close"))
                return 0
            if op not in ops:
                raise ValueError(f"unknown op {op!r}")
            r = ops[op](q)
            if r is not None:
                r.setdefault("id", rid)
                r.setdefault("op", op)
                out.reply(r)
        except Exception as e:
            traceback.print_exc(file=sys.stderr)
            out.reply(dict(id=rid, status="error", error=repr(e),
                           fatal=any(m in repr(e) for m in FATAL_MARKERS)))
    eng.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
