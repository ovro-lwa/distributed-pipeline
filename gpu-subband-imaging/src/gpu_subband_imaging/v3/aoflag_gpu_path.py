"""GPU AOFlagger for ``v3.aoflag: hour`` without the disk round trip (``v3.aoflag_engine: gpu``).

The CPU path copies every peeled slot to disk (pass 1), runs AOFlagger's Python bindings on the copies in a
new process (v3/aoflag_hour.py, which reads all copies back and writes the flags into them) and loads the
copies back for imaging (pass 2).  The flagger itself needs much less than a slot: per sample the amplitude
of each correlation and whether any correlation is flagged (the strategy runs on |V| of XX, XY, YX, YY and
ORs its result into all four).  So:

* pass 1 (worker, ``HourFlagBuffer.add``): for each peeled slot, |V| (float32, computed exactly as the GPU
  kernels compute it from complex data: sqrtf(re*re + im*im), no fused multiply-add) and the OR of the 4
  flags (one byte) of every row go into two time-major files in /dev/shm: amp (n_time, n_rows, n_chan, 4)
  float32 and mask (n_time, n_rows, n_chan) uint8 -- 17 bytes per sample instead of the slot's 33.  All rows
  are kept so that each snapshot is a few contiguous block operations (no row gather); the 0.6 %
  autocorrelation rows are never flagged.  With the slots kept in /dev/shm the fill runs in background
  threads from the kept slot file, off the peel loop;
* flagging (the band's imaging engine process, already running with CUDA and CuPy: ``flag_buffer``): blocks of
  baselines are gathered into pinned memory (several threads) and copied to the GPU on a side stream while
  the strategy runs on the previous block (TTCalX ``ttcalx_imager.aoflag_gpu.flag_hour_amp``, bit-exact
  AOFlagger 3.2.1); cross-correlation baselines whose image is fully flagged are not run (AOFlagger only adds
  flags); the result overwrites the mask file in place;
* pass 2 (worker, ``apply_mask``): when a slot is loaded for imaging, mask[t] is OR-ed into all 4
  correlations of its cross rows -- what aoflag_hour writes into the copies.

The kernels are TTCalX's (``load_flagger``): by default ``ttcalx_imager.aoflag_gpu`` of the engine's imager
environment, or a module file (``v3.aoflag_gpu_module``, e.g. an unreleased checkout); ``v3.aoflag_gpu_pin``
refuses other kernels.  Any failure here makes the worker fall back to the CPU flagger (same flags).
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

ROW_BLOCK = 4096          # rows per step of the amplitude computation (float32 temporaries ~3 MB at 48 channels)
GATHER_THREADS = 4        # engine: threads gathering a baseline block of the buffer into pinned memory
BYTES_PER_SAMPLE = 17     # 4 x float32 |V| + one flag byte


class FlaggerUnavailable(RuntimeError):
    """The GPU flagger cannot be used (missing entry point, other strategy, kernels not the pinned ones)."""


def amplitude_into(data: np.ndarray, out: np.ndarray, tmp: np.ndarray) -> None:
    """out = sqrtf(re*re + im*im) of complex64 `data`, float32, each operation rounded (the GPU's k_prep)."""
    re, im = data.real, data.imag
    np.multiply(re, re, out=out)
    np.multiply(im, im, out=tmp)
    np.add(out, tmp, out=out)
    np.sqrt(out, out=out)


def _allocate(path: Path, size: int) -> None:
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.posix_fallocate(fd, 0, size)     # ENOSPC now, not SIGBUS on a later write to a sparse tmpfs page
    finally:
        os.close(fd)


def buffer_bytes(n_time: int, n_rows: int, nchan: int) -> int:
    """Bytes of a band-hour flag buffer (amplitudes + mask)."""
    return int(n_time) * int(n_rows) * int(nchan) * BYTES_PER_SAMPLE


class HourFlagBuffer:
    """The flagger's input for one band-hour, filled snapshot by snapshot (worker side, numpy only).

    ``add`` may run in several threads at once (each snapshot writes its own time index)."""

    def __init__(self, root: Path, n_time: int, antenna1: np.ndarray, antenna2: np.ndarray, nchan: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.a1, self.a2 = np.asarray(antenna1).copy(), np.asarray(antenna2).copy()
        self.cross = np.flatnonzero(self.a1 != self.a2)
        self.auto = np.flatnonzero(self.a1 == self.a2)
        self.n_time, self.n_rows, self.nchan = int(n_time), int(self.a1.size), int(nchan)
        self.amp_path, self.mask_path = self.root / "amp.f32", self.root / "mask.u8"
        n = self.n_time * self.n_rows * self.nchan
        _allocate(self.amp_path, n * 16)
        _allocate(self.mask_path, n)
        self.amp: Optional[np.memmap] = np.memmap(self.amp_path, np.float32, "r+",
                                                  shape=(self.n_time, self.n_rows, self.nchan, 4))
        self.mask: Optional[np.memmap] = np.memmap(self.mask_path, np.uint8, "r+",
                                                   shape=(self.n_time, self.n_rows, self.nchan))
        self.n_added = 0

    @classmethod
    def for_slot(cls, root: Path, n_time: int, slot_path) -> "HourFlagBuffer":
        from . import slots
        s = slots.view_slot(slot_path, writable=False)
        return cls(root, n_time, s.antenna1, s.antenna2, s.data.shape[1])

    def nbytes(self) -> int:
        return buffer_bytes(self.n_time, self.n_rows, self.nchan)

    def add(self, t: int, slot_path) -> float:
        """Snapshot t (its time index in the band-hour) from a peeled slot; returns seconds spent."""
        from . import slots
        t0 = time.perf_counter()
        s = slots.view_slot(slot_path, writable=False)
        if not (np.array_equal(s.antenna1, self.a1) and np.array_equal(s.antenna2, self.a2)):
            raise ValueError(f"{slot_path}: rows differ from the band-hour's first snapshot")
        tmp = np.empty((min(ROW_BLOCK, self.n_rows), self.nchan, 4), np.float32)
        amp_t, mask_t = self.amp[t], self.mask[t].view(np.bool_)
        for r0 in range(0, self.n_rows, ROW_BLOCK):
            r1 = min(r0 + ROW_BLOCK, self.n_rows)
            amplitude_into(s.data[r0:r1], amp_t[r0:r1], tmp[:r1 - r0])
            np.any(s.flag[r0:r1], axis=2, out=mask_t[r0:r1])
        self.n_added = max(self.n_added, t + 1)
        return time.perf_counter() - t0

    def request(self, n_time: Optional[int] = None) -> Dict:
        """The engine request (op aoflag) for the first n_time snapshots (default: those added)."""
        return dict(amp=str(self.amp_path), mask=str(self.mask_path), n_alloc=self.n_time,
                    n_time=int(n_time or self.n_added), n_rows=self.n_rows, nchan=self.nchan,
                    auto_rows=[int(r) for r in self.auto])

    def apply(self, t: int, slot_path) -> float:
        """Pass 2: OR mask[t] into all 4 correlations of the slot's cross rows (as aoflag_hour does)."""
        return apply_mask(slot_path, self.mask[t], self.cross)

    def close(self) -> None:
        """Drop this object's maps (they unmap once no view of them is left) and remove the files."""
        self.amp = self.mask = None
        for p in (self.amp_path, self.mask_path):
            try:
                p.unlink()
            except OSError:
                pass


def apply_mask(slot_path, mask_t: np.ndarray, cross: np.ndarray) -> float:
    """OR mask_t (n_rows, n_chan) into all 4 correlations of the slot's rows `cross`; returns seconds spent."""
    from . import slots
    t0 = time.perf_counter()
    s = slots.view_slot(slot_path, writable=True)
    m = mask_t.view(np.bool_)
    for c0 in range(0, cross.size, ROW_BLOCK):
        r = cross[c0:c0 + ROW_BLOCK]
        s.flag[r] |= m[r][:, :, None]
    return time.perf_counter() - t0


# ---------------------------------------------------------------- engine side (CuPy)

class _Pipe:
    """Pinned host and device double buffers for blocks of `cb` baselines of an (nt, nf) band-hour."""

    def __init__(self, nt: int, cb: int, nf: int):
        import cupy as cp
        self.key = (nt, cb, nf)
        n = nt * cb * nf

        def pinned(count: int, dtype) -> np.ndarray:
            return np.frombuffer(cp.cuda.alloc_pinned_memory(count * np.dtype(dtype).itemsize), dtype, count)

        self.ha = [pinned(4 * n, np.float32) for _ in range(2)]
        self.hm = [pinned(n, np.uint8) for _ in range(2)]
        self.ho = pinned(n, np.uint8)
        self.da = [cp.empty(4 * n, cp.float32) for _ in range(2)]
        self.dm = [cp.empty(n, cp.uint8) for _ in range(2)]
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.ev = [cp.cuda.Event() for _ in range(2)]
        self.gatherers = ThreadPoolExecutor(max_workers=GATHER_THREADS, thread_name_prefix="aoflag-gather")

    def stage(self, s: int, amp: np.ndarray, mask: np.ndarray, b0: int, b1: int) -> None:
        """Baselines b0:b1 of the buffer into set s: host gather (GATHER_THREADS over time), async H2D."""
        nt, _, nf, _ = amp.shape
        n = nt * (b1 - b0) * nf
        ha = self.ha[s][:4 * n].reshape(nt, b1 - b0, nf, 4)
        hm = self.hm[s][:n].reshape(nt, b1 - b0, nf)
        parts = np.linspace(0, nt, GATHER_THREADS + 1).astype(int)

        def gather(k: int) -> None:
            t0, t1 = parts[k], parts[k + 1]
            np.copyto(ha[t0:t1], amp[t0:t1, b0:b1])
            np.copyto(hm[t0:t1], mask[t0:t1, b0:b1])

        list(self.gatherers.map(gather, range(GATHER_THREADS)))
        self.da[s][:4 * n].set(ha.reshape(-1), stream=self.stream)
        self.dm[s][:n].set(hm.reshape(-1), stream=self.stream)
        self.ev[s].record(self.stream)

    def close(self) -> None:
        self.gatherers.shutdown(wait=True)


_PIPE: Dict[str, _Pipe] = {}


def free(ag=None) -> None:
    """Release the block buffers (and the flagger's work buffers) before imaging needs the memory."""
    p = _PIPE.pop("p", None)
    if p is not None:
        p.close()
    if ag is not None and hasattr(ag, "free_buffers"):
        ag.free_buffers()
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except ImportError:
        pass


def flag_buffer(ag, req: Dict, block: int = 2048, cancelled: Callable[[], bool] = lambda: False) -> Dict:
    """Run the strategy on the band-hour buffer described by `req` (HourFlagBuffer.request) on the current GPU;
    the mask file becomes the final per-sample mask.  `ag` is the GPU flagger module (flag_hour_amp)."""
    import cupy as cp
    t0 = time.perf_counter()
    na, nt, nr, nf = req["n_alloc"], req["n_time"], req["n_rows"], req["nchan"]
    amp = np.memmap(req["amp"], np.float32, "r", shape=(na, nr, nf, 4))[:nt]
    mask = np.memmap(req["mask"], np.uint8, "r+", shape=(na, nr, nf))[:nt]
    is_cross = np.ones(nr, bool)
    is_cross[np.asarray(req.get("auto_rows", []), dtype=np.int64)] = False
    bounds = list(range(0, nr, block)) + [nr]
    p = _PIPE.get("p")
    if p is None or p.key != (nt, block, nf):
        free()
        p = _PIPE["p"] = _Pipe(nt, block, nf)
    t1 = time.perf_counter()
    n_run = before = after = 0
    t_wait = t_flag = t_back = 0.0
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="aoflag-stage") as stager:
        fut = stager.submit(p.stage, 0, amp, mask, bounds[0], bounds[1])
        for k in range(len(bounds) - 1):
            b0, b1 = bounds[k], bounds[k + 1]
            s = k % 2
            ta = time.perf_counter()
            fut.result()
            if k + 2 < len(bounds):
                fut = stager.submit(p.stage, 1 - s, amp, mask, bounds[k + 1], bounds[k + 2])
            cp.cuda.get_current_stream().wait_event(p.ev[s])
            tb = time.perf_counter()
            n = nt * (b1 - b0) * nf
            a = p.da[s][:4 * n].reshape(nt, b1 - b0, nf, 4)
            m = p.dm[s][:n].reshape(nt, b1 - b0, nf)
            cross = np.flatnonzero(is_cross[b0:b1])
            full = (m != 0).all(axis=(0, 2)).get()
            rows = cross[~full[cross]]
            before += int(cp.count_nonzero(m[:, cross]))
            out = ag.flag_hour_amp(a, m, rows=rows, mask=m)          # in place, synchronised
            after += int(cp.count_nonzero(out[:, cross]))
            tc = time.perf_counter()
            ho = p.ho[:n].reshape(nt, b1 - b0, nf)
            out.get(out=ho)
            if cancelled():
                raise RuntimeError("aoflag request cancelled")
            mask[:, b0:b1] = ho
            n_run += rows.size
            t_wait += tb - ta
            t_flag += tc - tb
            t_back += time.perf_counter() - tc
    mask.flush()
    t2 = time.perf_counter()
    nc = int(is_cross.sum())
    n = nt * nc * nf
    return dict(n_snap=int(nt), n_cross=nc, nchan=int(nf), engine="gpu", samples=int(n), run=int(n_run),
                skipped_fully_flagged=int(nc - n_run), flag_frac_before=before / max(1, n),
                flag_frac_after=after / max(1, n), setup_s=round(t1 - t0, 3), stage_wait_s=round(t_wait, 3),
                flag_s=round(t_flag, 3), back_s=round(t_back, 3), elapsed_s=round(t2 - t0, 2))


_FLAGGERS: Dict[str, object] = {}
TTCALX_MODULE = "ttcalx_imager.aoflag_gpu"


def load_flagger(module_file: str = "", strategy: Optional[str] = None, pin: str = ""):
    """TTCalX's GPU flagger: ``ttcalx_imager.aoflag_gpu`` of this (the engine's) environment, or the module file
    `module_file` (loaded under its own name, so it does not clash with the installed package).

    Raises FlaggerUnavailable when it has no ``flag_hour_amp``, implements another strategy than `strategy`, or
    does not match `pin` (a prefix of its source hash or clean git commit, see kernel_provenance)."""
    key = os.path.abspath(module_file) if module_file else TTCALX_MODULE
    ag = _FLAGGERS.get(key)
    if ag is None:
        try:
            if module_file:
                spec = importlib.util.spec_from_file_location(f"gsi_aoflag_gpu_{len(_FLAGGERS)}", key)
                if spec is None or spec.loader is None:
                    raise ImportError(f"cannot load {key}")
                ag = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(ag)
            else:
                ag = importlib.import_module(TTCALX_MODULE)
        except Exception as e:
            raise FlaggerUnavailable(f"{key}: {type(e).__name__}: {e}") from e
        _FLAGGERS[key] = ag
    if not hasattr(ag, "flag_hour_amp"):
        raise FlaggerUnavailable(f"{key} has no flag_hour_amp (TTCalX without the GPU AOFlagger amplitude entry)")
    if hasattr(ag, "source_sha256"):
        try:
            ag.source_sha256()                   # reads aoflag_gpu.py and the CUDA source aoflag_gpu.cu
        except OSError as e:
            raise FlaggerUnavailable(f"{key}: kernel source not readable ({e}); an install without aoflag_gpu.cu "
                                     f"(a TTCalX < 0.5.1 wheel or non-editable install)?") from e
    if strategy and hasattr(ag, "check_strategy"):
        try:
            ag.check_strategy(strategy)
        except Exception as e:
            raise FlaggerUnavailable(f"{key}: {e}") from e
    if pin:
        if not hasattr(ag, "matches_pin"):
            raise FlaggerUnavailable(f"{key} has no provenance: cannot check v3.aoflag_gpu_pin {pin!r}")
        if not ag.matches_pin(pin):
            prov = kernel_provenance(ag)
            raise FlaggerUnavailable(f"{key}: kernels (source {str(prov.get('source_sha256'))[:12]}, commit "
                                     f"{prov.get('git_commit')}) do not match v3.aoflag_gpu_pin {pin!r}")
    return ag


def check_flagger(module_file: str = "", strategy: Optional[str] = None, pin: str = "") -> Dict:
    """Whether this (the engine's) environment can run the GPU flagger, without any GPU work: CuPy imports and
    sees a device, and load_flagger accepts the module (entry point, kernel source, strategy, pin).  Returns the
    kernels' provenance; raises FlaggerUnavailable.  The worker asks this before it allocates the band-hour's flag
    buffer, so a missing or unpinned flagger falls back to the CPU flagger before /dev/shm is filled."""
    try:
        import cupy as cp
        n_dev = cp.cuda.runtime.getDeviceCount()
    except Exception as e:
        raise FlaggerUnavailable(f"CuPy / CUDA: {type(e).__name__}: {e}") from e
    if n_dev < 1:
        raise FlaggerUnavailable("no CUDA device")
    return kernel_provenance(load_flagger(module_file, strategy, pin))


def use_kernel_cache() -> str:
    """Where the GPU flagger keeps its compiled kernels: AOFLAG_GPU_CACHE_DIR when set, else <CUPY_CACHE_DIR>/aoflag_gpu
    (the deploy's persistent CuPy cache, e.g. on /fast, warmed by deploy/warm_cupy_cache.py) -- not TTCalX's default in
    /dev/shm, which a reboot empties (a cold cache costs one ~30 s compile in the first band-hour).  Sets the variable
    for this process and returns it ("" = TTCalX's default)."""
    d = os.environ.get("AOFLAG_GPU_CACHE_DIR") or (
        os.path.join(os.environ["CUPY_CACHE_DIR"], "aoflag_gpu") if os.environ.get("CUPY_CACHE_DIR") else "")
    if d:
        os.environ["AOFLAG_GPU_CACHE_DIR"] = d
    return d


def warm_kernels(ag) -> Dict:
    """Compile (or load from the cache) the flagger's kernels with a tiny call; returns its COMPILE_INFO."""
    import cupy as cp
    amp = cp.zeros((2, 1, 8, 4), cp.float32)
    ag.flag_hour_amp(amp, cp.zeros((2, 1, 8), cp.uint8))
    return compile_info(ag)


def compile_info(ag) -> Dict:
    """The flagger's COMPILE_INFO (seconds, cache hit, key per device and defines) with JSON-safe keys."""
    return {str(k): v for k, v in dict(getattr(ag, "COMPILE_INFO", {}) or {}).items()}


def kernel_provenance(ag) -> Dict:
    """The flagger's own provenance (TTCalX aoflag_gpu.provenance()), or at least its file."""
    if hasattr(ag, "provenance"):
        try:
            return dict(ag.provenance())
        except Exception as e:                   # provenance must never fail a band-hour
            return dict(module=getattr(ag, "__file__", "?"), error=f"{type(e).__name__}: {e}")
    return dict(module=getattr(ag, "__file__", "?"))


def wait_fills(futures: List) -> Optional[str]:
    """Wait for the background buffer fills; the first error as text (None when all succeeded)."""
    err = None
    for f in futures:
        try:
            f.result()
        except Exception as e:
            err = err or f"flag buffer fill: {type(e).__name__}: {e}"
    return err
