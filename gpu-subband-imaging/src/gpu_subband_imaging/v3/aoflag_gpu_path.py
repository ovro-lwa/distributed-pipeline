"""GPU AOFlagger for ``v3.aoflag: hour`` without the disk round trip (``v3.aoflag_engine: gpu``).

The CPU path copies every peeled slot to disk (pass 1), runs AOFlagger's Python bindings on the copies in a
new process (v3/aoflag_hour.py, which reads all copies back and writes the flags into them) and loads the
copies back for imaging (pass 2).  The flagger itself needs much less than a slot: per sample of a
cross-correlation row the amplitude of each correlation and whether any correlation is flagged (the strategy
runs on |V| of XX, XY, YX, YY and ORs its result into all four).  So:

* pass 1 (worker, ``HourFlagBuffer.add``): as each peeled slot is saved, |V| (float32, computed exactly as the
  GPU kernels compute it from complex data: sqrtf(re*re + im*im), no fused multiply-add) and the OR of the
  4 flags (one byte) of its cross rows go into two time-major files in /dev/shm:
  amp (n_time, n_cross, n_chan, 4) float32 and mask (n_time, n_cross, n_chan) uint8 -- 17 bytes per sample
  instead of the slot's 33, written once, never read back from disk;
* flagging (the band's imaging engine process, already running with CUDA and CuPy: ``flag_buffer``): blocks of
  baselines are gathered into pinned memory and copied to the GPU on a side stream while the strategy runs on
  the previous block (``ttcalx_imager.aoflag_gpu.flag_hour_amp``, bit-exact AOFlagger 3.2.1); baselines whose
  image is fully flagged are not run (AOFlagger only adds flags); the result overwrites the mask file in place;
* pass 2 (worker, ``apply_mask``): when a slot copy is loaded back for imaging, mask[t] is OR-ed into all 4
  correlations of its cross rows -- what aoflag_hour writes into the copies.

The slot copies stay (pass 2 images them) but are written once and read once; the flagger's 34 GB re-read,
its flag write-back and its process start are gone.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np

ROW_CHUNK = 4096          # rows per step of the amplitude computation (temporaries stay ~3 MB)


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


class HourFlagBuffer:
    """The flagger's input for one band-hour, filled snapshot by snapshot (worker side, numpy only)."""

    def __init__(self, root: Path, n_time: int, antenna1: np.ndarray, antenna2: np.ndarray, nchan: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.a1, self.a2 = np.asarray(antenna1).copy(), np.asarray(antenna2).copy()
        self.cross = np.flatnonzero(self.a1 != self.a2)
        self.n_time, self.n_cross, self.nchan = int(n_time), int(self.cross.size), int(nchan)
        self.amp_path, self.mask_path = self.root / "amp.f32", self.root / "mask.u8"
        n = self.n_time * self.n_cross * self.nchan
        _allocate(self.amp_path, n * 16)
        _allocate(self.mask_path, n)
        self.amp = np.memmap(self.amp_path, np.float32, "r+", shape=(self.n_time, self.n_cross, self.nchan, 4))
        self.mask = np.memmap(self.mask_path, np.uint8, "r+", shape=(self.n_time, self.n_cross, self.nchan))
        self.n_added = 0
        self.flagged = False

    @classmethod
    def for_slot(cls, root: Path, n_time: int, slot_path) -> "HourFlagBuffer":
        from . import slots
        s = slots.view_slot(slot_path, writable=False)
        return cls(root, n_time, s.antenna1, s.antenna2, s.data.shape[1])

    def nbytes(self) -> int:
        return self.n_time * self.n_cross * self.nchan * 17

    def add(self, t: int, slot_path) -> float:
        """Snapshot t (its time index in the band-hour) from a peeled slot; returns seconds spent."""
        from . import slots
        t0 = time.perf_counter()
        s = slots.view_slot(slot_path, writable=False)
        if not (np.array_equal(s.antenna1, self.a1) and np.array_equal(s.antenna2, self.a2)):
            raise ValueError(f"{slot_path}: rows differ from the band-hour's first snapshot")
        tmp = np.empty((ROW_CHUNK, self.nchan, 4), np.float32)
        amp_t, mask_t = self.amp[t], self.mask[t]
        for c0 in range(0, self.n_cross, ROW_CHUNK):
            r = self.cross[c0:c0 + ROW_CHUNK]
            n = r.size
            amplitude_into(s.data[r], amp_t[c0:c0 + n], tmp[:n])
            np.any(s.flag[r], axis=2, out=mask_t[c0:c0 + n].view(np.bool_))
        self.n_added = max(self.n_added, t + 1)
        return time.perf_counter() - t0

    def request(self, n_time: Optional[int] = None) -> Dict:
        """The engine request (op aoflag) for the first n_time snapshots (default: those added)."""
        return dict(amp=str(self.amp_path), mask=str(self.mask_path), n_alloc=self.n_time,
                    n_time=int(n_time or self.n_added), n_cross=self.n_cross, nchan=self.nchan)

    def apply(self, t: int, slot_path) -> float:
        """Pass 2: OR mask[t] into all 4 correlations of the slot's cross rows (as aoflag_hour does)."""
        return apply_mask(slot_path, self.mask[t], self.cross)

    def close(self) -> None:
        for a in ("amp", "mask"):
            m = getattr(self, a, None)
            if m is not None:
                m._mmap.close()
                setattr(self, a, None)
        for p in (self.amp_path, self.mask_path):
            try:
                p.unlink()
            except OSError:
                pass


def apply_mask(slot_path, mask_t: np.ndarray, cross: np.ndarray) -> float:
    from . import slots
    t0 = time.perf_counter()
    s = slots.view_slot(slot_path, writable=True)
    m = mask_t.view(np.bool_)
    for c0 in range(0, cross.size, ROW_CHUNK):
        r = cross[c0:c0 + ROW_CHUNK]
        s.flag[r] |= m[c0:c0 + r.size, :, None]
    return time.perf_counter() - t0


# ---------------------------------------------------------------- engine side (CuPy)

class _Pipe:
    """Pinned host and device double buffers for blocks of `cb` baselines of an (nt, nf) band-hour."""

    def __init__(self, nt: int, cb: int, nf: int):
        import cupy as cp
        self.key = (nt, cb, nf)
        n = nt * cb * nf

        def pinned(count, dtype):
            return np.frombuffer(cp.cuda.alloc_pinned_memory(count * np.dtype(dtype).itemsize), dtype, count)

        self.ha = [pinned(4 * n, np.float32) for _ in range(2)]
        self.hm = [pinned(n, np.uint8) for _ in range(2)]
        self.ho = pinned(n, np.uint8)
        self.da = [cp.empty(4 * n, cp.float32) for _ in range(2)]
        self.dm = [cp.empty(n, cp.uint8) for _ in range(2)]
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.ev = [cp.cuda.Event() for _ in range(2)]

    def stage(self, s: int, amp, mask, b0: int, b1: int) -> None:
        nt, _, nf, _ = amp.shape
        n = nt * (b1 - b0) * nf
        ha = self.ha[s][:4 * n].reshape(nt, b1 - b0, nf, 4)
        hm = self.hm[s][:n].reshape(nt, b1 - b0, nf)
        np.copyto(ha, amp[:, b0:b1])
        np.copyto(hm, mask[:, b0:b1])
        self.da[s][:4 * n].set(ha.reshape(-1), stream=self.stream)
        self.dm[s][:n].set(hm.reshape(-1), stream=self.stream)
        self.ev[s].record(self.stream)


_PIPE: Dict = {}


def free(ag=None) -> None:
    """Release the block buffers (and the flagger's work buffers) before imaging needs the memory."""
    _PIPE.clear()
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
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    na, nt, nc, nf = req["n_alloc"], req["n_time"], req["n_cross"], req["nchan"]
    amp = np.memmap(req["amp"], np.float32, "r", shape=(na, nc, nf, 4))[:nt]
    mask = np.memmap(req["mask"], np.uint8, "r+", shape=(na, nc, nf))[:nt]
    bounds = list(range(0, nc, block)) + [nc]
    p = _PIPE.get("p")
    if p is None or p.key != (nt, block, nf):
        _PIPE.clear()
        p = _PIPE["p"] = _Pipe(nt, block, nf)
    t1 = time.perf_counter()
    n_run = before = after = 0
    t_wait = t_flag = t_back = 0.0
    with ThreadPoolExecutor(max_workers=1) as stager:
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
            full = (m != 0).all(axis=(0, 2)).get()
            rows = np.flatnonzero(~full)
            before += int(cp.count_nonzero(m))
            out = ag.flag_hour_amp(a, m, rows=rows, mask=m)          # in place, synchronised
            after += int(cp.count_nonzero(out))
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
    n = nt * nc * nf
    return dict(n_snap=int(nt), n_cross=int(nc), nchan=int(nf), engine="gpu", samples=int(n), run=int(n_run),
                skipped_fully_flagged=int(nc - n_run), flag_frac_before=before / max(1, n),
                flag_frac_after=after / max(1, n), setup_s=round(t1 - t0, 3), stage_wait_s=round(t_wait, 3),
                flag_s=round(t_flag, 3), back_s=round(t_back, 3), elapsed_s=round(t2 - t0, 2))


_FLAGGERS: Dict[str, object] = {}


def load_flagger(module_file: str, strategy: Optional[str] = None):
    """The GPU flagger module loaded from its file (any kernel set with this interface drops in):
    ``flag_hour_amp(amp, orig, rows=, mask=)`` on CuPy arrays (see flag_buffer), optionally ``check_strategy(path)``
    (raises unless the strategy is the one it implements) and ``free_buffers()``.  Loaded by file under its own
    name, so it does not clash with the engine's installed ttcalx_imager package."""
    import importlib.util
    module_file = os.path.abspath(module_file)
    ag = _FLAGGERS.get(module_file)
    if ag is None:
        spec = importlib.util.spec_from_file_location(f"gsi_aoflag_gpu_{len(_FLAGGERS)}", module_file)
        ag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ag)
        _FLAGGERS[module_file] = ag
    if not hasattr(ag, "flag_hour_amp"):
        raise ImportError(f"{module_file} has no flag_hour_amp")
    if strategy and hasattr(ag, "check_strategy"):
        ag.check_strategy(strategy)
    return ag
