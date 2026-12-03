"""AOFlagger on the GPU for the preparation step (``--aoflagger-engine gpu``).

The preparation workers leave each subband's uncalibrated data directory (data.SubbandData layout) on the
RAM disk and hand it to a GPU flagging server instead of running AOFlagger's Python bindings on the CPU.
One server per GPU runs for the duration of the preparation, in the Python of the GPU environment (CuPy),
with a bit-exact GPU port of AOFlagger 3.2.1 running production's strategy (``ttcalx_imager.aoflag_gpu``,
found on ``--aoflag-gpu-path``).  The servers start with the pipeline, so CUDA initialisation, the kernel
module and the work buffers are ready before the first subband is: a request costs the copy to the GPU,
the kernels and the copy back of the flags.

Hand-off: a file queue in the run's scratch directory.  A worker writes ``<name>.req`` (JSON, written
atomically) and waits for ``<name>.done``; a free server claims a request by renaming it to
``<name>.run.<device>`` (atomic: a request is claimed once) and writes ``<name>.done`` with its statistics
or the error.  Each server touches ``server_<device>.alive`` every second; a worker whose servers are all
gone, or that waits longer than its timeout, raises GpuFlagUnavailable and the caller runs the CPU worker
(same flags), so a GPU problem costs time, never the run.  Requests made while the servers are still starting
(``server_<device>.starting``, written by the pipeline with the server's pid and removed once it beats) wait for
them instead of falling back, unless the server died during its warm-up (the pipeline reaps it and removes the
marker; a zombie does not count) or is still starting after the start timeout.

What a request does (``flag_data_dir``), equal to aoflag_worker.flag_subband:
  * every integration holds the same baselines in the same row order (correlator output; checked), so
    vis (nrow, nchan, 4) is the (n_time, n_baseline, nchan, 4) array flag_hour takes, rows in time order;
  * cross-correlation baselines whose time x frequency image is fully flagged are not run (AOFlagger only
    adds flags; aoflag_worker skips them too), autocorrelations are never flagged;
  * the strategy's result is OR-ed into all 4 correlations of flag.npy, in place, block by block
    (``flag_hour(..., full_mask="keep")``: a baseline the strategy does not run keeps its flags, as in
    aoflag_worker).

Kernels: TTCalX ``ttcalx_imager.aoflag_gpu`` (``--aoflag-gpu-path``) with ``full_mask`` and ``provenance()``;
``--aoflag-gpu-pin`` (a prefix of its source hash or clean git commit) refuses other kernels.  Each server writes
the kernels' provenance to ``server_<device>.json``; the pipeline records it in the run record.

Server usage (started by pipeline.GpuFlaggers)::

    CUDA_VISIBLE_DEVICES=<d> <gpu-python> -m ovro_fastcal.gpu_aoflag serve <queue dir> <device label> \
        <strategy.lua> <aoflag-gpu path> [<pin>]
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import sys
import time
from typing import Callable, Dict, Optional

import numpy as np

REQ, DONE, ALIVE, CANCEL, STARTING = ".req", ".done", ".alive", ".cancel", ".starting"
ALIVE_SECONDS = 30.0          # a server whose heartbeat is older is taken as gone
# a starting server (CUDA, kernels, warm-up) is waited for at most this long (--aoflag-start-timeout, or the
# start_timeout argument of flag_on_gpu)
START_SECONDS = float(os.environ.get("OVRO_FASTCAL_AOFLAG_START_TIMEOUT", "300"))
log = logging.getLogger(__name__)
GATHER_THREADS = int(os.environ.get("OVRO_FASTCAL_AOFLAG_GATHER_THREADS", "4"))


class GpuFlagUnavailable(RuntimeError):
    """No GPU server answered (none alive, timeout, or the server reported an error)."""


def _write_json_atomic(path: str, obj: Dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def servers_alive(queue_dir: str) -> int:
    """Servers whose heartbeat is fresh."""
    now = time.time()
    n = 0
    for name in os.listdir(queue_dir):
        if name.startswith("server_") and name.endswith(ALIVE):
            try:
                if now - os.path.getmtime(os.path.join(queue_dir, name)) < ALIVE_SECONDS:
                    n += 1
            except OSError:
                pass
    return n


def _pid_alive(pid: int) -> bool:
    """True if process `pid` exists and is not a zombie: a server that died during its warm-up and that the
    pipeline has not reaped yet still answers kill(pid, 0), but its /proc/<pid>/stat state is Z (or X)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:
        with open(f"/proc/{pid}/stat") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
        return state not in ("Z", "X")
    except (OSError, IndexError):
        return True                                  # no /proc: trust kill(pid, 0)


def write_starting_marker(queue_dir: str, device: str, pid: int) -> str:
    """``server_<device>.starting`` naming the server process `pid`, written by the pipeline right after it
    starts the server (no window before the server has imported in which a worker would fall back)."""
    path = os.path.join(queue_dir, f"server_{device}{STARTING}")
    _write_json_atomic(path, int(pid))
    return path


def server_status(queue_dir: str, start_timeout: Optional[float] = None) -> Dict:
    """{"alive": servers with a fresh heartbeat, "starting": servers still warming up, "notes": why a
    ``.starting`` marker was not counted}.  A marker counts while its process runs (not a zombie) and is
    younger than `start_timeout` (default START_SECONDS)."""
    cap = START_SECONDS if start_timeout is None else float(start_timeout)
    now = time.time()
    out: Dict = {"alive": servers_alive(queue_dir), "starting": 0, "notes": []}
    for name in os.listdir(queue_dir):
        if not (name.startswith("server_") and name.endswith(STARTING)):
            continue
        path = os.path.join(queue_dir, name)
        try:
            with open(path) as f:
                pid = int(f.read().strip() or 0)
            age = now - os.path.getmtime(path)
        except (OSError, ValueError):
            continue
        if pid <= 0 or not _pid_alive(pid):
            out["notes"].append(f"{name[:-len(STARTING)]} (pid {pid}) exited during warm-up")
        elif age >= cap:
            out["notes"].append(f"{name[:-len(STARTING)]} still warming up after {age:.0f} s "
                                f"(start timeout {cap:.0f} s)")
        else:
            out["starting"] += 1
    return out


def servers_starting(queue_dir: str, start_timeout: Optional[float] = None) -> int:
    """Servers still starting (server_status): requests made now are taken once they are ready."""
    return server_status(queue_dir, start_timeout)["starting"]


def servers_available(queue_dir: str, start_timeout: Optional[float] = None) -> int:
    """Servers that are alive or still starting (a request to them is answered or waited for)."""
    st = server_status(queue_dir, start_timeout)
    return st["alive"] + st["starting"]


def _unavailable(queue_dir: str, start_timeout: Optional[float], what: str) -> Optional[str]:
    """None if a server is alive or starting, else the reason (`what` and the notes of server_status)."""
    st = server_status(queue_dir, start_timeout)
    if st["alive"] or st["starting"]:
        return None
    return f"{what} in {queue_dir}" + (": " + "; ".join(st["notes"]) if st["notes"] else "")


# ---------------------------------------------------------------- client (preparation workers)

def flag_on_gpu(queue_dir: str, name: str, data_dir: str, strategy: str, timeout: float = 600.0,
                poll: float = 0.02, start_timeout: Optional[float] = None) -> Dict:
    """Have a GPU server flag `data_dir` (flag.npy updated in place); returns its statistics.

    Raises GpuFlagUnavailable when no server is alive or starting (at submission or while waiting; a server
    that died during its warm-up, or is still warming up after `start_timeout`, does not count), on
    timeout (`timeout` counts from the submission, waiting for a starting server included), or when the
    server failed.  The server writes flag.npy block by block as results come back, so after a failure or a
    withdrawal flag.npy may be partly written: the caller restores it (restore_flags, a new file, never a
    write into the one a server may still have mapped) before it runs the CPU worker."""
    reason = _unavailable(queue_dir, start_timeout, "no GPU flagging server alive or starting")
    if reason:
        raise GpuFlagUnavailable(reason)
    t0 = time.time()
    req = os.path.join(queue_dir, name + REQ)
    done = os.path.join(queue_dir, name + DONE)
    _write_json_atomic(req, {"data_dir": data_dir, "strategy": strategy, "t_submit": t0})
    last_check = t0
    while not os.path.exists(done):
        now = time.time()
        if now - t0 > timeout:
            _withdraw(req)
            raise GpuFlagUnavailable(f"GPU flagging of {name} not done after {timeout:.0f} s")
        if now - last_check > 2.0:
            last_check = now
            reason = _unavailable(queue_dir, start_timeout, "GPU flagging servers stopped")
            if reason:
                _withdraw(req)
                raise GpuFlagUnavailable(reason)
        time.sleep(poll)
    with open(done) as f:
        res = json.load(f)
    if "error" in res:
        raise GpuFlagUnavailable(f"GPU flagging of {name} failed on device {res.get('device')}: {res['error']}")
    res["stats"]["wait_s"] = round(time.time() - t0, 3)
    return res["stats"]


def restore_flags(data_dir: str, flag: np.ndarray) -> None:
    """Replace data_dir/flag.npy by `flag` through a new file and a rename: a GPU server that still has the old
    flag.npy mapped (a withdrawn request) writes into the old, unlinked inode, never into the restored flags,
    and no truncation happens under its map (SIGBUS)."""
    path = os.path.join(data_dir, "flag.npy")
    tmp = os.path.join(data_dir, f"flag.restore.{os.getpid()}.npy")
    np.save(tmp, np.ascontiguousarray(flag))
    os.replace(tmp, path)


def _withdraw(req: str) -> None:
    """Take back a request: unclaimed, it is removed; claimed, the server sees the cancel marker and leaves
    flag.npy alone."""
    open(req[:-len(REQ)] + CANCEL, "w").close()
    try:
        os.remove(req)
    except OSError:
        pass


# ---------------------------------------------------------------- server (GPU environment)

def _time_major(a1: np.ndarray, a2: np.ndarray, t: np.ndarray):
    """(n_time, n_baseline) when the rows are integrations in time order, each with the same baselines in
    the same order; None otherwise."""
    times = np.unique(t)
    nt = times.size
    if nt == 0 or t.size % nt:
        return None
    nbl = t.size // nt
    tt = t.reshape(nt, nbl)
    if not (np.all(tt == tt[:, :1]) and np.all(np.diff(tt[:, 0]) > 0)):
        return None
    if not (np.all(a1.reshape(nt, nbl) == a1[:nbl]) and np.all(a2.reshape(nt, nbl) == a2[:nbl])):
        return None
    return nt, nbl


class _Pipe:
    """Pinned host and device double buffers for blocks of up to `cb` baselines of an (nt, nf) subband, kept
    across requests: block k+1 is gathered into pinned memory and copied to the GPU on a side stream while the
    strategy runs on block k."""

    def __init__(self, nt: int, cb: int, nf: int):
        import cupy as cp
        self.key = (nt, cb, nf)
        n = nt * cb * nf * 4

        def pinned(dtype):
            return np.frombuffer(cp.cuda.alloc_pinned_memory(n * np.dtype(dtype).itemsize), dtype, n)

        self.hd = [pinned(np.complex64) for _ in range(2)]
        self.hf = [pinned(np.bool_) for _ in range(2)]
        self.ho = pinned(np.bool_)
        self.dd = [cp.empty(n, cp.complex64) for _ in range(2)]
        self.df = [cp.empty(n, cp.bool_) for _ in range(2)]
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.ev = [cp.cuda.Event() for _ in range(2)]
        from concurrent.futures import ThreadPoolExecutor
        self.gatherers = ThreadPoolExecutor(max_workers=GATHER_THREADS)

    def stage(self, s: int, vis4, flag4, b0: int, b1: int) -> None:
        """Block b0:b1 of vis4 / flag4 (nt, nbl, nf, 4) into buffer set s (host gather, then async H2D)."""
        nt, _, nf, _ = vis4.shape
        shape = (nt, b1 - b0, nf, 4)
        n = int(np.prod(shape))
        hd, hf = self.hd[s][:n].reshape(shape), self.hf[s][:n].reshape(shape)
        # the gather is the data path's floor: split over GATHER_THREADS (numpy copies release the GIL)
        parts = np.linspace(b0, b1, GATHER_THREADS + 1).astype(int)

        def gather(k):
            c0, c1 = parts[k], parts[k + 1]
            np.copyto(hd[:, c0 - b0:c1 - b0], vis4[:, c0:c1])
            np.copyto(hf[:, c0 - b0:c1 - b0], flag4[:, c0:c1])

        list(self.gatherers.map(gather, range(GATHER_THREADS)))
        self.dd[s][:n].set(hd.reshape(-1), stream=self.stream)
        self.df[s][:n].set(hf.reshape(-1), stream=self.stream)
        self.ev[s].record(self.stream)


_PIPE = {}


def _pipe(nt: int, cb: int, nf: int) -> _Pipe:
    p = _PIPE.get("p")
    if p is None or p.key != (nt, cb, nf):
        _PIPE.clear()
        p = _PIPE["p"] = _Pipe(nt, cb, nf)
    return p


def flag_data_dir(ag, data_dir: str, cancelled: Callable[[], bool] = lambda: False, blocks: int = 4) -> Dict:
    """Flag one SubbandData directory on the current GPU (aoflag_worker.flag_subband's flags and statistics).

    The baselines go through the GPU in `blocks` blocks (copy of the next block overlapping the strategy on
    the current one, through flag_hour's CuPy path); each block's flags are written to flag.npy as it comes
    back, unless `cancelled()` is true by then."""
    import cupy as cp
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.perf_counter()
    a1 = np.load(os.path.join(data_dir, "antenna1.npy"))
    a2 = np.load(os.path.join(data_dir, "antenna2.npy"))
    t = np.load(os.path.join(data_dir, "time.npy"))
    shape = _time_major(a1, a2, t)
    if shape is None:
        raise ValueError(f"{data_dir}: rows are not whole integrations with one baseline order")
    nt, nbl = shape
    vis = np.load(os.path.join(data_dir, "vis.npy"), mmap_mode="r")
    flag = np.load(os.path.join(data_dir, "flag.npy"), mmap_mode="r+")
    nf = vis.shape[1]
    vis4, flag4 = vis.reshape(nt, nbl, nf, 4), flag.reshape(nt, nbl, nf, 4)
    is_cross = a1[:nbl] != a2[:nbl]
    bounds = np.linspace(0, nbl, max(1, blocks) + 1).astype(int)
    pipe = _pipe(nt, int(np.max(np.diff(bounds))), nf)
    t1 = time.perf_counter()
    n_run = before = after = 0
    t_wait = t_flag = t_back = 0.0
    with ThreadPoolExecutor(max_workers=1) as stager:
        fut = stager.submit(pipe.stage, 0, vis4, flag4, int(bounds[0]), int(bounds[1]))
        for k in range(len(bounds) - 1):
            b0, b1 = int(bounds[k]), int(bounds[k + 1])
            s = k % 2
            ta = time.perf_counter()
            fut.result()
            if k + 2 < len(bounds):
                fut = stager.submit(pipe.stage, 1 - s, vis4, flag4, int(bounds[k + 1]), int(bounds[k + 2]))
            cp.cuda.get_current_stream().wait_event(pipe.ev[s])
            tb = time.perf_counter()
            shp = (nt, b1 - b0, nf, 4)
            n = int(np.prod(shp))
            d, f = pipe.dd[s][:n].reshape(shp), pipe.df[s][:n].reshape(shp)
            init = f.any(axis=3)                                   # (nt, nb, nf)
            cross = np.flatnonzero(is_cross[b0:b1])
            full = init.all(axis=(0, 2)).get()
            rows = cross[~full[cross]]
            before += int(init[:, cross].sum())
            out = ag.flag_hour(d, f, rows=rows, full_mask="keep")  # synchronises before returning
            after += int(out[:, cross].any(axis=3).sum())
            tc = time.perf_counter()
            ho = pipe.ho[:n].reshape(shp)
            out.get(out=ho)
            if cancelled():
                raise RuntimeError("request withdrawn by the worker (timeout): flags not written")
            flag4[:, b0:b1] = ho
            n_run += rows.size
            t_wait += tb - ta
            t_flag += tc - tb
            t_back += time.perf_counter() - tc
    flag.flush()
    del flag, flag4
    t2 = time.perf_counter()
    nc = int(is_cross.sum())
    n = nc * nt * nf
    return dict(baselines=nc, run=int(n_run), skipped_fully_flagged=int(nc - n_run), engine="gpu",
                flag_frac_before=before / max(1, n), flag_frac_after=after / max(1, n),
                load_s=round(t1 - t0, 3), stage_wait_s=round(t_wait, 3), flag_s=round(t_flag, 3),
                back_s=round(t_back, 3), seconds=round(t2 - t0, 3))


class KernelsRefused(RuntimeError):
    """The aoflag_gpu module found cannot be used (too old, other strategy, not the pinned kernels)."""


def load_kernels(path: str, strategy: str, pin: str = ""):
    """TTCalX ``ttcalx_imager.aoflag_gpu`` from `path` (prepended to sys.path; "" = the environment's), checked:
    flag_hour with full_mask (fast-calibration needs "keep"), the strategy, and `pin` when given."""
    if path and path not in sys.path:
        sys.path.insert(0, path)
    from ttcalx_imager import aoflag_gpu as ag
    if "full_mask" not in inspect.signature(ag.flag_hour).parameters:
        raise KernelsRefused(f"{ag.__file__}: flag_hour has no full_mask (TTCalX older than the GPU AOFlagger "
                             "release)")
    ag.check_strategy(strategy)
    if pin:
        if not hasattr(ag, "matches_pin"):
            raise KernelsRefused(f"{ag.__file__} has no provenance: cannot check --aoflag-gpu-pin {pin!r}")
        if not ag.matches_pin(pin):
            prov = kernel_provenance(ag)
            raise KernelsRefused(f"{ag.__file__}: kernels (source {str(prov.get('source_sha256'))[:12]}, commit "
                                 f"{prov.get('git_commit')}) do not match --aoflag-gpu-pin {pin!r}")
    return ag


def kernel_provenance(ag) -> Dict:
    """aoflag_gpu.provenance() (module, version, source hash, git commit), or at least the module file."""
    if hasattr(ag, "provenance"):
        try:
            return dict(ag.provenance())
        except Exception as e:
            return {"module": getattr(ag, "__file__", "?"), "error": f"{type(e).__name__}: {e}"}
    return {"module": getattr(ag, "__file__", "?")}


def _warm(ag, nt: int = 6, nf: int = 192, nbl: int = 62128, blocks: int = 4) -> None:
    """One request's work on zeros of the expected shape: kernels and CuPy reductions compiled or loaded,
    work buffers, pinned / device block buffers and the memory pool allocated before the first request."""
    import tempfile
    d = tempfile.mkdtemp(prefix="gpu_aoflag_warm_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        bl = np.arange(nbl)
        a1, a2 = (bl // 400).astype(np.int32), (bl % 400).astype(np.int32)
        np.save(os.path.join(d, "antenna1.npy"), np.tile(a1, nt))
        np.save(os.path.join(d, "antenna2.npy"), np.tile(a2, nt))
        np.save(os.path.join(d, "time.npy"), np.repeat(np.arange(nt, dtype=np.float64), nbl))
        np.save(os.path.join(d, "vis.npy"), np.zeros((nt * nbl, nf, 4), np.complex64))
        np.save(os.path.join(d, "flag.npy"), np.zeros((nt * nbl, nf, 4), np.bool_))
        flag_data_dir(ag, d, blocks=blocks)
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


def serve(queue_dir: str, device: str, strategy: str, kernels_path: str, pin: str = "", poll: float = 0.02,
          warm_shape: Optional[tuple] = (6, 192, 62128)) -> int:
    """The server loop: load and check the kernels, warm up, write provenance, beat, answer requests until the
    queue's ``stop`` file appears.  Returns the exit status (2: the kernels were refused or failed to load)."""
    import threading
    alive = os.path.join(queue_dir, f"server_{device}{ALIVE}")
    starting = os.path.join(queue_dir, f"server_{device}{STARTING}")
    stop = os.path.join(queue_dir, "stop")
    t_start = time.time()
    try:
        ag = load_kernels(kernels_path, strategy, pin)
        prov = kernel_provenance(ag)
        _write_json_atomic(os.path.join(queue_dir, f"server_{device}.json"),
                           {"device": device, "pid": os.getpid(), "kernels": prov})
        if warm_shape:
            _warm(ag, *warm_shape)
    except Exception as e:
        log.error("GPU_AOFLAG device %s unavailable: %s: %s", device, type(e).__name__, e)
        _write_json_atomic(os.path.join(queue_dir, f"server_{device}.json"),
                           {"device": device, "pid": os.getpid(), "error": f"{type(e).__name__}: {e}"})
        _remove(starting)
        return 2
    halt = threading.Event()

    def beat() -> None:
        while not halt.is_set():
            with open(alive, "w") as f:
                f.write(str(os.getpid()))
            halt.wait(1.0)

    hb = threading.Thread(target=beat, daemon=True)
    hb.start()
    while not os.path.exists(alive):
        time.sleep(0.01)
    _remove(starting)
    log.info("GPU_AOFLAG ready device %s in %.1f s, kernels %s (source %s, commit %s)", device,
             time.time() - t_start, prov.get("module"), str(prov.get("source_sha256"))[:12], prov.get("git_commit"))
    n = 0
    try:
        while not os.path.exists(stop):
            reqs = sorted(x for x in os.listdir(queue_dir) if x.endswith(REQ))
            if not reqs:
                time.sleep(poll)
                continue
            name = reqs[0][:-len(REQ)]
            claimed = os.path.join(queue_dir, f"{name}.run.{device}")
            try:
                os.rename(os.path.join(queue_dir, reqs[0]), claimed)
            except OSError:                      # another server took it
                continue
            with open(claimed) as f:
                req = json.load(f)
            t_claim = time.time()
            try:
                stats = flag_data_dir(ag, req["data_dir"],
                                      lambda: os.path.exists(os.path.join(queue_dir, name + CANCEL)))
                stats.update(device=device, queue_s=round(t_claim - req["t_submit"], 3))
                res = {"stats": stats, "device": device}
            except Exception as e:               # the worker falls back to the CPU
                res = {"error": f"{type(e).__name__}: {e}", "device": device}
            _write_json_atomic(os.path.join(queue_dir, name + DONE), res)
            log.info("GPU_AOFLAG %s %s", name, json.dumps(res))
            n += 1
    finally:
        halt.set()
        _remove(alive)
    log.info("GPU_AOFLAG stop device %s after %d requests", device, n)
    return 0


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def main(argv=None) -> int:
    a = sys.argv[1:] if argv is None else argv
    if a and a[0] == "serve":
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
        return serve(a[1], a[2], a[3], a[4] if len(a) > 4 else "", a[5] if len(a) > 5 else "")
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
