"""Where the gsi v3 hour store keeps the band-hour's records: RAM or a spill file (design 5.2).

``plan_store`` decides at batch start: ``v3.store: ram | spill | auto``.  auto keeps the
records in RAM when ``need = n_todo * record bytes * 1.15`` fits into MemAvailable minus
``v3.ram_reserve_gb`` minus what the other gsi v3 processes on the node reserved, else it
spills: the records are appended to a GSIV file in the first ``v3.spill_dirs`` entry with
``need * 1.2`` free and memory-mapped from there (``HourStore`` memmap backend).

Reservations: each batch writes ``/dev/shm/gsi3_mem_<uid>_<pid>.json`` with the bytes it keeps
in RAM (plus named extras such as the v3.aoflag_engine gpu flag buffer, ``reserve_extra``);
``reserved_by_others`` sums the files of live processes (stale ones are ignored), so two GPU processes on
one node do not both count the same free RAM.  It looks the files up by the pids in /proc instead of
listing /dev/shm, which can hold millions of other programs' files (OpenMP's __KMP_REGISTERED_LIB_*
leak: 6.6 million on lwacalim06, ~10 s per listing).

``MemoryGuard.check`` is called during the batch (every ``every`` snapshots): MemAvailable below
the reserve -> spill now (logged V3_MEM_SPILL by the caller).  numpy only; Linux /proc/meminfo
(other systems: MemAvailable unknown -> RAM, the guard never fires).
"""
from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

GB = 1e9
RECORD_BYTES = 34.5e6          # typical compact record (2.03 M kept samples); design 1.2
RECORD_BYTES_HIGH = 21e6       # bands >= 82 MHz (85-100 MHz flagged)
NEED_FACTOR = 1.15
SPILL_FREE_FACTOR = 1.2
RES_PREFIX = "gsi3_mem_"
# what one GPU process of the v3 batch needs besides the records (design 5.1): 4 prep processes
# (~5.6 GB), the Julia daemon (~3-4 GB), the engine (CuPy / cuFINUFFT host side, ~5 GB), hour-stage
# transients (~2 GB); the ring and the tmpfs raw MSes are /dev/shm (worker_v3._plan_shm)
FIXED_BYTES = 15e9
PREP_PROC_BYTES = 1.4e9         # one prep process (~5.6 GB for the 4 in FIXED_BYTES)
GAIN_CACHE_BYTES = 0.8e9        # v3.prep_gain_cache, per prep process (192 channels)


def fixed_bytes(prep_procs: int = 4, gain_cache: bool = False) -> float:
    """FIXED_BYTES for this many prep processes (FIXED_BYTES counts 4), plus the gain cache when it is on."""
    return (FIXED_BYTES + max(0, prep_procs - 4) * PREP_PROC_BYTES
            + (prep_procs * GAIN_CACHE_BYTES if gain_cache else 0.0))


def mem_available(meminfo: str = "/proc/meminfo") -> Optional[float]:
    """MemAvailable in bytes, None when unknown."""
    try:
        with open(meminfo) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    return None


def peak_rss() -> float:
    """Peak RSS of this process in bytes (ru_maxrss, kB on Linux)."""
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024.0


def est_record_bytes(band: int) -> float:
    return RECORD_BYTES_HIGH if int(band) >= 82 else RECORD_BYTES


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def reservation_path(root: str = "/dev/shm", pid: Optional[int] = None) -> Path:
    return Path(root) / f"{RES_PREFIX}{os.getuid()}_{pid or os.getpid()}.json"


def _own_reservation(root: str = "/dev/shm") -> dict:
    try:
        return json.loads(reservation_path(root).read_text())
    except (OSError, ValueError):
        return {}


def _write_reservation(rec: dict, root: str = "/dev/shm") -> Optional[Path]:
    p = reservation_path(root)
    try:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, p)
        return p
    except OSError:
        return None


def reserve(nbytes: float, root: str = "/dev/shm", **info) -> Optional[Path]:
    """Write this process's RAM reservation (None if the directory is not writable).  ``bytes`` (what the other
    processes count) is `nbytes` plus the named extras of reserve_extra, which are kept."""
    extra = {k: float(v) for k, v in (_own_reservation(root).get("extra") or {}).items()}
    rec = dict(info, base=float(nbytes), extra=extra, bytes=float(nbytes) + sum(extra.values()), pid=os.getpid())
    return _write_reservation(rec, root)


def reserve_extra(name: str, nbytes: float, root: str = "/dev/shm") -> Optional[Path]:
    """Add (or with 0 remove) a named extra to this process's reservation, e.g. the v3.aoflag_engine gpu flag
    buffer and kept slots in /dev/shm; the base reservation and the other extras are kept."""
    rec = _own_reservation(root)
    extra = {k: float(v) for k, v in (rec.get("extra") or {}).items()}
    if nbytes > 0:
        extra[name] = float(nbytes)
    else:
        extra.pop(name, None)
    base = float(rec.get("base", 0.0))
    rec.update(base=base, extra=extra, bytes=base + sum(extra.values()), pid=os.getpid())
    return _write_reservation(rec, root)


def unreserve(root: str = "/dev/shm") -> None:
    try:
        reservation_path(root).unlink()
    except OSError:
        pass


PROC = "/proc"


def _processes(proc: Optional[str] = None) -> Optional[List[Tuple[int, int]]]:
    """(pid, uid) of every process on the node from /proc (`proc`, default PROC); None when /proc cannot list them
    all (not Linux, or mounted with hidepid: then /proc/1 of root is not visible)."""
    proc = PROC if proc is None else proc
    if not os.path.isdir(os.path.join(proc, "1")):
        return None
    try:
        names = os.listdir(proc)
    except OSError:
        return None
    out = []
    for n in names:
        if n.isdigit():
            try:
                out.append((int(n), os.stat(os.path.join(proc, n)).st_uid))
            except OSError:              # exited meanwhile
                continue
    return out


def _reservation_files(root: str) -> List[Path]:
    """The reservation files of the other live processes: looked up by pid and uid from /proc (one lookup per
    process; /dev/shm is not listed), else, without a usable /proc, by listing `root`."""
    me = os.getpid()
    procs = _processes()
    if procs is not None:
        return [Path(root, f"{RES_PREFIX}{uid}_{pid}.json") for pid, uid in procs if pid != me]
    try:
        names = os.listdir(root)
    except OSError:
        return []
    files = []
    for n in names:
        if not (n.startswith(RES_PREFIX) and n.endswith(".json")):
            continue
        try:
            pid = int(n[len(RES_PREFIX):-len(".json")].split("_")[-1])
        except ValueError:
            continue
        if pid != me and _pid_alive(pid):
            files.append(Path(root, n))
    return files


def reserved_by_others(root: str = "/dev/shm") -> float:
    """Bytes reserved by other live gsi v3 processes (any user) on this node."""
    tot = 0.0
    for p in _reservation_files(root):
        try:
            tot += float(json.loads(p.read_text()).get("bytes", 0.0))
        except (OSError, ValueError, AttributeError):    # no file (most processes are not gsi), or unreadable
            continue
    return tot


@dataclass
class StorePlan:
    backend: str                      # ram | memmap
    need_bytes: float
    avail_bytes: Optional[float]      # MemAvailable - reserve - others (None: unknown)
    spill_dir: Optional[str] = None   # where the GSIV file goes (spill, or the local checkpoint)
    reason: str = ""
    notes: List[str] = field(default_factory=list)
    record_bytes: float = 0.0          # the records' part of need_bytes

    def as_dict(self) -> dict:
        return dict(backend=self.backend, need_GB=self.need_bytes / GB, records_GB=self.record_bytes / GB,
                    avail_GB=None if self.avail_bytes is None else self.avail_bytes / GB,
                    spill_dir=self.spill_dir, reason=self.reason, notes=list(self.notes))


def first_spill_dir(dirs: Sequence[str], need: float) -> Optional[str]:
    """First entry of ``dirs`` that exists or can be made and has need x 1.2 free.  Never Lustre."""
    for d in dirs:
        if not d or Path(d).parts[:2] == ("/", "lustre"):
            continue
        try:
            Path(d).mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(d).free >= need * SPILL_FREE_FACTOR:
                return d
        except OSError:
            continue
    return None


def plan_store(mode: str, n_records: int, band: int, reserve_gb: float, spill_dirs: Sequence[str],
               record_bytes: Optional[float] = None, avail: Optional[float] = None,
               others: Optional[float] = None, want_file: bool = False, fixed_bytes: float = FIXED_BYTES,
               prefer_dir: Optional[str] = None) -> StorePlan:
    """RAM or spill for the band-hour's ``n_records`` records (all of them: those to make and those
    already in a checkpoint; ``mode`` = v3.store).  RAM if records x 1.15 + ``fixed_bytes`` fit into
    MemAvailable - reserve - other reservations.  ``want_file``: a local checkpoint is wanted anyway
    (v3.checkpoint: local), so a spill dir is chosen in RAM mode too; ``prefer_dir``: the dir that
    already holds this batch's checkpoint (always taken).  Raises RuntimeError when a spill is needed
    and no spill dir has room."""
    rb = float(record_bytes or est_record_bytes(band))
    rec_need = max(0, int(n_records)) * rb * NEED_FACTOR
    need = rec_need + fixed_bytes
    if avail is None:
        avail = mem_available()
    others = reserved_by_others() if others is None else others
    free = None if avail is None else avail - reserve_gb * GB - others
    notes = []
    if mode == "ram":
        backend, why = "ram", "v3.store=ram"
    elif mode == "spill":
        backend, why = "memmap", "v3.store=spill"
    elif free is None:
        backend, why = "ram", "MemAvailable unknown"
    elif need <= free:
        backend, why = "ram", f"need {need / GB:.1f} GB <= {free / GB:.1f} GB free of the reserve"
    else:
        backend, why = "memmap", f"need {need / GB:.1f} GB > {free / GB:.1f} GB free of the reserve"
    d = None
    if prefer_dir is not None:
        d = prefer_dir
    elif backend == "memmap" or want_file:
        d = first_spill_dir(spill_dirs, rec_need)
        if d is None:
            if backend == "memmap":
                raise RuntimeError(f"v3.store: spill needed ({why}) but no v3.spill_dirs entry {list(spill_dirs)} "
                                   f"has {rec_need * SPILL_FREE_FACTOR / GB:.1f} GB free")
            notes.append(f"no spill dir with {rec_need * SPILL_FREE_FACTOR / GB:.1f} GB free: no local checkpoint")
    p = StorePlan(backend, need, free, d, why, notes)
    p.record_bytes = rec_need
    return p


@dataclass
class MemoryGuard:
    """Mid-batch check (design 5.2.2), every ``every`` snapshots: True each time MemAvailable is
    below the reserve (the caller escalates: spill, then less lookahead and no tmpfs untar)."""
    reserve_gb: float
    every: int = 2
    n: int = 0
    fired: int = 0

    def check(self, avail: Optional[float] = None) -> bool:
        self.n += 1
        if self.n % max(1, self.every):
            return False
        avail = mem_available() if avail is None else avail
        if avail is not None and avail < self.reserve_gb * GB:
            self.fired += 1
            return True
        return False
