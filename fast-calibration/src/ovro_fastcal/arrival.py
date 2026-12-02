"""Start calibration while its input files are still arriving.

The production scheduler (gpu-subband-imaging/scripts/run_daily_cal_lst.py) takes, for a target
time t0, the first 6 archive files at or after t0 of every band (13 MHz excluded), waits until
the newest of all 90 files is 600 s old (polling every 300 s), stages them and only then starts
calibration_master.py. ArrivalWatcher uses the same file choice (select_files is an exact copy)
but hands every subband to a callback as soon as its own 6 files are complete, so per-subband
preparation (copy, AOFlagger) overlaps the arrival of the other subbands.

A file counts as complete once its size has not changed over `stable_polls` consecutive polls
and, for a .ms.tar, it ends with the tar end-of-archive marker (two zero blocks after a valid
first header), or, for a .ms directory, its table.dat is present.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence

log = logging.getLogger(__name__)

BANDS = (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64, 69, 73, 78, 82)   # run_daily_cal_lst.BANDS
N_FILES = 6
_TS_RE = re.compile(r"(\d{8})_(\d{6})")
_TAR_BLOCK = 512

ReadyCallback = Callable[[int, List[Path]], None]


def timestamp(name: str) -> str:
    """``YYYYMMDD_HHMMSS`` part of a snapshot name (gpu_subband_imaging.lst.timestamp)."""
    m = _TS_RE.search(Path(name.rstrip("/")).name)
    if not m:
        raise ValueError(f"no YYYYMMDD_HHMMSS timestamp in {name}")
    return f"{m.group(1)}_{m.group(2)}"


def select_files(slow: str, date: str, t0: datetime, bands: Iterable[int], n: int
                 ) -> Dict[int, List[Path]]:
    """First n archive files at or after t0 per band (run_daily_cal_lst.select_files)."""
    stamp = t0.strftime("%Y%m%d_%H%M%S")
    out = {}
    for b in bands:
        files: List[Path] = []
        for h in (t0.hour, t0.hour + 1):
            d = Path(slow) / f"{b}MHz" / date / f"{h:02d}"
            if d.is_dir():
                files += sorted(p for p in d.iterdir()
                                if p.name.endswith((".ms.tar", ".ms")) and timestamp(p.name) >= stamp)
        out[b] = sorted(files, key=lambda p: p.name)[:n]
    return out


def _size(path: Path) -> int:
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return path.stat().st_size


def looks_complete(path: Path) -> bool:
    """Structural completeness: tar end-of-archive marker, or table.dat of an MS directory."""
    if path.is_dir():
        return (path / "table.dat").is_file()
    size = path.stat().st_size
    if size < 3 * _TAR_BLOCK or size % _TAR_BLOCK:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(size - 2 * _TAR_BLOCK)
            if f.read(2 * _TAR_BLOCK).strip(b"\0"):
                return False
        with tarfile.open(path) as tf:
            return tf.next() is not None
    except (OSError, tarfile.TarError):
        return False


class ArrivalWatcher:
    """Polls the archive and calls on_subband_ready(band, files) once per completed subband."""

    def __init__(self, slow: str, date: str, t0: datetime, on_subband_ready: ReadyCallback,
                 bands: Sequence[int] = BANDS, n_files: int = N_FILES, poll_seconds: float = 5.0,
                 stable_polls: int = 2) -> None:
        self.slow = slow
        self.date = date
        self.t0 = t0
        self.callback = on_subband_ready
        self.bands = list(bands)
        self.n_files = n_files
        self.poll_seconds = poll_seconds
        self.stable_polls = stable_polls
        self.ready: Dict[int, List[Path]] = {}
        self.ready_at: Dict[int, float] = {}
        self._sizes: Dict[Path, int] = {}
        self._stable: Dict[Path, int] = {}

    def _stable_and_complete(self, path: Path) -> bool:
        try:
            size = _size(path)
        except OSError:
            return False
        same = size > 0 and self._sizes.get(path) == size
        self._sizes[path] = size
        self._stable[path] = self._stable.get(path, 0) + 1 if same else 0
        return self._stable[path] >= self.stable_polls and looks_complete(path)

    def poll(self) -> List[int]:
        """One pass over the archive; returns the bands that became ready (callback called)."""
        newly = []
        pending = [b for b in self.bands if b not in self.ready]
        selection = select_files(self.slow, self.date, self.t0, pending, self.n_files)
        for band, files in selection.items():
            if len(files) < self.n_files:
                continue
            if all([self._stable_and_complete(p) for p in files]):
                self.ready[band] = files
                self.ready_at[band] = time.time()
                newly.append(band)
                log.info("Subband %d MHz ready (%d files).", band, len(files))
                self.callback(band, files)
        return newly

    def expected_bands(self) -> List[int]:
        """Bands production waits for: those whose date directory exists (run_daily_cal_lst.ready)."""
        return [b for b in self.bands if (Path(self.slow) / f"{b}MHz" / self.date).is_dir()]

    def done(self) -> bool:
        expected = self.expected_bands()
        return bool(expected) and all(b in self.ready for b in expected)

    def run(self, deadline: Optional[float] = None) -> Dict[int, List[Path]]:
        """Poll until every expected band is ready or `deadline` (epoch seconds) has passed."""
        while True:
            self.poll()
            if self.done():
                return dict(self.ready)
            if deadline is not None and time.time() > deadline:
                missing = sorted(set(self.expected_bands()) - set(self.ready))
                log.warning("Arrival deadline passed; bands not ready: %s", missing)
                return dict(self.ready)
            time.sleep(self.poll_seconds)


def staged_name(path) -> str:
    """Name of the staged MS for an archive file (<name>.ms.tar extracts to <name>.ms)."""
    name = Path(str(path).rstrip("/")).name
    return name[:-4] if name.endswith(".ms.tar") else name


def stage_files(files: Sequence[Path], dest: Path) -> int:
    """Extract/copy one band's files into dest (run_daily_cal_lst.stage for one band)."""
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        if f.name.endswith(".ms.tar"):
            with tarfile.open(f) as tf:
                tf.extractall(dest)
        else:
            shutil.copytree(f, dest / f.name, dirs_exist_ok=True)
    return len(files)


def replay_ready_times(arrivals: Mapping[int, Sequence[float]], poll_seconds: float,
                       stable_polls: int, first_poll: float) -> Dict[int, float]:
    """When ArrivalWatcher would call back each band, given its files' final-write times.

    A file is seen at full size at the first poll after it lands and is accepted after
    `stable_polls` further polls without change.
    """
    out = {}
    for band, times in arrivals.items():
        last = max(times)
        k = max(0, int(-(-(last - first_poll) // poll_seconds)))
        out[band] = first_poll + (k + stable_polls) * poll_seconds
    return out


def production_start_time(newest_mtime: float, stable_seconds: float, poll_seconds: float,
                          first_poll: float) -> float:
    """First run_daily_cal_lst poll at which the newest file is stable_seconds old."""
    need = newest_mtime + stable_seconds
    k = max(0, int(-(-(need - first_poll) // poll_seconds)))
    return first_poll + k * poll_seconds


def file_mtimes(selection: Mapping[int, Sequence[Path]]) -> Dict[int, List[float]]:
    """Final-write times (st_mtime) of the selected files."""
    return {b: [os.stat(p).st_mtime for p in files] for b, files in selection.items()}
