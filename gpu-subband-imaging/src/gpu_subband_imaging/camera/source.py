"""Where camera-mode snapshots come from.

An ``InputSource`` yields ``Arrival`` records in time order; the camera worker preps each one as it arrives.

* ``ReplaySource``: snapshot tars (or MS directories) that are already on disk -- a manifest, or the band's
  inputs of the configured date and LST hours -- released at a configurable cadence: ``realtime`` (each one at
  its own time offset from the first, i.e. the 10-s snapshot spacing), a speed factor (``"4"``: four times real
  time) or ``asap`` (as fast as the worker takes them).  The arrival time of a snapshot is when the source
  releases it; latencies are measured from there.
* ``StreamSource``: the interface of a direct recorder feed (no tar / Lustre staging).  Not implemented: a
  concrete source would subclass it and yield one Arrival per snapshot as the recorder writes it.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence

from .. import lst

log = logging.getLogger("gsi.camera.source")

INPUT_SUFFIXES = ("_averaged.ms.tar", "_averaged.ms", ".ms.tar", ".ms")


@dataclass(frozen=True)
class Arrival:
    """One snapshot handed to the camera worker."""

    path: str                 # the tar / MS the worker stages and preps
    stamp: str                # <date>_<time>_<band>MHz
    obs_time: datetime        # UTC start of the snapshot (from its name)
    arrival: float            # time.time() when the source released it
    meta: Dict[str, object] = field(default_factory=dict)


def stamp_of(path: str) -> str:
    """<date>_<time>_<band>MHz of an input path (as the worker names snapshots)."""
    name = Path(path).name
    for suffix in INPUT_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    raise ValueError(f"unsupported measurement-set input: {path}")


class InputSource:
    """Base class: iterate to get Arrivals in time order; ``close`` stops early."""

    def __iter__(self) -> Iterator[Arrival]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def describe(self) -> Dict[str, object]:
        return dict(kind=type(self).__name__)


class ReplaySource(InputSource):
    """Inputs already on disk, released at ``speed`` x real time (None = as fast as possible).

    paths: the inputs (any order; sorted by observation time, duplicates of a stamp dropped).  clock / sleep:
    injectable for tests."""

    def __init__(self, paths: Sequence[str], speed: Optional[float] = 1.0,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        if speed is not None and not speed > 0:
            raise ValueError(f"replay speed must be > 0 or None, got {speed!r}")
        seen: Dict[str, str] = {}
        for p in paths:
            st = stamp_of(p)
            if st in seen:
                log.warning("replay: %s and %s are the same snapshot; keeping the first", seen[st], p)
                continue
            seen[st] = p
        self.items = sorted(((lst.frame_time(st), st, p) for st, p in seen.items()), key=lambda x: (x[0], x[1]))
        self.speed = speed
        self._clock, self._sleep = clock, sleep
        self._stop = False

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Arrival]:
        if not self.items:
            return
        t_obs0 = self.items[0][0]
        t_wall0 = self._clock()
        for obs, st, p in self.items:
            if self._stop:
                return
            if self.speed is not None:
                due = t_wall0 + (obs - t_obs0).total_seconds() / self.speed
                wait = due - self._clock()
                if wait > 0:
                    self._sleep(wait)
            yield Arrival(path=p, stamp=st, obs_time=obs, arrival=self._clock())

    def close(self) -> None:
        self._stop = True

    def describe(self) -> Dict[str, object]:
        d: Dict[str, object] = dict(kind="replay", n=len(self.items),
                                    speed="asap" if self.speed is None else self.speed)
        if self.items:
            d.update(first=self.items[0][1], last=self.items[-1][1])
        return d


class StreamSource(InputSource):
    """A direct feed from the data recorders (interface only).

    A concrete source yields one Arrival per snapshot in time order as soon as the snapshot is complete,
    with ``path`` naming something the worker's staging understands (an MS directory on node-local storage),
    ``stamp`` / ``obs_time`` from the recorder's timestamp and ``arrival`` = time.time() when it was complete.
    It must not block for longer than one snapshot interval without yielding or ending (the worker's look-ahead
    and latency accounting assume a live feed); ``close`` must make the iterator end."""

    def __iter__(self) -> Iterator[Arrival]:
        raise NotImplementedError("camera.source: stream (a direct recorder feed) is not implemented yet; "
                                  "use camera.source: replay")


def read_manifest(path: str) -> List[str]:
    """Inputs listed one per line (blank lines and '#' comments ignored)."""
    out = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            out.append(s)
    return out


def list_inputs(data_root: str, band: int, date: str, hours, lst_hours: Sequence[int],
                sun_cut: bool) -> List[str]:
    """The band's inputs of ``date`` under data_root (<root>/<band>MHz/<date>/<UTC hour>/*.ms.tar or *.ms), in
    the configured LST hours and passing the Sun cut, as the orchestrator selects them for a run."""
    root = Path(data_root) / f"{band}MHz" / date
    dirs = sorted(p for p in root.iterdir() if p.is_dir()) if hours == "all" else \
        [root / str(h) for h in hours]
    found: List[str] = []
    for d in dirs:
        if not d.is_dir():
            continue
        found += [str(p) for p in d.iterdir()
                  if p.name.endswith(".ms.tar") or (p.name.endswith(".ms") and p.is_dir())]
    found.sort(key=lambda p: Path(p).name)
    if lst_hours:
        groups = lst.group(found, lst_hours, sun_cut)
        found = sorted((p for v in groups.values() for p in v), key=lambda p: Path(p).name)
    return found


def make_source(kind: str, paths: Sequence[str], speed: Optional[float]) -> InputSource:
    """The configured source: replay over ``paths``; stream is the not-yet-implemented recorder feed."""
    if kind == "replay":
        return ReplaySource(paths, speed)
    if kind == "stream":
        return StreamSource()
    raise ValueError(f"unknown camera source {kind!r}")
