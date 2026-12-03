"""LST hours, their 10-min intervals and when their products can be made (camera mode bookkeeping).

The 10-min intervals follow hour mode's rule, so that the same snapshots give the same products and names:
interval k of a band-hour's n imaged snapshots (time order) holds indices [floor(k n / 6), floor((k + 1) n / 6))
(``interval_bounds``; ``ttcalx_imager.hour`` / wsclean ``-intervals-out``), and its ``<mid>`` is the middle of
those snapshots' centre times (``hour_lst.place_products``).  n is known only at the end of the hour, so camera
mode predicts it: the snapshots of the hour so far plus the frames still to come before the LST hour ends at the
stream's cadence.  An interval is made as soon as all its snapshots (under the prediction) are imaged.  When the
hour is complete the intervals are recomputed with the real n; an interval whose snapshots differ from the ones
it was made with (a missing input, a failed snapshot, a frame at the hour edge) is made again, so the final
products are hour mode's in every case, and only those intervals wait for the end of the hour.

The pilot V QA exclusions follow the same pattern (``HourBook(causal_qa=..., hour_qa=...)``): an interval made
early leaves out the snapshots the causal QA rejected; when the hour is complete the hour-relative decision (hour
mode's) is taken once, and an interval whose exclusions differ under it is made again (``Hour.redone_qa``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional, Set, Tuple

SIDEREAL_RATE = 1.00273790935       # sidereal hours per solar hour


def lst_hours_of(times: List[datetime]) -> List[float]:
    """Local mean sidereal time (hours, OVRO-LWA) of UTC datetimes."""
    import astropy.units as u
    from astropy.time import Time
    from .. import lst
    t = Time(times, scale="utc")
    return [float(x) for x in t.sidereal_time("mean", longitude=lst.OVRO_LON_DEG * u.deg).hour]


def lst_hour_bounds(t: datetime, lst_hour: int, lst_at: Optional[float] = None) -> Tuple[datetime, datetime]:
    """UTC start and end of the LST hour ``lst_hour`` that contains (or is nearest to) UTC time t.
    lst_at: the LST of t in hours (computed with astropy when not given)."""
    L = lst_hours_of([t])[0] if lst_at is None else float(lst_at)
    dl = (L - int(lst_hour)) % 24.0                     # sidereal hours since the LST hour began
    if dl > 12.0:
        dl -= 24.0
    start = t - timedelta(hours=dl / SIDEREAL_RATE)
    return start, start + timedelta(hours=1.0 / SIDEREAL_RATE)


def interval_bounds(n: int, n_intervals: int = 6) -> List[int]:
    """Hour mode's split of n time-ordered snapshots: interval k = indices [b[k], b[k + 1]), b[k] = floor(k n / N)."""
    return [k * int(n) // int(n_intervals) for k in range(int(n_intervals) + 1)]


@dataclass
class Interval:
    """A 10-min interval to make (or make again): its imaged snapshots in time order (QA-rejected ones included:
    they set the name and DATE-OBS, as in hour mode) and the ones to leave out of the images (``exclude``: the
    causal QA's rejections before the hour is complete, the hour-relative ones after).  final: the membership of
    the complete hour; replaces: an earlier product of this interval exists and is superseded (stems empty: it is
    removed); qa_redo: made again only because its QA exclusions changed (its snapshots did not)."""

    index: int
    stems: List[str]
    final: bool = False
    replaces: bool = False
    exclude: List[str] = field(default_factory=list)
    qa_redo: bool = False


@dataclass
class Hour:
    group: str                     # "05h"
    lst_hour: int
    start: datetime
    end: datetime
    stems: List[str] = field(default_factory=list)       # pushed, time order
    done: Dict[str, bool] = field(default_factory=dict)  # stem -> imaged ok
    t_last: Optional[datetime] = None                    # start time of the newest pushed snapshot
    made: Dict[int, Tuple[str, ...]] = field(default_factory=dict)   # interval -> the stems it was made with
    made_excl: Dict[int, Tuple[str, ...]] = field(default_factory=dict)  # interval -> the stems it left out
    redone: int = 0                                      # intervals made again at the end of the hour
    redone_qa: int = 0                                   # ... of them only because their QA exclusions changed
    rejected: Optional[Set[str]] = None                  # the hour-relative QA's rejections (once complete)
    closed: bool = False           # a later hour started, or the stream ended
    emitted: bool = False
    incomplete: bool = False       # the stream stopped in it on a fatal error (HourBook.stop): no events

    def done_ok(self) -> List[str]:
        return [s for s in self.stems if self.done.get(s)]

    def complete(self) -> bool:
        return self.closed and all(s in self.done for s in self.stems)


class HourBook:
    """Snapshots per LST hour in arrival (time) order; tells when a 10-min interval or an hour has every snapshot
    imaged (``events``).  lst_of: (UTC datetime) -> LST hours, injectable for tests.  cadence_s: the nominal
    snapshot spacing; the spacing used for the prediction is measured from the stream (~10.03 s).

    causal_qa(hour, stems) -> the stems an interval made before the hour is complete leaves out; hour_qa(hour) ->
    the stems the complete hour leaves out (hour mode's rule; asked once per hour).  Both are called from
    ``events`` and default to leaving nothing out."""

    def __init__(self, n_intervals: int = 6, lst_of: Optional[Callable[[datetime], float]] = None,
                 cadence_s: float = 10.0, causal_qa: Optional[Callable[[Hour, List[str]], Set[str]]] = None,
                 hour_qa: Optional[Callable[[Hour], Set[str]]] = None):
        self.n = int(n_intervals)
        self._causal_qa = causal_qa
        self._hour_qa = hour_qa
        self.hours: Dict[str, Hour] = {}
        self.order: List[str] = []
        self.where: Dict[str, str] = {}
        self._lst_of = lst_of or (lambda t: lst_hours_of([t])[0])
        self._nominal = float(cadence_s)
        self._t0: Optional[datetime] = None
        self._t_prev: Optional[datetime] = None
        self._steps = 0

    def cadence(self) -> float:
        """Seconds between frames: the stream's time span over its frame steps (gaps counted in frames)."""
        if not self._steps:
            return self._nominal
        return (self._t_prev - self._t0).total_seconds() / self._steps

    def _clock(self, t: datetime) -> None:
        if self._t0 is None:
            self._t0 = self._t_prev = t
            return
        dt = (t - self._t_prev).total_seconds()
        if dt > 0:
            self._steps += max(1, int(round(dt / self.cadence())))
            self._t_prev = t

    def add(self, stem: str, t: datetime, group: str, lst_hour: int) -> Tuple[Hour, bool]:
        """Register a snapshot (in time order; t its start time).  Returns (hour, first snapshot of a new hour)."""
        new = group not in self.hours
        if new:
            start, end = lst_hour_bounds(t, lst_hour, self._lst_of(t))
            for g in self.order:                          # an earlier hour gets no more input
                self.hours[g].closed = True
            self.hours[group] = Hour(group, int(lst_hour), start, end)
            self.order.append(group)
        self._clock(t)
        h = self.hours[group]
        if stem not in self.where:
            h.stems.append(stem)
            h.t_last = t
            self.where[stem] = group
        return h, new

    def done(self, stem: str, ok: bool) -> None:
        """The snapshot is imaged (ok) or given up (not ok)."""
        self.hours[self.where[stem]].done[stem] = bool(ok)

    def close_all(self) -> None:
        """End of the stream: every hour is closed."""
        for h in self.hours.values():
            h.closed = True

    def stop(self) -> List[Hour]:
        """A fatal stop: every hour not yet emitted is closed and marked emitted and incomplete without events
        (made from part of the hour, its products would carry hour mode's names); returns them, oldest first.
        Mark the snapshots that will never be imaged done(stem, False) first."""
        out = []
        for g in self.order:
            h = self.hours[g]
            if not h.emitted:
                h.closed = h.emitted = h.incomplete = True
                out.append(h)
        return out

    def predicted_n(self, h: Hour) -> int:
        """The hour's snapshot count as hour mode will see it: the ones pushed and not failed, plus the frames
        still to come before the hour ends (none once the hour is closed)."""
        alive = sum(1 for s in h.stems if h.done.get(s, True))
        if h.closed or h.t_last is None:
            return alive
        left = (h.end - h.t_last).total_seconds() / self.cadence()
        return alive + max(0, math.ceil(left) - 1)

    def events(self) -> List[Tuple[str, Hour, Optional[Interval]]]:
        """New ("interval", hour, interval) and ("hour", hour, None) events, oldest first.  An open hour's
        interval is emitted once, when its predicted snapshots are all imaged, with the causal QA's exclusions; a
        complete hour takes its hour-relative QA decision (``Hour.rejected``), first emits every interval whose
        final snapshots or exclusions differ from the ones it was made with, then the hour."""
        out: List[Tuple[str, Hour, Optional[Interval]]] = []
        for g in self.order:
            h = self.hours[g]
            if h.emitted:
                continue
            if h.complete():
                final = h.done_ok()
                h.rejected = set(self._hour_qa(h)) if self._hour_qa is not None else set()
                b = interval_bounds(len(final), self.n)
                for k in range(self.n):
                    mem = tuple(final[b[k]:b[k + 1]])
                    excl = tuple(s for s in mem if s in h.rejected)
                    same_stems = h.made.get(k, ()) == mem
                    if same_stems and h.made_excl.get(k, ()) == excl:
                        continue
                    qa_redo = k in h.made and same_stems
                    if k in h.made:
                        h.redone += 1
                        h.redone_qa += int(qa_redo)
                    out.append(("interval", h, Interval(k, list(mem), final=True, replaces=k in h.made,
                                                        exclude=list(excl), qa_redo=qa_redo)))
                    if mem:
                        h.made[k], h.made_excl[k] = mem, excl
                    else:
                        h.made.pop(k, None)
                        h.made_excl.pop(k, None)
                h.emitted = True
                out.append(("hour", h, None))
                continue
            alive = [s for s in h.stems if h.done.get(s, True)]
            b = interval_bounds(self.predicted_n(h), self.n)
            for k in range(self.n):
                if k in h.made or b[k + 1] <= b[k] or b[k + 1] > len(alive):
                    continue
                mem = alive[b[k]:b[k + 1]]
                if all(s in h.done for s in mem):
                    rej = set(self._causal_qa(h, list(mem))) if self._causal_qa is not None else set()
                    excl = [s for s in mem if s in rej]
                    h.made[k], h.made_excl[k] = tuple(mem), tuple(excl)
                    out.append(("interval", h, Interval(k, list(mem), exclude=excl)))
        return out

    def forget(self, group: str) -> None:
        """Drop an emitted hour's bookkeeping."""
        h = self.hours.pop(group, None)
        if h is not None:
            self.order.remove(group)
            for s in h.stems:
                self.where.pop(s, None)


def mid_time(times: List[datetime]) -> str:
    """YYYYMMDD_HHMMSS of the middle of a set of snapshot centre times (hour_lst.place_products' naming)."""
    a, b = min(times), max(times)
    return (a + (b - a) / 2).strftime("%Y%m%d_%H%M%S")
