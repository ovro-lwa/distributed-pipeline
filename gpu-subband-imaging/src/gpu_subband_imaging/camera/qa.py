"""Pilot V QA and movie colour scale for camera mode.

Hour mode (hour_lst.write_qa) rejects a snapshot whose pilot V rms (std in the central 1024 x 1024 box) is
above median + 3 MAD-std or below 0.5 x median, with the median and MAD-std over the whole band-hour, and its
movie frames take vmax = rms_scale x the frame's own robust rms (movie.adaptive_i).  Camera mode decides twice:

- causal, as each snapshot is archived: ``TrailingQA`` applies the same rule with the median and MAD-std over the
  trailing ``window`` values (this snapshot's included, across hour boundaries).  The snapshot archive, the movie,
  the real-time QA and the 10-min intervals made before the hour ends use it;
- hour-relative, when the band-hour is complete: ``hour_reject`` is hour mode's rule and code path
  (hour_lst.qa_reject on the hour's rows in time order).  The 1-h products, and every 10-min interval whose
  exclusions differ under it (made again), use it, so the final products leave out hour mode's snapshots.

``TrailingScale`` uses rms_scale x the median frame rms of the trailing ``window`` frames (``frame`` mode: hour
mode's per-frame value).  Both causal steps need the snapshots in time order; ``Sequencer`` releases results in
stream order when the images finish out of order.
"""
from __future__ import annotations

import csv
import json
import logging
import math
import threading
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Generic, List, Optional, Tuple, TypeVar

import numpy as np

log = logging.getLogger("gsi.camera")
T = TypeVar("T")


class Sequencer(Generic[T]):
    """Releases items in index order: put(i, x) returns the run of items from the next expected index on that is
    now complete; skip(i) marks an index that will never come (a snapshot given up).  emit(i, x), when given, is
    called for every released item in order while the lock is held (e.g. a submit to a one-thread executor), so
    releases from different threads keep their order; an exception from emit is logged and the next index is
    released anyway (the caller's emit handles its own failures).  Every index must be put or skipped exactly
    once, or the ones after it wait forever.  Thread-safe."""

    def __init__(self, start: int = 0, emit=None):
        self._next = int(start)
        self._held: Dict[int, Optional[T]] = {}
        self._lock = threading.Lock()
        self._emit = emit

    def put(self, i: int, item: T) -> List[Tuple[int, T]]:
        with self._lock:
            self._held[int(i)] = item
            return self._drain()

    def skip(self, i: int) -> List[Tuple[int, T]]:
        with self._lock:
            self._held[int(i)] = None
            return self._drain()

    def _drain(self) -> List[Tuple[int, T]]:
        out = []
        while self._next in self._held:
            x = self._held.pop(self._next)
            if x is not None:
                out.append((self._next, x))
                if self._emit is not None:
                    try:
                        self._emit(self._next, x)
                    except Exception as e:               # noqa: BLE001 (later items must still come)
                        log.error("sequencer: emit of %d failed: %s", self._next, e)
            self._next += 1
        return out

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._held)


def mad_std(values) -> float:
    """astropy.stats.mad_std(ignore_nan=True), the estimator hour mode uses."""
    from astropy.stats import mad_std as _mad_std
    return float(_mad_std(np.asarray(values, dtype=float), ignore_nan=True))


class TrailingQA:
    """The orca pilot V rule over a trailing reference: rejected when rms > med + 3 sd or rms < 0.5 med, med and
    sd (MAD-std) over the last ``window`` rms values up to and including this one; no rejection while fewer than
    ``min_history`` values are known.  Call ``decide`` in time order."""

    def __init__(self, window: int = 360, min_history: int = 30):
        if window < 1 or min_history < 1 or min_history > window:
            raise ValueError(f"need 1 <= min_history <= window, got {min_history}, {window}")
        self.window, self.min_history = int(window), int(min_history)
        self.values: Deque[float] = deque(maxlen=self.window)

    def decide(self, rms: float) -> Dict[str, Any]:
        self.values.append(float(rms))
        n = len(self.values)
        if n < self.min_history:
            return dict(rejected=False, n_ref=n, median=None, mad_std=None, reason="history")
        r = np.asarray(self.values, dtype=float)
        med = float(np.nanmedian(r))
        sd = mad_std(r)
        x = float(rms)
        bad = bool(x > med + 3.0 * sd or x < 0.5 * med)
        reason = "high" if x > med + 3.0 * sd else ("low" if x < 0.5 * med else "")
        return dict(rejected=bad, n_ref=n, median=med, mad_std=sd, reason=reason)


class TrailingScale:
    """Movie vmax: rms_scale x median of the frame rms of the last ``window`` frames (this one included), at
    least 1 (as movie.band_vmax); ``mode="frame"`` is hour mode's per-frame vmax."""

    def __init__(self, rms_scale: float, window: int = 60, mode: str = "trailing"):
        if mode not in ("trailing", "frame"):
            raise ValueError(f"movie scale mode must be trailing or frame, not {mode!r}")
        self.k, self.mode = float(rms_scale), mode
        self.values: Deque[float] = deque(maxlen=max(1, int(window)))

    def vmax(self, frame_rms: float) -> float:
        self.values.append(float(frame_rms))
        if self.mode == "frame":
            return max(1.0, self.k * float(frame_rms))
        return max(1.0, self.k * float(np.nanmedian(np.asarray(self.values, dtype=float))))


def frame_rms(fits_i: str, max_px: int, horizon_mask: bool, horizon_radius_fraction: float) -> float:
    """The robust rms movie.band_vmax takes from one frame (downsampled CLEAN I)."""
    from ..stages import movie
    img = movie._downsample(movie._load2d(fits_i), max_px)
    if horizon_mask:
        return movie._finite_rms(movie._horizon_mask(img, horizon_radius_fraction))
    return movie.robust_rms(img)


def hour_reject(rows: List[Dict[str, Any]]) -> Tuple[set, Optional[float], Optional[float]]:
    """Hour mode's pilot V decision on a complete band-hour: hour_lst.qa_reject (the rule hour_lst.write_qa
    applies) on the rows' rms in time order.  Returns (rejected timestamps, median, MAD-std); no rows: nothing."""
    from ..hour_lst import qa_reject
    if not rows:
        return set(), None, None
    rows = sorted(rows, key=lambda r: r["ts"])
    bad, med, sd = qa_reject([r["rms"] for r in rows])
    return {rows[i]["ts"] for i in bad}, med, sd


def write_camera_qa(qa_dir: Path, band: int, rows: List[Dict[str, Any]],
                    hour: Optional[Tuple[set, Optional[float], Optional[float]]] = None) -> Tuple[set, Dict[str, Any]]:
    """The main-pipeline QA files of a band-hour (QA/snapshot_qa_<band>MHz.csv, pilot_qa_rejected.txt, the plot)
    in hour mode's format (hour_lst.write_qa's columns and header, byte for byte on the same rows) with hour
    mode's hour-relative decisions (``hour``: hour_reject(rows), computed when not given), plus the camera-only
    QA/camera_qa.jsonl (per snapshot: the trailing reference, the causal decision ``rejected`` =
    row["camera_qa"]["rejected"], and ``rejected_hour``).  Returns (rejected timestamps of the hour rule,
    summary)."""
    from .. import lst
    from ..hour_lst import _plot_qa
    if not rows:
        return set(), {"n": 0, "rule": "hour"}
    qa_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r["ts"])
    bad_ts, med, sd = hour if hour is not None else hour_reject(rows)
    bad = [i for i, r in enumerate(rows) if r["ts"] in bad_ts]
    bad_set = set(bad)
    causal = {i for i, r in enumerate(rows) if (r.get("camera_qa") or {}).get("rejected")}
    with open(qa_dir / f"snapshot_qa_{band}MHz.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["snapshot_index", "scan_number", "timestamp_utc", "rms_jy_per_beam",
                                           "peak_jy_per_beam", "flagged", "filename"])
        w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({"snapshot_index": i, "scan_number": i + 1,
                        "timestamp_utc": lst.frame_time(r["ts"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "rms_jy_per_beam": r["rms"], "peak_jy_per_beam": r["peak"],
                        "flagged": "true" if i in bad_set else "false", "filename": r["file"]})
    with open(qa_dir / "pilot_qa_rejected.txt", "w") as fh:
        fh.write(f"# pilot V snapshot QA rejections (analyze_snapshot_quality): {len(bad)}/{len(rows)}; "
                 "snapshot_index scan_number timestamp_utc rms filename\n")
        for i in bad:
            r = rows[i]
            fh.write(f"{i} {i + 1} {lst.frame_time(r['ts']).strftime('%Y-%m-%dT%H:%M:%SZ')} {r['rms']} {r['file']}\n")
    with open(qa_dir / "camera_qa.jsonl", "w") as fh:
        for i, r in enumerate(rows):
            d = dict(ts=r["ts"], stamp=r.get("stamp"), rms=r["rms"], **(r.get("camera_qa") or {}))
            d["rejected_hour"] = i in bad_set
            fh.write(json.dumps(d) + "\n")
    meds = [(r.get("camera_qa") or {}).get("median") for r in rows]
    meds = [m for m in meds if m is not None and not math.isnan(m)]
    sds = [(r.get("camera_qa") or {}).get("mad_std") for r in rows]
    sds = [s for s in sds if s is not None and not math.isnan(s)]
    try:
        _plot_qa(qa_dir / f"snapshot_qa_{band}MHz.png", band, rows, bad_set, med, sd)
    except Exception:                                    # the plot is optional
        pass
    return {rows[i]["ts"] for i in bad}, {
        "n": len(rows), "rejected": len(bad), "median_rms": med, "mad_std_rms": sd, "rule": "hour",
        "rejected_causal": len(causal), "causal_only": len(causal - bad_set), "hour_only": len(bad_set - causal),
        "median_rms_trailing_reference": float(np.median(meds)) if meds else float("nan"),
        "mad_std_rms_trailing_reference": float(np.median(sds)) if sds else float("nan")}
