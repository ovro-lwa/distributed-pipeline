"""Camera-mode metrics: per-snapshot latency, time per stage, GPU memory high-water, band-hour summaries.

Every snapshot gets wall-clock marks (time.time()) as it moves through the worker:

  arrival   the source released it (replay: its paced release time)
  prepped   staged + calibrated + averaged into a slot
  peeled    the zest daemon returned it
  pushed    the streaming flagger has it (engine camera_push)
  decided   its flags are final (the push / flush reply that decided it)
  imaged    the engine wrote its CLEAN I + pilot V and its record
  archived  the FITS are fpacked and in place (snapshots_clean / snapshots), the frame rendered

``latency`` is archived - arrival.  Stage times are the engine's / daemon's synchronised wall times of
GPU-bound steps (peel, flagger window / timestep / persistence / lane, snapshot imaging, products, two-stage
flagging), i.e. GPU-busy seconds of this band's processes.  Memory high-water: the device memory in use
(cudaMemGetInfo, every process on the GPU) and the engines' CuPy pools, sampled by each engine every 0.25 s and
before it releases memory (``MemWatch``); every camera reply carries the peaks since the previous one.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

MARKS = ("arrival", "prepped", "peeled", "pushed", "decided", "imaged", "archived")


def _pct(values: List[float]) -> Dict[str, Optional[float]]:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return dict(n=0, median=None, p90=None, max=None, mean=None)
    return dict(n=int(v.size), median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()),
                mean=float(v.mean()))


class Metrics:
    """Thread-safe collector for one camera run (all hours); ``hour_summary`` cuts out one band-hour."""

    def __init__(self):
        self._lock = threading.Lock()
        self.snaps: Dict[str, Dict[str, Any]] = {}          # stem -> marks + group
        self.stage: Dict[str, Dict[str, float]] = {}        # group -> stage -> seconds
        self.mem: Dict[str, float] = {}                     # high-water marks (GB)
        self.events: Dict[str, Dict[str, Any]] = {}         # group -> extra (two-stage, products)
        self.waits: Dict[str, Dict[str, List[float]]] = {}  # group -> kind -> real-time products queue waits (s)
        self.wait_max: Dict[str, float] = {}                # kind -> the longest wait of the run (s)
        self.t0 = time.time()

    def mark(self, stem: str, name: str, t: Optional[float] = None, group: Optional[str] = None) -> None:
        if name not in MARKS:
            raise ValueError(f"unknown mark {name!r}")
        with self._lock:
            d = self.snaps.setdefault(stem, {})
            d[name] = time.time() if t is None else float(t)
            if group is not None:
                d["group"] = group

    def add_stage(self, group: str, stage: str, seconds: float) -> None:
        with self._lock:
            g = self.stage.setdefault(group, {})
            g[stage] = g.get(stage, 0.0) + float(seconds)

    def add_stages(self, group: str, timings: Dict[str, float], prefix: str = "") -> None:
        for k, v in (timings or {}).items():
            if isinstance(v, (int, float)):
                self.add_stage(group, prefix + k, float(v))

    def add_wait(self, group: str, kind: str, seconds: float) -> None:
        """A real-time products request (kind: interval / hour) waited this long in the products queue."""
        with self._lock:
            self.waits.setdefault(group, {}).setdefault(kind, []).append(float(seconds))
            self.wait_max[kind] = max(self.wait_max.get(kind, 0.0), float(seconds))

    def memory(self, **gb: Optional[float]) -> None:
        """High-water marks, e.g. memory(device_used_GB=..., stream_pool_GB=...)."""
        with self._lock:
            for k, v in gb.items():
                if v is not None:
                    self.mem[k] = max(self.mem.get(k, 0.0), float(v))

    def event(self, group: str, key: str, value: Any) -> None:
        with self._lock:
            self.events.setdefault(group, {})[key] = value

    def latencies(self, stems: List[str]) -> Dict[str, Dict[str, Optional[float]]]:
        """Per step (from the previous mark) and end to end, over the given snapshots."""
        with self._lock:
            rows = [dict(self.snaps.get(s, {})) for s in stems]
        out: Dict[str, Dict[str, Optional[float]]] = {}
        for a, b in zip(MARKS[:-1], MARKS[1:]):
            out[f"{a}->{b}"] = _pct([r[b] - r[a] for r in rows if a in r and b in r])
        out["arrival->decided"] = _pct([r["decided"] - r["arrival"] for r in rows if "decided" in r and "arrival" in r])
        out["arrival->imaged"] = _pct([r["imaged"] - r["arrival"] for r in rows if "imaged" in r and "arrival" in r])
        out["latency"] = _pct([r["archived"] - r["arrival"] for r in rows if "archived" in r and "arrival" in r])
        return out

    def hour_summary(self, group: str, stems: List[str], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            stage = dict(self.stage.get(group, {}))
            mem = dict(self.mem)
            ev = dict(self.events.get(group, {}))
            waits = {k: list(v) for k, v in self.waits.get(group, {}).items()}
        lat = self.latencies(stems)
        s = dict(group=group, n_snapshots=len(stems), latency_s=lat, stage_s=stage,
                 products_wait_s={k: _pct(v) for k, v in waits.items()},
                 gpu_s_total=float(sum(v for k, v in stage.items() if k.startswith("gpu:"))),
                 memory_high_water_GB=mem, events=ev, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if extra:
            s.update(extra)
        return s

    def forget(self, stems: List[str], group: Optional[str] = None) -> None:
        """Drop finished snapshots (and a finished band-hour's stage times, so the same LST hour a sidereal day
        later starts from zero)."""
        with self._lock:
            for st in stems:
                self.snaps.pop(st, None)
            if group is not None:
                self.stage.pop(group, None)
                self.events.pop(group, None)
                self.waits.pop(group, None)


class MemWatch:
    """High-water marks of a memory reading (``info()`` -> {name: GB}), sampled every ``period_s`` in a daemon
    thread and on ``sample()``; ``take()`` returns the peaks since the previous take.  A reading that fails is
    skipped (e.g. no GPU)."""

    def __init__(self, info: Callable[[], Dict[str, float]], period_s: float = 0.25):
        self.info, self.period = info, float(period_s)
        self._peak: Dict[str, float] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "MemWatch":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="mem-watch", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.period):
            self.sample()

    def sample(self) -> None:
        try:
            d = self.info() or {}
        except Exception:                                  # noqa: BLE001 (a failed reading is no high-water)
            return
        with self._lock:
            for k, v in d.items():
                if isinstance(v, (int, float)) and v == v:
                    self._peak[k] = max(self._peak.get(k, float("-inf")), float(v))

    def take(self) -> Dict[str, float]:
        self.sample()
        with self._lock:
            p, self._peak = self._peak, {}
        return p

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


def high_water(r: Dict[str, Any], key: str) -> Optional[float]:
    """The larger of an engine reply's current ``mem`` value and its ``mem_peak`` since the previous reply."""
    vals = [d.get(key) for d in (r.get("mem") or {}, r.get("mem_peak") or {})]
    vals = [float(v) for v in vals if isinstance(v, (int, float))]
    return max(vals) if vals else None


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)
