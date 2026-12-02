"""In-memory per-subband visibility data shared between pipeline steps and processes.

A SubbandData is stored as one directory of .npy files plus meta.json, normally on a RAM disk
(/dev/shm), so another process (the GPU imager, the GPU solver) maps it without copying or
re-reading a measurement set.  Row order is the subband MS row order (integrations in time order).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

ARRAYS = ("vis", "flag", "weight", "uvw", "antenna1", "antenna2", "time")


def _maps_file(arr: np.ndarray, path: str) -> bool:
    """True if `arr` is the whole writable memory map of the .npy file `path` (not a part or a copy of it)."""
    if not isinstance(arr, np.memmap) or getattr(arr, "filename", None) is None or arr.mode not in ("r+", "w+"):
        return False
    if not os.path.exists(path) or not os.path.samefile(arr.filename, path):
        return False
    on_disk = np.load(path, mmap_mode="r")
    return (on_disk.shape == arr.shape and on_disk.dtype == arr.dtype and arr.flags.c_contiguous
            and arr.offset == on_disk.offset)


@dataclass
class SubbandData:
    """Visibilities of one subband (one SPW) for all integrations.

    vis (nrow, nchan, ncorr) complex64, correlations XX XY YX YY; flag (nrow, nchan, ncorr) bool;
    weight (nrow, ncorr) float32; uvw (nrow, 3) float64 [m] (J2000, MS convention);
    antenna1/antenna2 (nrow,) int32; time (nrow,) float64 [MJD s, integration start];
    freqs (nchan,) [Hz]; phase_centre (ra, dec) [rad, J2000]; spw_id: index in the full band;
    calibrated: True when vis holds bandpass-corrected data.
    """
    vis: np.ndarray
    flag: np.ndarray
    weight: np.ndarray
    uvw: np.ndarray
    antenna1: np.ndarray
    antenna2: np.ndarray
    time: np.ndarray
    freqs: np.ndarray
    phase_centre: Tuple[float, float]
    spw_id: int
    name: str
    calibrated: bool = False
    extra: Dict = field(default_factory=dict)

    def save(self, path: str) -> str:
        """Write to directory `path` (created); returns path.  Arrays that are already memory maps of their
        file in `path` are flushed instead of written again."""
        os.makedirs(path, exist_ok=True)
        for k in ARRAYS:
            target = os.path.join(path, f"{k}.npy")
            arr = getattr(self, k)
            if _maps_file(arr, target):        # already that file (prepare.read_raw_subband): flush, don't rewrite
                arr.flush()
                continue
            np.save(target, np.ascontiguousarray(arr))
        meta = {"freqs": np.asarray(self.freqs).tolist(), "phase_centre": [float(x) for x in self.phase_centre],
                "spw_id": int(self.spw_id), "name": self.name, "calibrated": bool(self.calibrated),
                "extra": self.extra}
        with open(os.path.join(path, "meta.json"), "w") as f:
            json.dump(meta, f)
        return path

    @classmethod
    def load(cls, path: str, mmap: bool = True) -> "SubbandData":
        """Read a directory written by save (arrays memory-mapped by default)."""
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        arrays = {k: np.load(os.path.join(path, f"{k}.npy"), mmap_mode="r" if mmap else None) for k in ARRAYS}
        return cls(freqs=np.asarray(meta["freqs"]), phase_centre=tuple(meta["phase_centre"]),
                   spw_id=meta["spw_id"], name=meta["name"], calibrated=meta["calibrated"],
                   extra=meta.get("extra", {}), **arrays)

    @classmethod
    def from_columns(cls, cols: Dict[str, np.ndarray], spw_id: int, name: str) -> "SubbandData":
        """From prepare.read_subband output (keys data, flag, weight, uvw, antenna1, antenna2, time,
        freqs, phase_dir); arrays are referenced, not copied."""
        return cls(vis=cols["data"], flag=cols["flag"], weight=cols["weight"], uvw=cols["uvw"],
                   antenna1=cols["antenna1"], antenna2=cols["antenna2"], time=cols["time"],
                   freqs=np.asarray(cols["freqs"]), phase_centre=tuple(float(x) for x in cols["phase_dir"]),
                   spw_id=spw_id, name=name)

    @classmethod
    def from_ms(cls, ms: str, spw_id: int, data_column: str = "DATA") -> "SubbandData":
        """Read a single-SPW measurement set."""
        from casacore.tables import table
        t = table(ms, ack=False)
        cols = {k: t.getcol(c) for k, c in (("vis", data_column), ("flag", "FLAG"), ("weight", "WEIGHT"),
                                             ("uvw", "UVW"), ("antenna1", "ANTENNA1"),
                                             ("antenna2", "ANTENNA2"), ("time", "TIME"))}
        t.close()
        s = table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False)
        freqs = s.getcol("CHAN_FREQ")[0]
        s.close()
        f = table(os.path.join(ms, "FIELD"), ack=False)
        ra, dec = f.getcol("PHASE_DIR")[0, 0]
        f.close()
        return cls(freqs=freqs, phase_centre=(float(ra), float(dec)), spw_id=spw_id,
                   name=os.path.basename(ms.rstrip("/")), **cols)
