"""Per-subband measurement sets (replaces CASA `concat` + fix_ms_field_id + chgcentre).

Production concatenates all 10-s files of all subbands into one MS, sets FIELD_ID = 0 and
rotates it to the zenith at the observation midpoint with chgcentre.  Every later step works per
SPW (AOFlagger per baseline and band, the bandpass solve per SPW, applycal per SPW), so the fast
pipeline builds one MS per subband instead (the subband's 10-s files in time order, FIELD_ID = 0)
and rotates each with the same production function (pipeline_utils.set_phase_center, i.e. the
same chgcentre binary and RA/Dec strings).  chgcentre rephases each row with its stored w, so a
per-subband MS gives the same DATA/UVW as the concatenated one.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from collections import defaultdict
from typing import Dict, List, Sequence

import numpy as np

from . import solvedata

log = logging.getLogger(__name__)
_NAME = re.compile(r"(\d{8})_(\d{6})_(\d+)MHz(?:|_averaged)\.ms$")


def group_by_subband(ms_files: Sequence[str]) -> Dict[str, List[str]]:
    """{'18MHz': [time-sorted files], ...} in frequency order (the SPW order of CASA concat)."""
    groups: Dict[str, List[str]] = defaultdict(list)
    for f in ms_files:
        m = _NAME.search(os.path.basename(f.rstrip("/")))
        if m:
            groups[f"{m.group(3)}MHz"].append(f)
    return {k: sorted(groups[k]) for k in sorted(groups, key=lambda s: int(s[:-3]))}


def build_subband_ms(files: Sequence[str], out_ms: str) -> int:
    """Concatenate the rows of `files` (in order) into a new MS `out_ms`; FIELD_ID = 0.

    TaQL table concatenation; the subtables (FIELD, SPECTRAL_WINDOW, ...) are those of files[0].
    Returns the number of rows."""
    from casacore.tables import table, taql
    if os.path.exists(out_ms):
        shutil.rmtree(out_ms)
    srcs = ",".join(f"'{f}'" for f in files)
    taql(f"SELECT * FROM [{srcs}] GIVING '{out_ms}' AS PLAIN").close()
    t = table(out_ms, readonly=False, ack=False)
    t.putcol("FIELD_ID", np.zeros(t.nrows(), dtype=np.int32))
    n = t.nrows()
    t.close()
    return n


def subband_metadata(ms: str) -> Dict[str, np.ndarray]:
    """Channel frequencies and unique times of one MS."""
    from casacore.tables import table
    s = table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False)
    freqs = s.getcol("CHAN_FREQ")[0]
    ref_freq = float(s.getcol("REF_FREQUENCY")[0])
    s.close()
    t = table(ms, ack=False)
    times = np.unique(t.getcol("TIME"))
    t.close()
    return {"freqs": freqs, "ref_freq": ref_freq, "times": times}


def read_visibilities(ms: str) -> Dict[str, np.ndarray]:
    """Columns needed by the solve, plus the phase centre (after chgcentre)."""
    from casacore.tables import table
    t = table(ms, ack=False)
    out = {c.lower(): t.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "TIME", "TIME_CENTROID", "UVW", "FLAG",
                                         "WEIGHT", "DATA")}
    t.close()
    out.update(subband_metadata(ms))
    f = table(os.path.join(ms, "FIELD"), ack=False)
    out["phase_dir"] = f.getcol("PHASE_DIR")[0, 0]
    f.close()
    a = table(os.path.join(ms, "ANTENNA"), ack=False)
    out["ant_xyz"] = a.getcol("POSITION")
    a.close()
    return out


def read_phase_centre(ms: str) -> np.ndarray:
    """(ra, dec) [rad] of FIELD 0 PHASE_DIR."""
    from casacore.tables import table
    f = table(os.path.join(ms, "FIELD"), ack=False)
    out = f.getcol("PHASE_DIR")[0, 0]
    f.close()
    return out


def read_antenna_positions(ms: str) -> np.ndarray:
    """ANTENNA POSITION (nant, 3) [m, ITRF]."""
    from casacore.tables import table
    a = table(os.path.join(ms, "ANTENNA"), ack=False)
    out = a.getcol("POSITION")
    a.close()
    return out


SOLVE_INPUT_ARRAYS = ("vis", "w", "uvw", "antenna1", "antenna2", "time", "time_centroid")


def export_solve_inputs(ms: str, out_dir: str) -> str:
    """Write the bandpass solve inputs of a subband MS as .npy files (cross-correlations, XX/YY).

    vis (complex64) and the solve weights w (float32: WEIGHT, 0 where flagged) are stored channel-major,
    (nchan, nrow, 2), the layout the GPU solver uses; flagged visibilities are zeroed.

    Done by the preparation worker right after flagging, so the solver (another process, possibly on
    the GPU) memory-maps them instead of reading the MS again.  Returns out_dir."""
    import json
    from casacore.tables import table
    os.makedirs(out_dir, exist_ok=True)
    t = table(ms, ack=False)
    a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
    rows = np.nonzero(a1 != a2)[0]
    nchan = t.getcell("FLAG", 0).shape[0]
    hands = ([0, 0], [nchan - 1, 3], [1, 3])          # XX and YY only (correlation stride 3)
    flag = t.getcolslice("FLAG", *hands)[rows].transpose(1, 0, 2)
    weight = t.getcol("WEIGHT")[rows][:, (0, 3)].astype(np.float32)
    w = np.where(flag, np.float32(0), weight[None, :, :]).astype(np.float32)
    vis = t.getcolslice("DATA", *hands)[rows].transpose(1, 0, 2)
    arrays = {
        "vis": np.where(w > 0, vis, 0).astype(np.complex64),
        "w": w,
        "uvw": t.getcol("UVW")[rows],
        "antenna1": a1[rows].astype(np.int64),
        "antenna2": a2[rows].astype(np.int64),
        "time": t.getcol("TIME")[rows],
        "time_centroid": t.getcol("TIME_CENTROID")[rows],
    }
    t.close()
    for k, v in arrays.items():
        np.save(os.path.join(out_dir, f"{k}.npy"), np.ascontiguousarray(v))
    meta = subband_metadata(ms)
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"freqs": meta["freqs"].tolist(), "ref_freq": meta["ref_freq"],
                   "phase_dir": read_phase_centre(ms).tolist(),
                   "solution_time": solvedata.solution_time(arrays["w"], arrays["time"], arrays["time_centroid"])}, f)
    return out_dir


def load_solve_inputs(in_dir: str) -> Dict[str, np.ndarray]:
    """Memory-mapped arrays written by export_solve_inputs plus freqs, ref_freq, phase_dir."""
    import json
    out = {k: np.load(os.path.join(in_dir, f"{k}.npy"), mmap_mode="r") for k in SOLVE_INPUT_ARRAYS}
    with open(os.path.join(in_dir, "meta.json")) as f:
        meta = json.load(f)
    out["freqs"] = np.asarray(meta["freqs"])
    out["ref_freq"] = float(meta["ref_freq"])
    out["phase_dir"] = np.asarray(meta["phase_dir"])
    out["solution_time"] = float(meta["solution_time"])
    return out


def rows_per_file(ms: str) -> int:
    """Number of rows of one input MS (one integration of one subband)."""
    from casacore.tables import table
    t = table(ms, ack=False)
    n = t.nrows()
    t.close()
    return n
