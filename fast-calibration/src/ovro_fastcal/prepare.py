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

    Same rows and subtables as the TaQL concatenation ``SELECT * FROM [files] GIVING out AS PLAIN``
    (rows in file order, the subtables of files[0]), ~10x faster: files[0] is copied as a directory and
    the other files' rows are appended with whole-column reads and writes.  Returns the number of rows."""
    from casacore.tables import table
    if os.path.exists(out_ms):
        shutil.rmtree(out_ms)
    shutil.copytree(files[0], out_ms)
    t = table(out_ms, readonly=False, ack=False)
    try:
        row = t.nrows()
        srcs = [table(f, ack=False) for f in files[1:]]
        t.addrows(sum(src.nrows() for src in srcs))
        for src in srcs:
            n = src.nrows()
            for col in t.colnames():
                if n and src.iscelldefined(col, 0):          # columns without values stay undefined
                    t.putcol(col, src.getcol(col), startrow=row, nrow=n)
            row += n
            src.close()
        t.putcol("FIELD_ID", np.zeros(t.nrows(), dtype=np.int32))
        return t.nrows()
    finally:
        t.close()


def build_subband_ms_taql(files: Sequence[str], out_ms: str) -> int:
    """build_subband_ms with TaQL (reference implementation; slower)."""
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
                                         "WEIGHT", "SIGMA", "DATA")}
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


SOLVE_INPUT_ARRAYS = ("vis", "w", "uvw", "antenna1", "antenna2", "time", "time_centroid", "wmed_cross",
                      "row_flagged")
SUBBAND_COLUMNS = ("DATA", "FLAG", "FLAG_ROW", "WEIGHT", "SIGMA", "UVW", "ANTENNA1", "ANTENNA2", "TIME",
                   "TIME_CENTROID")


def read_subband(ms: str) -> Dict[str, np.ndarray]:
    """The main-table columns the later steps use (lower-case keys), plus freqs, ref_freq and phase_dir.

    The preparation worker reads the flagged subband MS once with this; the solve inputs, the
    pre-applycal flag backup and the subband data for applycal and imaging are derived from it."""
    from casacore.tables import table
    t = table(ms, ack=False)
    out = {c.lower(): t.getcol(c) for c in SUBBAND_COLUMNS}
    t.close()
    out.update(subband_metadata(ms))
    out["phase_dir"] = read_phase_centre(ms)
    return out


def write_solve_inputs(cols: Dict[str, np.ndarray], out_dir: str) -> str:
    """Write the bandpass solve inputs of one subband (columns from read_subband) as .npy files.

    Cross-correlations, XX/YY only.  vis (complex64) and the solve weights w (float32: 1/SIGMA^2 as CASA's
    calibrating layer sets them (solvedata.weights_from_sigma), 0 where flagged) are stored channel-major, (nchan, nrow, 2), the layout the GPU solver uses; flagged
    visibilities are zeroed.  For the solution time (solvedata.averaged_time_centroid) also the
    channel-median weights of XY and YX (wmed_cross, (nrow, 2)) and whether a row is completely flagged
    (row_flagged).  The solver (another process, possibly on the GPU) memory-maps them instead of
    reading the MS again.  Returns out_dir."""
    import json
    from .cpu_kernels import solve_layout
    os.makedirs(out_dir, exist_ok=True)
    a1, a2 = cols["antenna1"], cols["antenna2"]
    rows = np.nonzero(a1 != a2)[0]
    nchan = cols["data"].shape[1]
    weight = solvedata.weights_from_sigma(cols["sigma"])
    vis = np.empty((nchan, rows.size, 2), np.complex64)
    w = np.empty((nchan, rows.size, 2), np.float32)
    nok_cross = np.empty((rows.size, 2), np.int64)
    row_flagged = np.empty(rows.size, bool)
    solve_layout(cols["data"], cols["flag"], weight, rows, vis, w, nok_cross, row_flagged)
    wmed_cross = np.stack([solvedata.constant_median(weight[rows, 1 + h], nok_cross[:, h], nchan) for h in range(2)],
                          axis=1)
    arrays = {
        "vis": vis,
        "w": w,
        "uvw": cols["uvw"][rows],
        "antenna1": a1[rows].astype(np.int64),
        "antenna2": a2[rows].astype(np.int64),
        "time": cols["time"][rows],
        "time_centroid": cols["time_centroid"][rows],
        "wmed_cross": wmed_cross,
        "row_flagged": row_flagged,
    }
    for k, v in arrays.items():
        np.save(os.path.join(out_dir, f"{k}.npy"), np.ascontiguousarray(v))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({"freqs": np.asarray(cols["freqs"]).tolist(), "ref_freq": float(cols["ref_freq"]),
                   "phase_dir": np.asarray(cols["phase_dir"]).tolist()}, f)
    return out_dir


def export_solve_inputs(ms: str, out_dir: str) -> str:
    """write_solve_inputs for a subband MS on disk; returns out_dir."""
    return write_solve_inputs(read_subband(ms), out_dir)


def load_solve_inputs(in_dir: str) -> Dict[str, np.ndarray]:
    """Memory-mapped arrays written by export_solve_inputs plus freqs, ref_freq, phase_dir."""
    import json
    out = {k: np.load(os.path.join(in_dir, f"{k}.npy"), mmap_mode="r") for k in SOLVE_INPUT_ARRAYS}
    with open(os.path.join(in_dir, "meta.json")) as f:
        meta = json.load(f)
    out["freqs"] = np.asarray(meta["freqs"])
    out["ref_freq"] = float(meta["ref_freq"])
    out["phase_dir"] = np.asarray(meta["phase_dir"])
    return out


def rows_per_file(ms: str) -> int:
    """Number of rows of one input MS (one integration of one subband)."""
    from casacore.tables import table
    t = table(ms, ack=False)
    n = t.nrows()
    t.close()
    return n
