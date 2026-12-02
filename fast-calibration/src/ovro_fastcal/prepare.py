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
from typing import Dict, List, Optional, Sequence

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


DIRECT_EXTRA_ARRAYS = ("flag_row", "sigma", "time_centroid")   # saved next to a SubbandData by the direct preparation


def read_visibilities(ms: str, data_dir: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Columns needed by the solve, plus the phase centre (after chgcentre).

    With `data_dir` and a subband MS that holds only part of the rows (direct preparation), the rows come
    from the uncalibrated SubbandData directory and its extra arrays instead."""
    from casacore.tables import table
    if data_dir and os.path.exists(os.path.join(data_dir, "sigma.npy")):
        with table(ms, ack=False) as t:
            partial = t.nrows() < np.load(os.path.join(data_dir, "time.npy"), mmap_mode="r").shape[0]
        if partial:
            d = {k: np.load(os.path.join(data_dir, f"{k}.npy")) for k in
                 ("vis", "flag", "weight", "uvw", "antenna1", "antenna2", "time") + DIRECT_EXTRA_ARRAYS}
            d["data"] = d.pop("vis")
            del d["flag_row"]
            d.update(subband_metadata(ms))
            d["times"] = np.unique(d["time"])
            d["phase_dir"] = read_phase_centre(ms)
            d["ant_xyz"] = read_antenna_positions(ms)
            return d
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


def read_telescope_name(ms: str) -> str:
    """OBSERVATION TELESCOPE_NAME of the first row ('' if none)."""
    from casacore.tables import table
    with table(os.path.join(ms, "OBSERVATION"), ack=False) as o:
        names = o.getcol("TELESCOPE_NAME")
    return str(names[0]) if len(names) else ""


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


class SolveInputWriter:
    """write_solve_inputs in two passes, so that the larger one overlaps the flagging.

    write_data() lays out the visibilities and weights (which the flags do not change) directly in the
    memory-mapped .npy files of `out_dir`; finish(flag) applies the final flags (zeros where XX / YY are
    flagged, the XY / YX counts, fully flagged rows) and writes the small arrays and meta.json.  The result
    equals write_solve_inputs(cols with those flags, out_dir).  Both passes release the GIL."""

    def __init__(self, cols: Dict[str, np.ndarray], out_dir: str):
        self.cols, self.out_dir = cols, out_dir
        self.rows = np.nonzero(cols["antenna1"] != cols["antenna2"])[0]
        self.weight = solvedata.weights_from_sigma(cols["sigma"])
        self.vis = self.w = None

    def write_data(self) -> None:
        from .cpu_kernels import solve_layout_data
        os.makedirs(self.out_dir, exist_ok=True)
        nchan = self.cols["data"].shape[1]
        shape = (nchan, self.rows.size, 2)
        self.vis = np.lib.format.open_memmap(os.path.join(self.out_dir, "vis.npy"), "w+", np.complex64, shape)
        self.w = np.lib.format.open_memmap(os.path.join(self.out_dir, "w.npy"), "w+", np.float32, shape)
        solve_layout_data(self.cols["data"], self.weight, self.rows, self.vis, self.w)

    def finish(self, flag: np.ndarray) -> str:
        import json
        from .cpu_kernels import solve_layout_flags
        if self.vis is None:
            self.write_data()
        cols, rows = self.cols, self.rows
        nchan = cols["data"].shape[1]
        nok_cross = np.empty((rows.size, 2), np.int64)
        row_flagged = np.empty(rows.size, bool)
        solve_layout_flags(flag, rows, self.vis, self.w, nok_cross, row_flagged)
        self.vis.flush()
        self.w.flush()
        wmed_cross = np.stack([solvedata.constant_median(self.weight[rows, 1 + h], nok_cross[:, h], nchan)
                               for h in range(2)], axis=1)
        arrays = {"uvw": cols["uvw"][rows], "antenna1": cols["antenna1"][rows].astype(np.int64),
                  "antenna2": cols["antenna2"][rows].astype(np.int64), "time": cols["time"][rows],
                  "time_centroid": cols["time_centroid"][rows], "wmed_cross": wmed_cross, "row_flagged": row_flagged}
        for k, v in arrays.items():
            np.save(os.path.join(self.out_dir, f"{k}.npy"), np.ascontiguousarray(v))
        with open(os.path.join(self.out_dir, "meta.json"), "w") as f:
            json.dump({"freqs": np.asarray(cols["freqs"]).tolist(), "ref_freq": float(cols["ref_freq"]),
                       "phase_dir": np.asarray(cols["phase_dir"]).tolist()}, f)
        return self.out_dir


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


# ---------------------------------------------------------------- direct preparation (no subband MS build)

RAW_SMALL_COLUMNS = ("FLAG_ROW", "WEIGHT", "SIGMA", "UVW", "ANTENNA1", "ANTENNA2", "TIME", "TIME_CENTROID")


def _read_raw_file(path: str, vis: np.ndarray, flag: np.ndarray) -> None:
    """DATA and FLAG of one input MS into the given (rows, nchan, ncorr) views."""
    from casacore.tables import table
    t = table(path, ack=False)
    try:
        if t.nrows() != vis.shape[0]:
            raise ValueError(f"{path}: {t.nrows()} rows, expected {vis.shape[0]}")
        if not vis.shape[0]:
            return
        t.getcolnp("DATA", vis)
        t.getcolnp("FLAG", flag)
    finally:
        t.close()


def read_raw_small(files: Sequence[str]) -> Dict[str, np.ndarray]:
    """The scalar and small array columns (RAW_SMALL_COLUMNS, lower-case keys) of a subband's input MSs,
    concatenated in file order: what the new UVW need, read before the visibilities."""
    from casacore.tables import table
    parts = []
    for f in files:
        with table(f, ack=False) as t:
            parts.append({c.lower(): t.getcol(c) for c in RAW_SMALL_COLUMNS})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def read_raw_subband(files: Sequence[str], out_dir: Optional[str] = None, threads: int = 1,
                     small: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """The columns read_subband returns, read directly from a subband's input MSs (no concatenated MS).

    Rows are the files' rows in file order (= build_subband_ms), FIELD_ID 0 implied; DATA and FLAG go
    straight into vis.npy / flag.npy of `out_dir` (the SubbandData directory, created; memory-mapped, so
    nothing is copied again when it is saved) or into memory without `out_dir`.  The phase centre is the
    input's (FIELD PHASE_DIR of files[0]): rephase does chgcentre's rotation.  Every file must have the
    subband's SPECTRAL_WINDOW and correlations; the files may have different numbers of rows (e.g. an
    integration with fewer antennas).  `threads` > 1 reads files concurrently; `small`:
    read_raw_small(files) if already read."""
    from casacore.tables import table
    if not files:
        raise ValueError("no input files")
    counts = []
    ncorr = None
    for f in files:
        with table(f, ack=False) as t:
            counts.append(t.nrows())
            if ncorr is None and t.nrows():
                ncorr = t.getcell("DATA", 0).shape[1]
    ncorr = ncorr or 4
    meta = subband_metadata_from_file(files[0])
    for f in files[1:]:
        if not np.array_equal(subband_metadata_from_file(f)["freqs"], meta["freqs"]):
            raise ValueError(f"{f}: channel frequencies differ from {files[0]}")
    nchan = meta["freqs"].size
    nrow = int(sum(counts))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        vis = np.lib.format.open_memmap(os.path.join(out_dir, "vis.npy"), "w+", np.complex64, (nrow, nchan, ncorr))
        flag = np.lib.format.open_memmap(os.path.join(out_dir, "flag.npy"), "w+", bool, (nrow, nchan, ncorr))
    else:
        vis = np.empty((nrow, nchan, ncorr), np.complex64)
        flag = np.empty((nrow, nchan, ncorr), bool)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(int)
    sl = [slice(starts[k], starts[k + 1]) for k in range(len(files))]
    if threads > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(threads, len(files))) as pool:
            list(pool.map(lambda k: _read_raw_file(files[k], vis[sl[k]], flag[sl[k]]), range(len(files))))
    else:
        for f, s_ in zip(files, sl):
            _read_raw_file(f, vis[s_], flag[s_])
    out = dict(small) if small is not None else read_raw_small(files)
    if out["time"].size != nrow:
        raise ValueError(f"{files[0]}...: {out['time'].size} rows in the small columns, {nrow} expected")
    out.update(data=vis, flag=flag, freqs=meta["freqs"], ref_freq=meta["ref_freq"], times=np.unique(out["time"]),
               phase_dir=read_phase_centre(files[0]))
    return out


def subband_metadata_from_file(ms: str) -> Dict[str, np.ndarray]:
    """Channel frequencies and REF_FREQUENCY of a single-SPW MS (no main-table read)."""
    from casacore.tables import table
    with table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False) as s:
        return {"freqs": s.getcol("CHAN_FREQ")[0], "ref_freq": float(s.getcol("REF_FREQUENCY")[0])}


def write_first_integration_ms(first_file: str, out_ms: str, cols: Dict[str, np.ndarray]) -> int:
    """The subband MS of the direct preparation: the first input file with its rows as chgcentre leaves them.

    Copies `first_file` and writes DATA and UVW of its rows (the first rows of `cols`, already rotated),
    FIELD_ID 0 and the new FIELD PHASE_DIR, so that it equals the first integration of the subband MS that
    build_subband_ms + chgcentre produce.  Later steps read only that integration from the MS (the delay
    step) or its subtables (tables, imaging metadata); the visibilities of all integrations live in the
    SubbandData directory.  Returns the number of rows."""
    from casacore.tables import table
    if os.path.exists(out_ms):
        shutil.rmtree(out_ms)
    shutil.copytree(first_file, out_ms)
    t = table(out_ms, readonly=False, ack=False)
    try:
        n = t.nrows()
        t.putcol("DATA", np.ascontiguousarray(cols["data"][:n]))
        t.putcol("UVW", np.ascontiguousarray(cols["uvw"][:n]))
        t.putcol("FIELD_ID", np.zeros(n, np.int32))
    finally:
        t.close()
    write_phase_dir(out_ms, cols["phase_dir"])
    return n


def write_full_ms(files: Sequence[str], out_ms: str, cols: Dict[str, np.ndarray]) -> int:
    """A complete subband MS (build_subband_ms of `files`) holding the rows of `cols`: DATA (or the given
    visibilities), UVW, FLAG, FLAG_ROW and PHASE_DIR.  For --write-calibrated-ms with the direct
    preparation and for comparisons with the MS path; returns the number of rows."""
    from casacore.tables import table
    n = build_subband_ms(files, out_ms)
    t = table(out_ms, readonly=False, ack=False)
    try:
        if n != cols["uvw"].shape[0]:
            raise ValueError(f"{out_ms}: {n} rows, the arrays have {cols['uvw'].shape[0]}")
        for col, key in (("DATA", "data"), ("UVW", "uvw"), ("FLAG", "flag"), ("FLAG_ROW", "flag_row")):
            if key in cols:
                t.putcol(col, np.asarray(cols[key]))
    finally:
        t.close()
    write_phase_dir(out_ms, cols["phase_dir"])
    return n


def write_phase_dir(ms: str, phase_dir: Sequence[float]) -> None:
    """FIELD PHASE_DIR of every field row := phase_dir (what chgcentre writes; DELAY_DIR and REFERENCE_DIR
    are left as they are)."""
    from casacore.tables import table
    with table(os.path.join(ms, "FIELD"), readonly=False, ack=False) as f:
        pd = f.getcol("PHASE_DIR")
        pd[:, 0, 0], pd[:, 0, 1] = phase_dir[0], phase_dir[1]
        f.putcol("PHASE_DIR", pd)


def write_ms_flags(ms: str, flag: np.ndarray, flag_row: Optional[np.ndarray] = None) -> int:
    """FLAG (and FLAG_ROW) of a subband MS from the subband arrays.  The MS may hold only the first rows of
    the arrays (write_first_integration_ms); those rows are written.  Returns the number of rows."""
    from casacore.tables import table
    t = table(ms, readonly=False, ack=False)
    try:
        n = t.nrows()
        if n > flag.shape[0]:
            raise ValueError(f"{ms} has {n} rows, the flags {flag.shape[0]}")
        t.putcol("FLAG", np.ascontiguousarray(flag[:n]))
        if flag_row is not None:
            t.putcol("FLAG_ROW", np.ascontiguousarray(flag_row[:n]))
        return n
    finally:
        t.close()


def rows_per_file(ms: str) -> int:
    """Number of rows of one input MS (one integration of one subband)."""
    from casacore.tables import table
    t = table(ms, ack=False)
    n = t.nrows()
    t.close()
    return n
