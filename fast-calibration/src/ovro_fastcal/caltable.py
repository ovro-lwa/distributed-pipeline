"""Write CASA (NewCalTable) bandpass and delay tables with casacore.

Schema matches what CASA 6.5 `bandpass`/`gaincal` write (checked against production tables):
main table TIME, FIELD_ID, SPECTRAL_WINDOW_ID, ANTENNA1, ANTENNA2 (= -1 for antenna-based
Jones; production B tables carry the refant there, written by CASA), INTERVAL, SCAN_NUMBER,
OBSERVATION_ID, CPARAM|FPARAM, PARAMERR, FLAG, SNR, WEIGHT (empty) and the subtables
OBSERVATION, ANTENNA, FIELD, SPECTRAL_WINDOW, HISTORY copied from the measurement sets.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

SPW_COLUMNS = ["MEAS_FREQ_REF", "CHAN_FREQ", "REF_FREQUENCY", "CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION",
               "FLAG_ROW", "FREQ_GROUP", "FREQ_GROUP_NAME", "IF_CONV_CHAIN", "NAME", "NET_SIDEBAND",
               "NUM_CHAN", "TOTAL_BANDWIDTH"]
SUBTABLE_COLUMNS = {
    "OBSERVATION": ["TIME_RANGE", "LOG", "SCHEDULE", "FLAG_ROW", "OBSERVER", "PROJECT", "RELEASE_DATE",
                    "SCHEDULE_TYPE", "TELESCOPE_NAME"],
    "ANTENNA": ["OFFSET", "POSITION", "TYPE", "DISH_DIAMETER", "FLAG_ROW", "MOUNT", "NAME", "STATION"],
    "FIELD": ["DELAY_DIR", "PHASE_DIR", "REFERENCE_DIR", "CODE", "FLAG_ROW", "NAME", "NUM_POLY", "SOURCE_ID", "TIME"],
    "HISTORY": ["APP_PARAMS", "CLI_COMMAND", "APPLICATION", "MESSAGE", "OBJECT_ID", "OBSERVATION_ID", "ORIGIN",
                "PRIORITY", "TIME"],
}


@dataclass
class Solutions:
    """Antenna-based solutions for a set of SPWs (rows = spw-major, antenna-minor)."""
    spw_ids: np.ndarray        # (nspw,)
    times: np.ndarray          # (nspw,) solution TIME per spw
    param: np.ndarray          # (nspw, nant, nchan, npol) complex64 (B) or float32 (K)
    paramerr: np.ndarray       # (nspw, nant, nchan, npol) float32
    snr: np.ndarray            # (nspw, nant, nchan, npol) float32
    flag: np.ndarray           # (nspw, nant, nchan, npol) bool
    antenna2: object = -1      # ANTENNA2: one value, or one per spw (CASA writes the refant used per spw)


def _main_desc(partype: str):
    from casacore.tables import makearrcoldesc, makescacoldesc, maketabdesc
    epoch = {"QuantumUnits": ["s"], "MEASINFO": {"type": "epoch", "Ref": "UTC"}}
    cols = [
        makescacoldesc("TIME", 0.0, keywords=epoch),
        makescacoldesc("FIELD_ID", 0),
        makescacoldesc("SPECTRAL_WINDOW_ID", 0),
        makescacoldesc("ANTENNA1", 0),
        makescacoldesc("ANTENNA2", 0),
        makescacoldesc("INTERVAL", 0.0, keywords={"QuantumUnits": ["s"]}),
        makescacoldesc("SCAN_NUMBER", 0),
        makescacoldesc("OBSERVATION_ID", 0),
        makearrcoldesc("CPARAM", 0j, valuetype="complex") if partype == "Complex" else makearrcoldesc("FPARAM", 0.0, valuetype="float"),
        makearrcoldesc("PARAMERR", 0.0, valuetype="float"),
        makearrcoldesc("FLAG", False),
        makearrcoldesc("SNR", 0.0, valuetype="float"),
        makearrcoldesc("WEIGHT", 0.0, valuetype="float"),
    ]
    return maketabdesc(cols)


# fixed-shape array columns CASA stores directly (no indirect-array file table.f0i)
FIXED_SHAPE = {"ANTENNA": {"OFFSET": 3, "POSITION": 3}, "OBSERVATION": {"TIME_RANGE": 2}}


def _copy_subtable(src: str, dest: str, columns: Sequence[str], keep_rows: bool = True) -> None:
    """New table `dest` with `columns` of `src` in that order (CASA's layout) and, if keep_rows, its rows."""
    from casacore.tables import makecoldesc, maketabdesc, table
    s = table(src, ack=False)
    cols = [c for c in columns if c in s.colnames()]
    fixed = FIXED_SHAPE.get(os.path.basename(dest.rstrip("/")), {})
    descs = []
    for c in cols:
        cd = s.getcoldesc(c)
        if c in fixed:
            cd = {**cd, "option": 5, "ndim": 1, "shape": np.array([fixed[c]], np.int32)}
        descs.append(makecoldesc(c, cd))
    desc = maketabdesc(descs)
    nrow = s.nrows() if keep_rows else 0
    d = table(dest, desc, nrow=nrow, readonly=False, ack=False)
    for k, v in s.getkeywords().items():
        d.putkeyword(k, v)
    if nrow:
        for c in cols:
            if s.iscelldefined(c, 0):
                d.putcol(c, s.getcol(c))
    d.close()
    s.close()


def _write_spw_subtable(spw_tables: Sequence[str], dest: str) -> None:
    """SPECTRAL_WINDOW with one row per input (one per SPW id, in order)."""
    from casacore.tables import table
    _copy_subtable(spw_tables[0], dest, SPW_COLUMNS, keep_rows=False)
    d = table(dest, readonly=False, ack=False)
    for src in spw_tables:
        s = table(src, ack=False)
        row = d.nrows()
        d.addrows(1)
        for c in SPW_COLUMNS:
            if c in s.colnames():
                d.putcell(c, row, s.getcell(c, 0))
        s.close()
    d.close()


def write_caltable(path: str, sols: Solutions, ms_template: str, spw_tables: Sequence[str], viscal: str,
                   ms_name: str, casa_version: str = "6.5.5-21", observation_ms: Sequence[str] = ()) -> str:
    """Create a CASA calibration table at `path` (removed first if present).

    ms_template: MS whose ANTENNA/FIELD/OBSERVATION/HISTORY subtables are copied.
    spw_tables: SPECTRAL_WINDOW subtables, one per SPW id 0..n-1 (all SPWs of the full band).
    viscal: 'B Jones' (Complex CPARAM) or 'K Jones' (Float FPARAM).
    """
    from casacore.tables import table
    partype = "Complex" if viscal.startswith("B") else "Float"
    if os.path.exists(path):
        shutil.rmtree(path)
    nspw, nant, nchan, npol = sols.param.shape
    nrow = nspw * nant
    t = table(path, _main_desc(partype), nrow=nrow, readonly=False, ack=False)
    spw = np.repeat(sols.spw_ids.astype(np.int32), nant)
    t.putcol("TIME", np.repeat(sols.times.astype(np.float64), nant))
    t.putcol("FIELD_ID", np.zeros(nrow, np.int32))
    t.putcol("SPECTRAL_WINDOW_ID", spw)
    t.putcol("ANTENNA1", np.tile(np.arange(nant, dtype=np.int32), nspw))
    t.putcol("ANTENNA2", np.repeat(np.broadcast_to(np.asarray(sols.antenna2, np.int32), (nspw,)), nant))
    t.putcol("INTERVAL", np.zeros(nrow))
    t.putcol("SCAN_NUMBER", np.ones(nrow, np.int32))
    t.putcol("OBSERVATION_ID", np.zeros(nrow, np.int32))
    shape = (nrow, nchan, npol)
    t.putcol("CPARAM" if partype == "Complex" else "FPARAM", sols.param.reshape(shape))
    t.putcol("PARAMERR", sols.paramerr.reshape(shape).astype(np.float32))
    t.putcol("SNR", sols.snr.reshape(shape).astype(np.float32))
    t.putcol("FLAG", sols.flag.reshape(shape))
    for k, v in {"ParType": partype, "MSName": ms_name, "VisCal": viscal, "PolBasis": "unknown",
                 "CASA_Version": casa_version}.items():
        t.putkeyword(k, v)
    t.putinfo({"type": "Calibration", "subType": viscal, "readme": ""})
    for sub, cols in SUBTABLE_COLUMNS.items():
        dest = os.path.join(path, sub)
        _copy_subtable(os.path.join(ms_template, sub), dest, cols, keep_rows=(sub != "HISTORY"))
        t.putkeyword(sub, "Table: " + os.path.abspath(dest))
    dest = os.path.join(path, "SPECTRAL_WINDOW")
    _write_spw_subtable(spw_tables, dest)
    t.putkeyword("SPECTRAL_WINDOW", "Table: " + os.path.abspath(dest))
    t.close()
    return path


def read_bandpass(path: str) -> Dict[str, np.ndarray]:
    """Read a B table into (nspw, nant, nchan, npol) arrays (rows assumed spw-major as written by CASA)."""
    from casacore.tables import table
    t = table(path, ack=False)
    spw = t.getcol("SPECTRAL_WINDOW_ID")
    ant = t.getcol("ANTENNA1")
    spws = np.unique(spw)
    nant = ant.max() + 1
    out = {}
    for c in ("CPARAM", "PARAMERR", "SNR", "FLAG"):
        v = t.getcol(c)
        arr = np.zeros((spws.size, nant) + v.shape[1:], v.dtype)
        arr[np.searchsorted(spws, spw), ant] = v
        out[c.lower()] = arr
    out["spw_ids"] = spws
    t.close()
    s = table(os.path.join(path, "SPECTRAL_WINDOW"), ack=False)
    out["chan_freq"] = s.getcol("CHAN_FREQ")
    s.close()
    return out
