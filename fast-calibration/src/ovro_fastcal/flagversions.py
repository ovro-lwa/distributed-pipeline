"""CASA flag-version backups of the concatenated MS (ms/<name>.ms.flagversions).

Production's flagdata and applycal (flagbackup=True) save the MS flags before they change them, as
flags.flagdata_1 and flags.applycal_1, listed in FLAG_VERSION_LIST; the directory survives the deletion
of the concatenated MS and is part of the result tree.  The fast pipeline never builds that MS, so the
same tables are written from the per-subband flags, in CASA concat row order (input files sorted by
name, i.e. time-major then subband, each file's rows in order), with CASA's layout: FLAG in a
TiledShapeStMan (tile 4 x nchan x 10922), FLAG_ROW in a StandardStMan.
"""
from __future__ import annotations

import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

TILE_ROWS = 10922


def save_flags(flag: np.ndarray, flag_row: np.ndarray, prefix: str) -> str:
    """Save FLAG and FLAG_ROW arrays as <prefix>.flag.npy and <prefix>.flag_row.npy."""
    np.save(f"{prefix}.flag.npy", flag)
    np.save(f"{prefix}.flag_row.npy", flag_row)
    return prefix


def save_subband_flags(ms: str, prefix: str) -> str:
    """save_flags with FLAG and FLAG_ROW of a subband MS."""
    from casacore.tables import table
    t = table(ms, ack=False)
    flag, flag_row = t.getcol("FLAG"), t.getcol("FLAG_ROW")
    t.close()
    return save_flags(flag, flag_row, prefix)


def _create(path: str, nrow: int, ncorr: int, nchan: int):
    from casacore.tables import makearrcoldesc, makescacoldesc, maketabdesc, table
    desc = maketabdesc([makearrcoldesc("FLAG", False, ndim=2, datamanagertype="TiledShapeStMan",
                                       datamanagergroup="TiledFlag"),
                        makescacoldesc("FLAG_ROW", False, datamanagertype="StandardStMan",
                                       datamanagergroup="StandardStMan")])
    dminfo = {"*1": {"TYPE": "TiledShapeStMan", "NAME": "TiledFlag",
                     "SPEC": {"DEFAULTTILESHAPE": np.array([ncorr, nchan, TILE_ROWS], np.int32)},
                     "COLUMNS": ["FLAG"]},
              "*2": {"TYPE": "StandardStMan", "NAME": "StandardStMan", "SPEC": {"BUCKETSIZE": 128},
                     "COLUMNS": ["FLAG_ROW"]}}
    return table(path, desc, nrow=nrow, dminfo=dminfo, readonly=False, ack=False)


def write_flag_version(flagversions_dir: str, name: str, files_by_subband: Dict[str, List[str]],
                       flag_prefix: Dict[str, str], rows_per_file: int) -> str:
    """Write flags.<name> from per-subband flag arrays (subband MS row order = its files in time order)."""
    order: List[Tuple[str, int]] = sorted(((os.path.basename(f.rstrip("/")), sb, i)
                                           for sb, files in files_by_subband.items() for i, f in enumerate(files)))
    order = [(sb, i) for _, sb, i in order]
    arrays = {sb: {k: np.load(f"{p}.{k}.npy", mmap_mode="r") for k in ("flag", "flag_row")}
              for sb, p in flag_prefix.items()}
    first = arrays[order[0][0]]["flag"]
    nchan, ncorr = first.shape[1], first.shape[2]
    path = os.path.join(flagversions_dir, f"flags.{name}")
    t = _create(path, rows_per_file * len(order), ncorr, nchan)
    for k, (sb, i) in enumerate(order):
        a = arrays[sb]
        sl = slice(i * rows_per_file, (i + 1) * rows_per_file)
        t.putcol("FLAG", np.ascontiguousarray(a["flag"][sl]), startrow=k * rows_per_file, nrow=rows_per_file)
        t.putcol("FLAG_ROW", np.ascontiguousarray(a["flag_row"][sl]), startrow=k * rows_per_file, nrow=rows_per_file)
    t.close()
    return path


def write_version_list(flagversions_dir: str, entries: Sequence[Tuple[str, float]]) -> None:
    """FLAG_VERSION_LIST as CASA writes it: '<name> : Flags autosave on YYYY-MM-DD HH:MM:SS'."""
    with open(os.path.join(flagversions_dir, "FLAG_VERSION_LIST"), "w") as f:
        for name, when in entries:
            f.write(f"{name} : Flags autosave on {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(when))}\n")
