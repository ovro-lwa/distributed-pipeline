"""Per-subband bandpass tables for the beamformer (``<stamp>_<band>MHz.bcal``).

The beamformer reads one CASA bandpass table per subband from a directory, every ``*.bcal`` in it
(e.g. lwa-fasttransients ``process_bcal.py``): CPARAM and FLAG of shape (352, 192, 2), one row per
antenna, and CHAN_FREQ of the SPECTRAL_WINDOW subtable.  ``split_bandpass`` cuts a run's
``.B.flagged`` (15 SPWs x 352 antennas) into such tables: per SPW its rows sorted by ANTENNA1 with
SPECTRAL_WINDOW_ID set to 0, the SPECTRAL_WINDOW subtable reduced to that SPW's row and the other
subtables, keywords and table info as in the source.  All other values are the source's, unchanged.

``publish`` replaces the contents of a directory with one such set (the directory holds nothing
else): the set is written and checked in a sibling directory, which then takes the directory's
place.  If writing or checking fails the previous set stays; a table with fewer than ``min_bands``
SPWs (default 15) is refused and the previous set stays as well.

The band name is the first channel frequency rounded to MHz (17.99 -> 18, ..., 68.52 -> 69, as the
archive's subband directories), the stamp the result directory name (``<stamp>/tables/<table>``).

    python -m ovro_fastcal.beamformer <result>/tables/<name>.B.flagged <dest_dir> [--stamp STAMP]
        [--min-bands N]    (exit status 3: refused, too few SPWs)
"""
from __future__ import annotations

import argparse
import logging
import os
import re
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

log = logging.getLogger("ovro_fastcal.beamformer")

SUFFIX = ".bcal"
SUBTABLES = ("OBSERVATION", "ANTENNA", "FIELD", "SPECTRAL_WINDOW", "HISTORY")
STAMP_RE = re.compile(r"^\d{8}_\d{6}$")
MIN_BANDS = 15                 # a run with all subbands (18-82 MHz); fewer would replace a full set by a partial one
EXIT_TOO_FEW_BANDS = 3         # CLI exit status when publish refuses a table with too few SPWs


class TooFewBands(ValueError):
    """The bandpass table has fewer SPWs than required; the current set is kept."""


def default_stamp(btable: str) -> str:
    """Run stamp of a result table: the name of <stamp>/tables/<table>, without the '.<epoch>' suffix
    the drivers add when a result directory of that name already exists."""
    name = Path(os.path.abspath(btable)).parent.parent.name.split(".")[0]
    if not STAMP_RE.match(name):
        raise ValueError(f"{btable}: not in a <YYYYMMDD_HHMMSS>/tables/ directory; give the stamp")
    return name


def band_names(chan_freq: np.ndarray) -> List[int]:
    """Band name [MHz] of each SPW: its first channel frequency rounded (CHAN_FREQ in Hz, (nspw, nchan))."""
    names = [int(round(f / 1e6)) for f in np.asarray(chan_freq)[:, 0]]
    if len(set(names)) != len(names):
        raise ValueError(f"SPWs with the same band name: {names}")
    return names


def bcal_name(stamp: str, band: int) -> str:
    return f"{stamp}_{band}MHz{SUFFIX}"


def _read_spw(btable: str):
    from casacore.tables import table
    with table(os.path.join(btable, "SPECTRAL_WINDOW"), ack=False) as s:
        chan_freq = s.getcol("CHAN_FREQ")
    with table(os.path.join(btable, "ANTENNA"), ack=False) as a:
        nant = a.nrows()
    return chan_freq, nant


def split_bandpass(btable: str, out_dir: str, stamp: str) -> List[str]:
    """Write one <stamp>_<band>MHz.bcal per SPW of `btable` into `out_dir`; returns the paths in SPW order.

    Each SPW must have exactly one row per antenna of the ANTENNA subtable.
    """
    from casacore.tables import table
    btable = os.path.abspath(btable)
    chan_freq, nant = _read_spw(btable)
    names = band_names(chan_freq)
    if not names:
        raise ValueError(f"{btable}: no SPW")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    with table(btable, ack=False) as src:
        for spw, band in enumerate(names):
            path = os.path.join(os.path.abspath(out_dir), bcal_name(stamp, band))
            sel = src.query(f"SPECTRAL_WINDOW_ID == {spw}", sortlist="ANTENNA1")
            try:
                ant = sel.getcol("ANTENNA1") if sel.nrows() else np.zeros(0, np.int32)
                if not np.array_equal(ant, np.arange(nant)):
                    raise ValueError(f"{btable}: SPW {spw} has {sel.nrows()} rows, not one per antenna 0..{nant - 1}")
                if os.path.exists(path):
                    shutil.rmtree(path)
                sel.copy(path, deep=True).close()     # rows in ANTENNA1 order, subtables and keywords
            finally:
                sel.close()
            with table(path, readonly=False, ack=False) as out:
                out.putcol("SPECTRAL_WINDOW_ID", np.zeros(nant, np.int32))
            with table(os.path.join(path, "SPECTRAL_WINDOW"), readonly=False, ack=False) as s:
                s.removerows([r for r in range(s.nrows()) if r != spw])
            paths.append(path)
    return paths


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Equality of two cells or columns, bitwise for arrays (NaNs included)."""
    if isinstance(a, (str, list, dict)) or isinstance(b, (str, list, dict)):
        return a == b
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_split(btable: str, paths: Sequence[str]) -> None:
    """Raise ValueError unless `paths` (split_bandpass's, SPW order) hold exactly the SPWs of `btable`:
    one row per antenna in ANTENNA1 order, SPECTRAL_WINDOW_ID 0, a one-row SPECTRAL_WINDOW equal to
    the source SPW's row, every other value equal to the source rows, subtables inside the table."""
    from casacore.tables import table
    btable = os.path.abspath(btable)
    chan_freq, nant = _read_spw(btable)
    if len(paths) != chan_freq.shape[0]:
        raise ValueError(f"{len(paths)} tables for {chan_freq.shape[0]} SPWs")
    with table(btable, ack=False) as src, table(os.path.join(btable, "SPECTRAL_WINDOW"), ack=False) as src_spw:
        for spw, path in enumerate(paths):
            def fail(msg):
                raise ValueError(f"{path}: {msg}")
            with table(path, ack=False) as out:
                if out.colnames() != src.colnames():
                    fail(f"columns {out.colnames()} != {src.colnames()}")
                if out.nrows() != nant:
                    fail(f"{out.nrows()} rows, expected {nant}")
                if out.info() != src.info():
                    fail(f"table info {out.info()} != {src.info()}")
                if not _same(out.getcol("SPECTRAL_WINDOW_ID"), np.zeros(nant, np.int32)):
                    fail("SPECTRAL_WINDOW_ID is not 0")
                shape = (nant, chan_freq.shape[1], src.getcell("FLAG", 0).shape[1])
                for col in ("CPARAM", "FLAG"):
                    if out.getcol(col).shape != shape:
                        fail(f"{col} shape {out.getcol(col).shape}, expected {shape}")
                sel = src.query(f"SPECTRAL_WINDOW_ID == {spw}", sortlist="ANTENNA1")
                try:
                    for col in src.colnames():
                        if col == "SPECTRAL_WINDOW_ID" or not sel.iscelldefined(col, 0):
                            continue
                        if not _same(out.getcol(col), sel.getcol(col)):
                            fail(f"{col} differs from SPW {spw} of {btable}")
                finally:
                    sel.close()
                kw = out.getkeywords()
                for key, value in src.getkeywords().items():
                    if key in SUBTABLES:
                        if kw.get(key) != "Table: " + os.path.join(os.path.abspath(path), key):
                            fail(f"keyword {key} = {kw.get(key)!r} does not name its own subtable")
                    elif kw.get(key) != value:
                        fail(f"keyword {key} = {kw.get(key)!r}, source {value!r}")
            with table(os.path.join(path, "SPECTRAL_WINDOW"), ack=False) as s:
                if s.nrows() != 1:
                    fail(f"SPECTRAL_WINDOW has {s.nrows()} rows")
                for col in s.colnames():
                    if src_spw.iscelldefined(col, spw) and not _same(s.getcell(col, 0), src_spw.getcell(col, spw)):
                        fail(f"SPECTRAL_WINDOW {col} differs from SPW {spw} of {btable}")


def _remove_stale(dest: str) -> None:
    """Delete <dest>.tmp-<pid> and <dest>.old-<pid> left by publishes that were killed (pid not running)."""
    parent, name = os.path.split(dest)
    pattern = re.compile(re.escape(name) + r"\.(tmp|old)-(\d+)$")
    for entry in os.listdir(parent):
        m = pattern.match(entry)
        if not m:
            continue
        try:
            os.kill(int(m.group(2)), 0)
            continue                       # running (or another user's process): not ours to remove
        except ProcessLookupError:
            pass
        except (PermissionError, OverflowError):
            continue
        log.info("Removing %s, left by an interrupted publish", entry)
        shutil.rmtree(os.path.join(parent, entry), ignore_errors=True)


def publish(btable: str, dest_dir: str, stamp: Optional[str] = None, min_bands: int = MIN_BANDS) -> List[str]:
    """Replace the contents of `dest_dir` with the split tables of `btable`; returns their paths.

    A table with fewer than `min_bands` SPWs (a run without some subbands) raises TooFewBands and
    leaves <dest_dir> as it is.  The set is written and checked in <dest_dir>.tmp-<pid>, then the
    current <dest_dir> (if any) is renamed to <dest_dir>.old-<pid>, the new set renamed to <dest_dir>
    and the old set deleted.  On a failure before the switch <dest_dir> is left as it was.  Such
    directories of earlier publishes that were killed are deleted first.
    """
    chan_freq, _ = _read_spw(os.path.abspath(btable))
    if chan_freq.shape[0] < min_bands:
        raise TooFewBands(f"{btable} has {chan_freq.shape[0]} SPWs ({', '.join(map(str, band_names(chan_freq)))} "
                          f"MHz), fewer than {min_bands}; {dest_dir} not replaced")
    stamp = stamp or default_stamp(btable)
    dest = os.path.abspath(dest_dir.rstrip("/"))
    tmp, old = f"{dest}.tmp-{os.getpid()}", f"{dest}.old-{os.getpid()}"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    _remove_stale(dest)
    for path in (tmp, old):
        shutil.rmtree(path, ignore_errors=True)
    try:
        written = split_bandpass(btable, tmp, stamp)
        check_split(btable, written)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if os.path.lexists(dest):
        os.rename(dest, old)
    try:
        os.rename(tmp, dest)
    except BaseException:
        if os.path.lexists(old) and not os.path.lexists(dest):
            os.rename(old, dest)
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    shutil.rmtree(old, ignore_errors=True)
    out = [os.path.join(dest, os.path.basename(p)) for p in written]
    log.info("Published %d tables of %s to %s: %s", len(out), btable, dest,
             ", ".join(os.path.basename(p) for p in out))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovro_fastcal.beamformer", description=__doc__.split("\n")[0])
    parser.add_argument("btable", help="bandpass table (.B.flagged) of a result, <stamp>/tables/<name>")
    parser.add_argument("dest_dir", help="directory to hold the set (its contents are replaced)")
    parser.add_argument("--stamp", help="file name prefix (default: the result directory name)")
    parser.add_argument("--min-bands", type=int, default=MIN_BANDS,
                        help=f"refuse a table with fewer SPWs, keeping the current set (exit {EXIT_TOO_FEW_BANDS})")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        paths = publish(args.btable, args.dest_dir, args.stamp, args.min_bands)
    except TooFewBands as exc:
        log.error("Refused: %s", exc)
        return EXIT_TOO_FEW_BANDS
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
