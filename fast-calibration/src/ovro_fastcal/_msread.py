"""Calibrated per-subband visibilities as a shared Stokes-I set for the GPU imager.

The calibrated data are converted once (from subband measurement sets, or from the pipeline's
in-memory ``data.SubbandData``) into one directory per subband of .npy files on a RAM disk; every
imager process memory-maps the same set, so nothing is read twice and nothing is copied between
processes.

Stokes I follows WSClean for linear feeds: I = (XX + YY) / 2, a sample is used only when both XX
and YY are unflagged, and its natural weight is (W_XX + W_YY) / 2 from the WEIGHT column
(ttcalx_imager.msio, verified against ``wsclean -pol I``).  Autocorrelations are dropped.
Only numpy and python-casacore are needed (the pipeline's Python and the GPU environment).
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

READ_ROWS = 65536          # rows per read / conversion chunk (~0.4 GB of 4-correlation data at 192 channels)
_SMALL = ("freqs", "chan_width", "tidx", "a1", "a2", "uvw", "natw")
INFO_FILE = "array_info.json"


@dataclass
class Subband:
    """One subband (single SPW, all integrations) in the phase-centre frame of its input."""

    path: str                # input the subband was converted from
    freqs: np.ndarray        # (nchan,) Hz
    chan_width: np.ndarray   # (nchan,) Hz
    times: np.ndarray        # (nint,) unique TIME values [MJD s], sorted
    tidx: np.ndarray         # (nrow,) integration index of each row
    a1: np.ndarray           # (nrow,) ANTENNA1, cross-correlations only
    a2: np.ndarray           # (nrow,) ANTENNA2
    uvw: np.ndarray          # (nrow, 3) float64 [m]
    vis: np.ndarray          # (nrow, nchan) complex64 Stokes I
    ok: np.ndarray           # (nrow, nchan) bool, XX and YY unflagged and weight > 0
    natw: np.ndarray         # (nrow,) float32 natural weight

    @property
    def mhz(self) -> int:
        """Nominal subband frequency as in the input file names (13MHz ... 82MHz): first channel, rounded."""
        return int(round(float(self.freqs[0]) / 1e6))

    @property
    def live(self) -> bool:
        """True if any Stokes-I sample is unflagged (production images only such SPWs)."""
        return bool(self.ok.any())

    def rows(self, interval: int = -1):
        """Row selector (a slice when contiguous) of one integration (index into ``times``), or all rows for -1."""
        if interval < 0:
            return slice(None)
        idx = np.flatnonzero(self.tidx == interval)
        if idx.size and idx[-1] - idx[0] + 1 == idx.size:
            return slice(int(idx[0]), int(idx[-1]) + 1)
        return idx


@dataclass
class ArrayInfo:
    """Metadata shared by all subbands of an observation."""

    ant_pos: np.ndarray      # (nant, 3) ITRF [m]
    phase_dir: Tuple[float, float]
    telescope: str
    observer: str
    field_name: str

    def to_json(self) -> dict:
        return dict(ant_pos=np.asarray(self.ant_pos).tolist(), phase_dir=list(self.phase_dir),
                    telescope=self.telescope, observer=self.observer, field_name=self.field_name)

    @classmethod
    def from_json(cls, d: dict) -> "ArrayInfo":
        return cls(ant_pos=np.asarray(d["ant_pos"], np.float64), phase_dir=tuple(d["phase_dir"]),
                   telescope=d["telescope"], observer=d["observer"], field_name=d["field_name"])


def _subtable(path: str, name: str, col: str):
    from casacore.tables import table
    with table(f"{path}/{name}", ack=False) as t:
        return t.getcol(col)


def read_array_info(ms: str, phase_dir: Optional[Tuple[float, float]] = None) -> ArrayInfo:
    """Antenna positions, phase centre and observation names from the subtables of a subband MS."""
    pdir = _subtable(ms, "FIELD", "PHASE_DIR")[0, 0] if phase_dir is None else phase_dir
    names = _subtable(ms, "FIELD", "NAME")
    tel = _subtable(ms, "OBSERVATION", "TELESCOPE_NAME")
    obs = _subtable(ms, "OBSERVATION", "OBSERVER")
    return ArrayInfo(ant_pos=np.asarray(_subtable(ms, "ANTENNA", "POSITION"), np.float64),
                     phase_dir=(float(pdir[0]), float(pdir[1])),
                     telescope=str(tel[0]) if len(tel) else "OVRO-LWA",
                     observer=str(obs[0]) if len(obs) else "",
                     field_name=str(names[0]) if len(names) else "")


def _open_outputs(out: str, nrow: int, nchan: int):
    os.makedirs(out, exist_ok=True)
    vis = np.lib.format.open_memmap(os.path.join(out, "vis.npy"), "w+", np.complex64, (nrow, nchan))
    ok = np.lib.format.open_memmap(os.path.join(out, "ok.npy"), "w+", bool, (nrow, nchan))
    return vis, ok


def _finish(out: str, source: str, vis, ok, freqs, width, time, a1, a2, uvw, wcol) -> None:
    natw = (0.5 * (wcol[:, 0] + wcol[:, 3])).astype(np.float32)
    ok &= natw[:, None] > 0
    vis.flush()
    ok.flush()
    times, tidx = np.unique(time, return_inverse=True)
    small = dict(freqs=np.asarray(freqs, np.float64), chan_width=np.asarray(width, np.float64),
                 tidx=tidx.astype(np.int32), a1=np.asarray(a1, np.int32), a2=np.asarray(a2, np.int32),
                 uvw=np.asarray(uvw, np.float64), natw=natw, times=times)
    for k, v in small.items():
        np.save(os.path.join(out, f"{k}.npy"), v)
    with open(os.path.join(out, "source.txt"), "w") as f:
        f.write(source)


def convert_ms(path: str, out: str, data_column: str = "DATA") -> str:
    """Stokes-I set entry of one subband MS (only the XX and YY correlations are read)."""
    from casacore.tables import table
    with table(path, ack=False) as t:
        q = t.query("ANTENNA1 != ANTENNA2")
        try:
            cols = {c: q.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "TIME", "UVW", "WEIGHT")}
            nrow = q.nrows()
            nchan = int(_subtable(path, "SPECTRAL_WINDOW", "NUM_CHAN")[0])
            vis, ok = _open_outputs(out, nrow, nchan)
            xxyy = ([0, 0], [nchan - 1, 3], [1, 3])
            for r0 in range(0, nrow, READ_ROWS):
                n = min(READ_ROWS, nrow - r0)
                flag = q.getcolslice("FLAG", *xxyy, startrow=r0, nrow=n)
                ok[r0:r0 + n] = ~(flag[:, :, 0] | flag[:, :, 1])
                data = q.getcolslice(data_column, *xxyy, startrow=r0, nrow=n)
                vis[r0:r0 + n] = 0.5 * (data[:, :, 0] + data[:, :, 1])
        finally:
            q.close()
    _finish(out, path, vis, ok, _subtable(path, "SPECTRAL_WINDOW", "CHAN_FREQ")[0],
            _subtable(path, "SPECTRAL_WINDOW", "CHAN_WIDTH")[0], cols["TIME"], cols["ANTENNA1"],
            cols["ANTENNA2"], cols["UVW"], cols["WEIGHT"])
    return out


def convert_subband_data(d: Any, out: str) -> str:
    """Stokes-I set entry of an in-memory subband (``data.SubbandData``: vis/flag (nrow, nchan, 4) XX XY YX YY,
    weight (nrow, 4), uvw, antenna1/2, time, freqs), converted in row chunks."""
    a1, a2 = np.asarray(d.antenna1), np.asarray(d.antenna2)
    cross = np.flatnonzero(a1 != a2)
    nchan = len(d.freqs)
    vis, ok = _open_outputs(out, cross.size, nchan)
    for r0 in range(0, cross.size, READ_ROWS):
        rows = cross[r0:r0 + READ_ROWS]
        n = rows.size
        flag = np.asarray(d.flag[rows][:, :, [0, 3]])
        ok[r0:r0 + n] = ~(flag[:, :, 0] | flag[:, :, 1])
        data = np.asarray(d.vis[rows][:, :, [0, 3]])
        vis[r0:r0 + n] = 0.5 * (data[:, :, 0] + data[:, :, 1])
    freqs = np.asarray(d.freqs, np.float64)
    width = np.full(nchan, (freqs[-1] - freqs[0]) / (nchan - 1) if nchan > 1 else 0.0)
    _finish(out, getattr(d, "name", out), vis, ok, freqs, width, np.asarray(d.time)[cross], a1[cross], a2[cross],
            np.asarray(d.uvw)[cross], np.asarray(d.weight)[cross])
    return out


def prepare_stokes_i(inputs: Sequence[Union[str, Any]], set_dir: str, info: ArrayInfo, data_column: str = "DATA",
                     nproc: int = 8) -> List[str]:
    """Convert subband MS paths (in worker processes) or in-memory subbands (in threads) into the Stokes-I set
    ``set_dir`` (one subdirectory per subband plus the array metadata); returns the subband directories."""
    os.makedirs(set_dir, exist_ok=True)
    outs = [stokes_i_entry(set_dir, i) for i in range(len(inputs))]
    paths = [(i, str(x)) for i, x in enumerate(inputs) if isinstance(x, (str, os.PathLike))]
    arrays = [(i, x) for i, x in enumerate(inputs) if not isinstance(x, (str, os.PathLike))]
    if paths:
        with ProcessPoolExecutor(max(1, min(nproc, len(paths))), mp_context=get_context("spawn")) as pool:
            list(pool.map(convert_ms, [p for _, p in paths], [outs[i] for i, _ in paths],
                          [data_column] * len(paths)))
    if arrays:
        with ThreadPoolExecutor(max(1, min(nproc, len(arrays)))) as pool:
            list(pool.map(convert_subband_data, [d for _, d in arrays], [outs[i] for i, _ in arrays]))
    write_array_info(set_dir, info)
    return outs


def stokes_i_entry(set_dir: str, index: int) -> str:
    """Directory of the index-th subband (input order) of a Stokes-I set."""
    return os.path.join(set_dir, f"sb{index:02d}")


def write_array_info(set_dir: str, info: ArrayInfo) -> None:
    """The array metadata of a Stokes-I set (written last: the set is complete with it)."""
    with open(os.path.join(set_dir, INFO_FILE), "w") as f:
        json.dump(info.to_json(), f)


def load_stokes_i(set_dir: str) -> Tuple[List[Subband], ArrayInfo]:
    """Memory-map a Stokes-I set; subbands in frequency order with one integration index for all."""
    with open(os.path.join(set_dir, INFO_FILE)) as f:
        info = ArrayInfo.from_json(json.load(f))
    subbands = []
    for name in sorted(os.listdir(set_dir)):
        d = os.path.join(set_dir, name)
        if not os.path.isdir(d):
            continue
        arr = {k: np.load(os.path.join(d, f"{k}.npy")) for k in _SMALL + ("times",)}
        with open(os.path.join(d, "source.txt")) as f:
            source = f.read()
        subbands.append(Subband(path=source, vis=np.load(os.path.join(d, "vis.npy"), mmap_mode="r"),
                                ok=np.load(os.path.join(d, "ok.npy"), mmap_mode="r"), **arr))
    subbands.sort(key=lambda s: float(s.freqs[0]))
    # one integration index for all subbands (a subband may lack an integration)
    times = np.unique(np.round(np.concatenate([s.times for s in subbands]), 3))
    for s in subbands:
        s.tidx = np.searchsorted(times, np.round(s.times, 3))[s.tidx].astype(np.int32)
        s.times = times
    return subbands, info
