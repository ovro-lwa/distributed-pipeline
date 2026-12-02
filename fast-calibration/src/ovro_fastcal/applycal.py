"""Apply a bandpass table to per-subband MSs (replaces CASA applycal, calwt=False).

CASA (VisJones apply of a diagonal B Jones): V_ij[pq] -> V_ij[pq] / (J_ip conj(J_jq)) for the
correlations pq = XX, XY, YX, YY.  The solutions are taken at the single solution time
(interp=['nearest'] sets the time interpolation only).  In frequency CASA's default 'linear'
applies: amplitude and phase are interpolated over the unflagged solution channels (flat beyond
the ends), so flagged solution channels do not flag data; data are flagged only where an antenna
polarisation has no unflagged solution at all.  Checked against CASA applycal on 2026-12-02 data:
identical flags, |dV|/|V| median 1e-7 (float32).
The preparation step leaves each subband's flagged, uncalibrated visibilities as a SubbandData
directory (data.py) on the RAM disk; apply_to_subband_data calibrates it in place (memory-mapped),
so the imager reads calibrated data without another pass over the MS.  Optionally a calibrated copy
of the subband MS is written as well.  The applycal flags are added to FLAG of the
subband MS (the delay step reads them there, as production's gaincal does after applycal).
`calibrate` (numpy) defines the operation; cpu_kernels.apply_bandpass does the same in one pass.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)
CORRELATIONS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _interp_ampphase(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    amp = np.interp(x, xp, np.abs(fp))
    ph = np.interp(x, xp, np.unwrap(np.angle(fp)))
    return amp * np.exp(1j * ph)


def jones_at(cparam: np.ndarray, flag: np.ndarray, sol_freq: np.ndarray,
             freq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gains at the data channels and the mask of unusable gains.

    cparam, flag: (nant, nchan_sol, 2); returns J (nant, nchan, 2) complex64, bad (nant, nchan, 2).
    """
    nant = cparam.shape[0]
    J = np.ones((nant, freq.size, 2), np.complex64)
    bad = np.zeros((nant, freq.size, 2), bool)
    same = sol_freq.size == freq.size and np.allclose(sol_freq, freq)
    for a in range(nant):
        for p in range(2):
            ok = ~flag[a, :, p]
            if not ok.any():
                bad[a, :, p] = True
                continue
            if same and ok.all():
                J[a, :, p] = cparam[a, :, p]
            else:
                J[a, :, p] = _interp_ampphase(freq, sol_freq[ok], cparam[a, ok, p])
    return J, bad


def calibrate(data: np.ndarray, flag: np.ndarray, a1: np.ndarray, a2: np.ndarray, J: np.ndarray,
              bad: np.ndarray) -> None:
    """In place: data[:, :, k] /= J[a1, :, p] conj(J[a2, :, q]); flag where either gain is bad."""
    for k, (p, q) in enumerate(CORRELATIONS):
        g = J[a1, :, p] * np.conj(J[a2, :, q])
        data[:, :, k] = (data[:, :, k] / g).astype(data.dtype)
        flag[:, :, k] |= bad[a1, :, p] | bad[a2, :, q]


def apply_to_subband_data(data_dir: str, ms: str, J: np.ndarray, bad: np.ndarray,
                          calibrated_ms: Optional[str] = None, ms_files: Sequence[str] = ()) -> int:
    """Calibrate the SubbandData directory `data_dir` (uncalibrated, written by the preparation step) in place.

    Also adds the new flags to FLAG of the subband MS `ms` (only if there are any) and with
    `calibrated_ms` writes a copy of `ms` whose DATA holds the calibrated visibilities.  A subband MS of the
    direct preparation holds only the first integration (prepare.write_first_integration_ms): its rows get
    their flags, and the calibrated MS is built from the input files `ms_files` instead.
    Returns the number of newly flagged visibilities."""
    import json
    from casacore.tables import table
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    if meta.get("calibrated"):
        raise RuntimeError(f"{data_dir} is already calibrated")
    from .cpu_kernels import apply_bandpass
    vis = np.load(os.path.join(data_dir, "vis.npy"), mmap_mode="r+")
    flag = np.load(os.path.join(data_dir, "flag.npy"), mmap_mode="r+")
    a1 = np.load(os.path.join(data_dir, "antenna1.npy"))
    a2 = np.load(os.path.join(data_dir, "antenna2.npy"))
    new = apply_bandpass(np.asarray(vis), np.asarray(flag), a1, a2, J.astype(np.complex64), bad)
    vis.flush()
    flag.flush()
    from . import prepare
    if new:
        prepare.write_ms_flags(ms, np.asarray(flag))
    meta["calibrated"] = True
    meta.setdefault("extra", {})["ms"] = ms
    with open(os.path.join(data_dir, "meta.json"), "w") as f:
        json.dump(meta, f)
    if calibrated_ms:
        if os.path.exists(calibrated_ms):
            shutil.rmtree(calibrated_ms)
        with table(ms, ack=False) as t:
            complete = t.nrows() == vis.shape[0]
        if complete:
            shutil.copytree(ms, calibrated_ms)
            o = table(calibrated_ms, readonly=False, ack=False)
            o.putcol("DATA", np.asarray(vis))
            o.close()
        else:
            if not ms_files:
                raise ValueError(f"{ms} holds {vis.shape[0]} rows only in part: the input files are needed "
                                 "to write the calibrated MS")
            cols = {"data": vis, "flag": flag, "uvw": np.load(os.path.join(data_dir, "uvw.npy")),
                    "flag_row": np.load(os.path.join(data_dir, "flag_row.npy")),
                    "phase_dir": prepare.read_phase_centre(ms)}
            prepare.write_full_ms(ms_files, calibrated_ms, cols)
    return new
