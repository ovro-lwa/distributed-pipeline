"""Apply a bandpass table to per-subband MSs (replaces CASA applycal, calwt=False).

CASA (VisJones apply of a diagonal B Jones): V_ij[pq] -> V_ij[pq] / (J_ip conj(J_jq)) for the
correlations pq = XX, XY, YX, YY.  The solutions are taken at the single solution time
(interp=['nearest'] sets the time interpolation only).  In frequency CASA's default 'linear'
applies: amplitude and phase are interpolated over the unflagged solution channels (flat beyond
the ends), so flagged solution channels do not flag data; data are flagged only where an antenna
polarisation has no unflagged solution at all.  Checked against CASA applycal on 2026-12-02 data:
identical flags, |dV|/|V| median 1e-7 (float32).
The calibrated visibilities go to DATA of a copy of the subband MS (input for imaging), and the
applycal flags are added to FLAG of both MSs (production's later steps see them in FLAG).
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Tuple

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


def apply_to_subband(ms: str, out_ms: str, J: np.ndarray, bad: np.ndarray) -> int:
    """Write calibrated DATA to `out_ms` (a copy of `ms`) and the applycal flags to both MSs.

    Returns the number of newly flagged visibilities."""
    from casacore.tables import table
    t = table(ms, readonly=False, ack=False)
    data = t.getcol("DATA")
    flag = t.getcol("FLAG")
    before = int(flag.sum())
    a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
    calibrate(data, flag, a1, a2, J, bad)
    t.putcol("FLAG", flag)
    t.close()
    if os.path.exists(out_ms):
        shutil.rmtree(out_ms)
    shutil.copytree(ms, out_ms)
    o = table(out_ms, readonly=False, ack=False)
    o.putcol("DATA", data)
    o.close()
    return int(flag.sum()) - before
