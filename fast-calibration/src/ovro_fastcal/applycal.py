"""Apply a bandpass table to per-subband MSs (replaces CASA applycal, calwt=False).

CASA (VisJones apply of a diagonal B Jones): V_ij[pq] -> V_ij[pq] / (J_ip conj(J_jq)) for the
correlations pq = XX, XY, YX, YY.  The solutions are taken at the single solution time
(interp=['nearest'] sets the time interpolation only).  In frequency CASA's default 'linear'
applies: amplitude and phase are interpolated over the unflagged solution channels (flat beyond
the ends), so flagged solution channels do not flag data; data are flagged only where an antenna
polarisation has no unflagged solution at all.  Checked against CASA applycal on 2026-12-02 data:
identical flags, |dV|/|V| median 1e-7 (float32).
The calibrated visibilities are kept as in-memory SubbandData (data.py) for the imager, optionally
also as a calibrated copy of the subband MS; the applycal flags are added to FLAG of the subband MS
(the delay step reads them there, as production's gaincal does after applycal).
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Optional, Tuple

import numpy as np

from . import data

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


def apply_to_subband(ms: str, spw_id: int, J: np.ndarray, bad: np.ndarray, out_dir: str,
                     calibrated_ms: Optional[str] = None) -> int:
    """Calibrate one subband MS.

    Writes the calibrated visibilities as a SubbandData directory `out_dir` (RAM disk, read by the
    imager), adds the applycal flags to FLAG of `ms` (read later by the delay step), and with
    `calibrated_ms` also writes a copy of `ms` whose DATA holds the calibrated visibilities.
    Returns the number of newly flagged visibilities."""
    from casacore.tables import table
    sb = data.SubbandData.from_ms(ms, spw_id)
    before = int(sb.flag.sum())
    vis = np.array(sb.vis)
    flag = np.array(sb.flag)
    calibrate(vis, flag, sb.antenna1, sb.antenna2, J, bad)
    t = table(ms, readonly=False, ack=False)
    t.putcol("FLAG", flag)
    t.close()
    sb.vis, sb.flag, sb.calibrated = vis, flag, True
    sb.extra["ms"] = ms
    sb.save(out_dir)
    if calibrated_ms:
        if os.path.exists(calibrated_ms):
            shutil.rmtree(calibrated_ms)
        shutil.copytree(ms, calibrated_ms)
        o = table(calibrated_ms, readonly=False, ack=False)
        o.putcol("DATA", vis)
        o.close()
    return int(flag.sum()) - before
