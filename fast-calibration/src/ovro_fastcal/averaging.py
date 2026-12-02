"""Time averaging of data and model before the bandpass solve.

CASA (Calibrater::genericGatherAndSolve -> CalSolVi2Organizer::addTimeAve, AveragingTvi2) averages
each baseline over the whole solution interval (solint='inf', combine='obs,scan,field') before
solving: for every (correlation, channel) the unflagged samples are averaged with weight WEIGHT
(no WEIGHT_SPECTRUM in OVRO-LWA data), the model is averaged with the same weights, the output
weight is the sum of the weights, and an element is flagged only if all its samples are flagged.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

PARALLEL_HANDS = (0, 3)  # XX, YY in the (XX, XY, YX, YY) correlation order


def baseline_index(a1: np.ndarray, a2: np.ndarray, nant: int) -> np.ndarray:
    return a1.astype(np.int64) * nant + a2.astype(np.int64)


def time_average(data: np.ndarray, model: np.ndarray, flag: np.ndarray, weight: np.ndarray,
                 a1: np.ndarray, a2: np.ndarray, nant: int) -> Dict[str, np.ndarray]:
    """Average the parallel hands of all rows per baseline (autocorrelations dropped).

    data (nrow, nchan, 4) complex; model (nrow, nchan) complex (Stokes-I point-source model,
    XX = YY); flag (nrow, nchan, 4) bool; weight (nrow, 4) float.
    Returns per cross baseline: vis, model (nbl, nchan, 2) complex64, wsum (nbl, nchan, 2) float32,
    a1, a2 (nbl,).
    """
    cross = np.where(a1 != a2)[0]
    bl = baseline_index(a1[cross], a2[cross], nant)
    order = np.argsort(bl, kind="stable")
    rows = cross[order]
    bls = bl[order]
    starts = np.r_[0, np.where(np.diff(bls) != 0)[0] + 1]
    ubl = bls[starts]
    nbl, nchan = ubl.size, data.shape[1]
    vis = np.zeros((nbl, nchan, 2), np.complex64)
    mod = np.zeros((nbl, nchan, 2), np.complex64)
    wsum = np.zeros((nbl, nchan, 2), np.float32)
    m = model[rows]
    for k, c in enumerate(PARALLEL_HANDS):
        wk = np.where(flag[rows, :, c], 0.0, weight[rows, c][:, None]).astype(np.float64)
        ws = np.add.reduceat(wk, starts, axis=0)
        vs = np.add.reduceat(wk * data[rows, :, c], starts, axis=0)
        ms = np.add.reduceat(wk * m, starts, axis=0)
        good = ws > 0
        vs[good] /= ws[good]
        ms[good] /= ws[good]
        vis[:, :, k] = vs
        mod[:, :, k] = ms
        wsum[:, :, k] = ws
    return {"vis": vis, "model": mod, "wsum": wsum,
            "a1": (ubl // nant).astype(np.int32), "a2": (ubl % nant).astype(np.int32)}
