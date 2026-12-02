"""Assemble the data CASA's bandpass solve sees for one SPW.

Calibrater::genericGatherAndSolve iterates VI2 chunks; with combine='obs,scan,field' all chunks of
an SPW form one solution interval, but each chunk (here: each 10-s integration, which has its own
OBSERVATION_ID/SCAN_NUMBER after concat) becomes its own SolveDataBuffer.  The time-averaging layer
(AveragingTvi2) only averages within a chunk, i.e. nothing for single-integration chunks, so the
solver sums chi2 over all integrations separately (no averaging of data or model across time).

Per SolveDataBuffer::enforceSolveWeights only the parallel hands count; flagged samples get weight 0.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

PARALLEL_HANDS = (0, 3)  # XX, YY in (XX, XY, YX, YY)


def solve_rows(data: np.ndarray, model: np.ndarray, flag: np.ndarray, weight: np.ndarray,
               a1: np.ndarray, a2: np.ndarray, time: np.ndarray, time_centroid: np.ndarray) -> Dict[str, np.ndarray]:
    """Cross-correlation rows with their chunk (integration) index.

    data (nrow, nchan, 4); model (nrow, nchan) Stokes-I model (XX = YY); flag (nrow, nchan, 4);
    weight (nrow, 4).  Returns vis, model (n, nchan, 2) complex64, w (n, nchan, 2) float32 (0 where
    flagged), a1, a2, chunk (0 = first integration, the one GJones::guessPar uses) and the solution
    time (SDBList::aggregateTimeCentroid: TIME_CENTROID averaged with the rows' summed weights).
    """
    rows = np.where(a1 != a2)[0]
    hands = list(PARALLEL_HANDS)
    w = np.where(flag[rows][:, :, hands], 0.0, weight[rows][:, None, hands]).astype(np.float32)
    vis = np.where(w > 0, data[rows][:, :, hands], 0).astype(np.complex64)
    mdl = np.repeat(model[rows][:, :, None], 2, axis=2).astype(np.complex64)
    _, chunk = np.unique(time[rows], return_inverse=True)
    wrow = w.sum(axis=(1, 2), dtype=np.float64)
    # AveragingTvi2 keeps TIME_CENTROID only for rows whose channel-median weight is positive
    # (at least half the channels unflagged); otherwise the row's centroid becomes TIME.
    nchan = w.shape[1]
    n_ok = (w > 0).any(axis=2).sum(axis=1)
    keep_tc = 2 * n_ok >= nchan if nchan % 2 == 0 else 2 * n_ok > nchan
    tc = np.where(keep_tc, time_centroid[rows], time[rows])
    sol_time = float(np.sum(wrow * tc) / wrow.sum()) if wrow.sum() > 0 else float(np.mean(time[rows]))
    return {"vis": vis, "model": mdl, "w": w, "a1": a1[rows].astype(np.int64), "a2": a2[rows].astype(np.int64),
            "chunk": chunk, "time": sol_time}


def solution_time(w: np.ndarray, time: np.ndarray, time_centroid: np.ndarray) -> float:
    """SDBList::aggregateTimeCentroid for channel-major weights w (nchan, nrow, 2) (see solve_rows)."""
    return solution_time_from_rows(w.sum(axis=(0, 2), dtype=np.float64), (w > 0).any(axis=2).sum(axis=0),
                                   w.shape[0], time, time_centroid)


def solution_time_from_rows(wrow: np.ndarray, n_ok: np.ndarray, nchan: int, time: np.ndarray,
                            time_centroid: np.ndarray) -> float:
    """solution_time from per-row summed weights `wrow` and unflagged channel counts `n_ok`."""
    keep_tc = 2 * n_ok >= nchan if nchan % 2 == 0 else 2 * n_ok > nchan
    tc = np.where(keep_tc, time_centroid, time)
    return float(np.sum(wrow * tc) / wrow.sum()) if wrow.sum() > 0 else float(np.mean(time))
