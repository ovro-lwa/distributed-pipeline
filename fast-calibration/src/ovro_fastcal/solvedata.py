"""The data CASA's bandpass solve sees for one SPW.

Calibrater::genericGatherAndSolve builds a VI2 from CalSolVi2Organizer layers (CASA 6.5.5 source,
casatools/src/code/synthesis/MeasurementComponents and msvis/MSVis):

  * Disk layer (CalSolVi2Organizer::addDiskIO / deriveVI2Sort): with combine='obs,scan,field' the sort
    columns are ARRAY_ID, DATA_DESC_ID, TIME, FIELD_ID and solint='inf' gives an infinite interval
    (SolvableVisCal::reParseSolintForVI2: DBL_MAX), so each SPW is one chunk holding all integrations
    (one solution interval per SPW).
  * Calibrating layer (CalibratingVi2.cc, CalSolvingVi2): WEIGHT_SPECTRUM from SIGMA
    (resetWeightsUsingSigma: 1/SIGMA^2, not the WEIGHT column; weights_from_sigma), then
    VisEquation::collapse2, which for a
    normalizable term (B) calls divideCorrByModel per integration: for every unflagged sample with
    |M| > 0, V := V/M (double-precision division, rounded to single), W := W |M|^2 (single precision),
    M := 1; flagged samples get W := 0.  The row WEIGHT becomes the channel median of W per
    correlation (partialMedians, even count: mean of the two middle values).
  * Time-averaging layer (CalSolVi2Organizer::addTimeAve; B is normalizable, so preavg = DBL_MAX and
    the averaging time is the infinite solint): AveragingTvi2/VbAvg averages each baseline over all
    integrations of the chunk: V = sum W V / sum W, W = sum W (single-precision accumulation in time
    order), flag = AND over the integrations; TIME_CENTROID = weighted mean with the row weights
    sum_corr WEIGHT (VbAvg::accumulateRowData / finalizeRowData).
  * One SolveDataBuffer per SPW; enforceSolveWeights(phandonly=True) zeroes the cross-hand weights; the
    solution TIME is SDBList::aggregateTimeCentroid, the TIME_CENTROID of the averaged rows weighted by
    their summed weights.

The chi2 of the averaged V/M differs from the per-integration chi2 sum_t w |V - g M g*|^2 only by a
constant, so gradient and Hessian are the same; but CASA's convergence test, the initial guess
(GJones::guessPar on the averaged V/M of the last channel) and PARAMERR (chi2 of the averaged data,
nDOF = 2 (nWt - nParOK) with nWt counting the averaged samples) follow the averaged data.

Model visibilities that are exactly zero (never the case for a sky model of point sources) would keep
their data undivided in CASA; here such samples get weight 0.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

PARALLEL_HANDS = (0, 3)  # XX, YY in (XX, XY, YX, YY)


def baseline_slots(a1: np.ndarray, a2: np.ndarray, time: np.ndarray, nant: int,
                   selected: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows of each integration per baseline.

    Returns pa1, pa2 (npair,): the antennas of the averaged rows, in the order the baselines first
    appear (VbAvg's BaselineIndex: rows of the first integration, then new baselines of later ones),
    and slot (nint, npair) int64: the row of integration t (time order) of each baseline, -1 if absent
    or not selected (`selected`: rows inside the uvrange selection; default all)."""
    a1 = np.asarray(a1, np.int64)
    a2 = np.asarray(a2, np.int64)
    rows = np.arange(a1.size)
    if selected is not None:
        rows = rows[np.asarray(selected, bool)]
    _, tint = np.unique(np.asarray(time), return_inverse=True)
    nint = int(tint.max()) + 1 if tint.size else 0
    rows = rows[np.lexsort((rows, tint[rows]))]          # time order, then row order
    pairs, first, pair = np.unique(a1[rows] * nant + a2[rows], return_index=True, return_inverse=True)
    rank = np.empty(pairs.size, np.int64)
    rank[np.argsort(first, kind="stable")] = np.arange(pairs.size)
    slot = np.full((nint, pairs.size), -1, np.int64)
    slot[tint[rows], rank[pair]] = rows
    ordered = pairs[np.argsort(first, kind="stable")]
    return ordered // nant, ordered % nant, slot


def weights_from_sigma(sigma: np.ndarray) -> np.ndarray:
    """VisBufferImpl2::resetWeightsUsingSigma: 1.0f / square(SIGMA) in single precision, 0 for SIGMA <= 0."""
    s = np.asarray(sigma, np.float32)
    with np.errstate(divide="ignore"):
        return np.where(s > 0, np.float32(1.0) / (s * s), np.float32(0.0)).astype(np.float32)


def divide_by_model(xp, V, M, W):
    """VisEquation::divideCorrByModel for the parallel hands.

    V (..., 2) complex64, M (...) complex64 Stokes-I model (the same in both hands), W (..., 2) float32
    with 0 for flagged samples.  Returns (V/M, W |M|^2), both 0 where W = 0 or M = 0."""
    A = xp.abs(M).astype(xp.float32)
    ok = (W > 0) & (A > 0)[..., None]
    q = (V.astype(xp.complex128) / M.astype(xp.complex128)[..., None]).astype(xp.complex64)
    Vm = xp.where(ok, q, xp.complex64(0))
    Wm = xp.where(ok, W * (A * A)[..., None], xp.float32(0)).astype(xp.float32)
    return Vm, Wm


def time_average(xp, V, W, slot):
    """VbAvg over the integrations of a chunk, for several SPWs at once.

    V (nb, nrow, 2) complex64 and W (nb, nrow, 2) float32 after divide_by_model; slot (nb, nint, npair)
    from baseline_slots.  Returns V_avg (nb, npair, 2) complex64 (0 where the summed weight is 0) and
    W_avg (nb, npair, 2) float32.  Single-precision sums in time order as
    VbAvg::accumulateElementForCube; zero-weight samples add exact zeros."""
    nb, nint, npair = slot.shape
    acc_re = xp.zeros((nb, npair, 2), xp.float32)
    acc_im = xp.zeros((nb, npair, 2), xp.float32)
    wsum = xp.zeros((nb, npair, 2), xp.float32)
    b = xp.arange(nb)[:, None]
    for t in range(nint):
        r = slot[:, t]
        present = (r >= 0)[..., None]
        rr = xp.maximum(r, 0)
        w = xp.where(present, W[b, rr], xp.float32(0))
        v = V[b, rr]
        acc_re += v.real * w
        acc_im += v.imag * w
        wsum += w
    pos = wsum > 0
    den = xp.where(pos, wsum, xp.float32(1))
    out = xp.zeros((nb, npair, 2), xp.complex64)
    out.real = xp.where(pos, acc_re / den, xp.float32(0))
    out.imag = xp.where(pos, acc_im / den, xp.float32(0))
    return out, wsum


def channel_median(xp, W, axis: int = 0):
    """casacore partialMedians(..., takeEvenMean=True) along `axis`, in single precision."""
    s = xp.sort(W, axis=axis)
    n = W.shape[axis]
    hi = xp.take(s, n // 2, axis=axis)
    if n % 2:
        return hi
    lo = xp.take(s, n // 2 - 1, axis=axis)
    return ((lo + hi) * xp.float32(0.5)).astype(xp.float32)


def constant_median(weight: np.ndarray, n_ok: np.ndarray, nchan: int) -> np.ndarray:
    """channel_median of a weight that is `weight` in `n_ok` unflagged channels and 0 in the others."""
    weight = np.asarray(weight, np.float32)
    nflag = nchan - np.asarray(n_ok)
    if nchan % 2:
        return np.where(nchan // 2 >= nflag, weight, np.float32(0)).astype(np.float32)
    lo = np.where(nchan // 2 - 1 >= nflag, weight, np.float32(0))
    hi = np.where(nchan // 2 >= nflag, weight, np.float32(0))
    return ((lo + hi) * np.float32(0.5)).astype(np.float32)


def averaged_time_centroid(time: np.ndarray, time_centroid: np.ndarray, row_flagged: np.ndarray,
                           row_weight: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """TIME_CENTROID of each averaged baseline (VbAvg::initializeBaseline, accumulateRowData,
    finalizeRowData).

    row_flagged (nrow,): every correlation and channel flagged; row_weight (nrow,) float64: sum over the
    correlations of the row WEIGHT after divideCorrByModel.  A fully flagged row is skipped once the
    accumulation holds unflagged data; while it holds only flagged rows, they count with weight 1."""
    nint, npair = slot.shape
    tfirst = np.zeros(npair)
    started = np.zeros(npair, bool)
    accflag = np.ones(npair, bool)
    count = np.zeros(npair, np.int64)
    norm = np.zeros(npair)
    tcacc = np.zeros(npair)
    for t in range(nint):
        r = slot[t]
        present = r >= 0
        rr = np.maximum(r, 0)
        new = present & ~started
        tfirst[new] = time[rr][new]
        started |= present
        rf = row_flagged[rr]
        use = present & ~(~accflag & rf)
        change = use & ((accflag != rf) | (count == 0))
        accnew = accflag & rf
        wuse = np.where(accnew, 1.0, row_weight[rr])
        wtc = (time_centroid[rr] - tfirst) * wuse
        count = np.where(use, np.where(change, 1, count + 1), count)
        norm = np.where(use, np.where(change, 0.0, norm) + wuse, norm)
        tcacc = np.where(use, np.where(change, wtc, tcacc + wtc), tcacc)
        accflag = np.where(use, accnew, accflag)
    weight = np.where(norm == 0, count, norm).astype(np.float64)
    return np.where(count > 0, tcacc / np.where(weight == 0, 1.0, weight), 0.0) + tfirst


def pair_weight_sums(xp, w_by_chan):
    """partialSums of the averaged rows' solve weights over correlation and channel, in single precision
    and memory order (channel-major; the zeroed cross hands add nothing): w_by_chan (nchan, ..., 2)."""
    acc = xp.zeros(w_by_chan.shape[1:-1], xp.float32)
    for c in range(w_by_chan.shape[0]):
        acc = acc + w_by_chan[c, ..., 0]
        acc = acc + w_by_chan[c, ..., 1]
    return acc


def solution_time(pair_weight: np.ndarray, pair_centroid: np.ndarray, fallback: float) -> float:
    """SDBList::aggregateTimeCentroid: the averaged rows' TIME_CENTROIDs weighted by their summed solve
    weights (pair_weight_sums); `fallback` (the aggregate TIME) if there are none.  Sequential double
    sums in row order, as casacore's sum() (the products are ~5e9 s x weight, so the summation order
    matters at the 1e-4 s level)."""
    w = np.asarray(pair_weight, np.float32).astype(np.float64)
    if not w.size:
        return float(fallback)
    tot = np.cumsum(w)[-1]
    return float(np.cumsum(w * pair_centroid)[-1] / tot) if tot > 0 else float(fallback)


def row_weight(wmed_parallel: np.ndarray, wmed_cross: np.ndarray) -> np.ndarray:
    """Row weight of the averaging layer: sum over XX, XY, YX, YY of the channel-median WEIGHT."""
    return (wmed_parallel[:, 0].astype(np.float64) + wmed_cross[:, 0] + wmed_cross[:, 1]
            + wmed_parallel[:, 1])


def average_spw(data: np.ndarray, model: np.ndarray, flag: np.ndarray, weight: np.ndarray, a1: np.ndarray,
                a2: np.ndarray, time: np.ndarray, time_centroid: np.ndarray, nant: int,
                chan_block: int = 16) -> Dict[str, np.ndarray]:
    """CASA's solve data of one SPW from MS columns (host, numpy; the CPU solver path).

    data (nrow, nchan, 4); model (nrow, nchan) Stokes-I model; flag (nrow, nchan, 4) (rows outside the
    uvrange selection flagged); weight (nrow, 4): the solve weights, weights_from_sigma(SIGMA) as CASA.
    Autocorrelations are excluded.  Returns vis, model
    (npair, nchan, 2) complex64, w (npair, nchan, 2) float32, a1, a2 (npair,) and the solution time."""
    rows = np.nonzero(np.asarray(a1) != np.asarray(a2))[0]
    pa1, pa2, slot = baseline_slots(a1[rows], a2[rows], time[rows], nant)
    nrow, nchan = rows.size, data.shape[1]
    npair = pa1.size
    hands = list(PARALLEL_HANDS)
    vis = np.empty((npair, nchan, 2), np.complex64)
    wavg = np.empty((npair, nchan, 2), np.float32)
    wpar = np.empty((nchan, nrow, 2), np.float32)
    wsel = weight[rows][:, None, hands].astype(np.float32)
    for c0 in range(0, nchan, chan_block):
        c1 = min(nchan, c0 + chan_block)
        W = np.where(flag[rows, c0:c1][:, :, hands], np.float32(0), wsel).astype(np.float32)
        V = data[rows, c0:c1][:, :, hands].astype(np.complex64)
        Vm, Wm = divide_by_model(np, V, model[rows, c0:c1].astype(np.complex64), W)
        wpar[c0:c1] = Wm.transpose(1, 0, 2)
        for c in range(c1 - c0):
            v, w = time_average(np, Vm[None, :, c], Wm[None, :, c], slot[None])
            vis[:, c0 + c] = v[0]
            wavg[:, c0 + c] = w[0]
    fl = flag[rows]
    wcross = np.stack([constant_median(weight[rows, k], (~fl[:, :, k]).sum(axis=1), nchan) for k in (1, 2)],
                      axis=1)
    wrow = row_weight(channel_median(np, wpar, axis=0), wcross)
    tc = averaged_time_centroid(time[rows], time_centroid[rows], fl.all(axis=(1, 2)), wrow, slot)
    sol_time = solution_time(pair_weight_sums(np, wavg.transpose(1, 0, 2)), tc, float(np.mean(time[rows])))
    return {"vis": vis, "model": np.ones((npair, nchan, 2), np.complex64), "w": wavg,
            "a1": pa1, "a2": pa2, "time": sol_time}
