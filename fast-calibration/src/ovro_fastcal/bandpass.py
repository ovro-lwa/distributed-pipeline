"""Replica of CASA 6.5 `bandpass(bandtype='B', solint='inf', combine=...)` for one SPW.

Follows casatools/src/code/synthesis/MeasurementComponents (CASA 6.5.5):
  * Calibrater::genericGatherAndSolve: one solution interval per SPW made of one SolveDataBuffer per
    integration (see solvedata.py); chi2, gradient and Hessian sum over all of them.
  * SolveDataBuffer::enforceSolveWeights(phandonly=True): cross-hand weights 0, flagged weights 0.
  * GJones::guessPar(SDBList): initial guess from the first SolveDataBuffer (first integration),
    LAST channel, refant baselines, once per SPW; the channels are then solved from last to first, each starting from the previous
    channel's solution (warm start; solveCPar is not reset between channels).
  * SolvableVisCal::verifyConstraints: per channel, antennas with < minblperant baselines
    (antenna pairs with summed weight > 0 over all integrations) removed iteratively; their
    parameters reset to 1 and flagged.
  * VisCalSolver2::solve: diagonal-Hessian gradient steps (lmfact = 2) + optStepSize2 parabolic
    line search; converged() after > 5 "small" chi2 changes; maxIter 50 -> not good.
  * getErrors: nDOF = max(2 (nWt - nParOK), 1), k2 = chi2/nDOF, err = 1/sqrt(hess/k2/2), with one
    empirical difference: for a multi-integration interval CASA's errors behave as if chi2 were
    sum_baseline |sum_integration w R|^2 (residuals added coherently in time).  Evidence: an
    integration duplicated as a second chunk leaves CASA's PARAMERR unchanged, and with this chi2
    the fast PARAMERR match CASA's to 0.2-1 % (median) on 2026-12-02 data, SNR flags differing in
    4 of 270336 solutions (the plain chi2 gives errors 2-2.3x smaller).
  * formSolveSNR / applySNRThreshold: SNR = |g|/err (9999999 if err == 0); OK &= SNR > minsnr.
  * keep1: CPARAM/FLAG/PARAMERR/SNR stored per channel; PARAMERR and SNR are NOT reset for a
    channel whose solve fails (they keep the previous channel's values, as in CASA).
The refant phase (SolvableVisJones::applyRefAnt) is applied afterwards by apply_refant().

Arithmetic follows CASA's types: parameters, residuals and products in single precision,
chi2 / gradient / Hessian sums in double.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numba
import numpy as np

DBL_MAX = np.finfo(np.float64).max
FLT_EPSILON = np.finfo(np.float32).eps


class _Chan:
    """Data of one channel: rows (baseline x integration) x 2 parallel-hand correlations."""

    def __init__(self, V, M, W, a1, a2, pair, npair):
        self.V = V          # (nrow, 2) complex64, zero where flagged
        self.M = M          # (nrow, 2) complex64
        self.W = W          # (nrow, 2) float32, 0 where flagged / not used
        self.a1 = a1
        self.a2 = a2
        self.pair = pair
        self.npair = npair


@numba.njit(cache=True)
def _chisq_kernel(par, V, M, W, a1, a2):
    """chi2 = sum w |g1 M conj(g2) - V|^2 (VisCalSolver2::chiSquare2) and the number of weighted samples."""
    chi = 0.0
    nwt = 0
    for i in range(V.shape[0]):
        for p in range(2):
            w = W[i, p]
            if w > 0:
                r = (par[a1[i], p] * M[i, p]) * np.conj(par[a2[i], p]) - V[i, p]
                chi += np.float64(w * (r.real * r.real + r.imag * r.imag))
                nwt += 1
    return chi, nwt


@numba.njit(cache=True)
def _gradhess_kernel(par, V, M, W, a1, a2, nant):
    """Gradient and diagonal Hessian per parameter (VisCalSolver2::accGradHess2)."""
    grad = np.zeros((nant, 2), np.complex128)
    hess = np.zeros((nant, 2), np.float64)
    for i in range(V.shape[0]):
        for p in range(2):
            w = W[i, p]
            if w > 0:
                g1 = par[a1[i], p]
                g2c = np.conj(par[a2[i], p])
                r = (g1 * M[i, p]) * g2c - V[i, p]
                d1 = M[i, p] * g2c
                d2 = g1 * M[i, p]
                grad[a1[i], p] += w * (r * np.conj(d1))
                hess[a1[i], p] += np.float64(w * (d1.real * d1.real + d1.imag * d1.imag))
                grad[a2[i], p] += w * (d2 * np.conj(r))
                hess[a2[i], p] += np.float64(w * (d2.real * d2.real + d2.imag * d2.imag))
    return grad, hess


@numba.njit(cache=True)
def _coherent_chisq_kernel(par, V, M, W, a1, a2, pair, npair):
    """sum over baselines of |sum over integrations of w R|^2 (residuals added coherently in time)."""
    acc = np.zeros((npair, 2), np.complex128)
    for i in range(V.shape[0]):
        for p in range(2):
            w = W[i, p]
            if w > 0:
                r = (par[a1[i], p] * M[i, p]) * np.conj(par[a2[i], p]) - V[i, p]
                acc[pair[i], p] += w * r
    chi = 0.0
    for j in range(npair):
        for p in range(2):
            chi += acc[j, p].real ** 2 + acc[j, p].imag ** 2
    return chi


def _chisq(par: np.ndarray, c: _Chan) -> Tuple[float, int]:
    return _chisq_kernel(par, c.V, c.M, c.W, c.a1, c.a2)


def _gradhess(par: np.ndarray, c: _Chan, nant: int) -> Tuple[np.ndarray, np.ndarray]:
    return _gradhess_kernel(par, c.V, c.M, c.W, c.a1, c.a2, nant)


def guess_par(Vlast: np.ndarray, Flast: np.ndarray, a1, a2, nant: int, refant: int) -> np.ndarray:
    """GJones::guessPar(SDBList) on the last channel. Vlast (nbl, 2), Flast (nbl, 2) flags."""
    rowok = (a1 != a2) & ~Flast[:, 0] & ~Flast[:, 1]
    antok = np.bincount(a1[rowok], minlength=nant) + np.bincount(a2[rowok], minlength=nant)
    g = refant
    if g < 0 or antok[g] < 1:
        g = int(np.argmax(antok >= 1))
    par = np.zeros((nant, 2), np.complex64)
    ampsum = np.float32(0.0)
    namp = 0
    sel = np.where(rowok & ((a1 == g) | (a2 == g)))[0]
    for irow in sel:                      # row order as CASA (float accumulation order)
        for p in range(2):
            v = Vlast[irow, p]
            amp = np.float32(abs(v))
            if amp > 0:
                if a1[irow] == g:
                    par[a2[irow], p] = np.conj(v)
                else:
                    par[a1[irow], p] = v
                ampsum = np.float32(ampsum + amp)
                namp += 1
    if namp > 0:
        ampave = np.float32(np.sqrt(np.float32(ampsum / np.float32(namp))))
        par = (par / np.complex64(ampave)).astype(np.complex64)
        par[g, :] = ampave
        par[np.abs(par) == 0] = ampave
    else:
        par[:] = 0.3
    return par


def _verify_constraints(W: np.ndarray, pair: np.ndarray, pa1: np.ndarray, pa2: np.ndarray, nant: int,
                        minblperant: int) -> np.ndarray:
    """Antennas kept for this channel. W (nrow, 2) channel weights; pair: row -> antenna-pair index."""
    blw = np.bincount(pair, W.sum(axis=1, dtype=np.float64), minlength=pa1.size)
    good_pair = blw > 0
    antok = np.ones(nant, bool)
    while True:
        gp = good_pair & antok[pa1] & antok[pa2]
        nbl = np.bincount(pa1[gp], minlength=nant) + np.bincount(pa2[gp], minlength=nant)
        bad = antok & (nbl < minblperant)
        if not bad.any():
            break
        antok &= ~bad
    return antok


def _opt_step(chi0: float, lastpar, dpar, c: _Chan) -> np.ndarray:
    """VisCalSolver2::optStepSize2; returns the rescaled dpar (par is reset to lastpar)."""
    def chi_at(f):
        return _chisq((dpar * np.complex64(f)) + lastpar, c)[0]
    step = 1.0
    x0 = chi0
    x1 = _chisq(lastpar + dpar, c)[0]
    if x1 < x0:
        x2 = chi_at(2.0 * step)
        while x2 < x1:
            step *= 2.0
            x1, x2 = x2, chi_at(2.0 * step)
    else:
        step *= 0.5
        x2 = x1
        x1 = chi_at(step)
        while x1 > x0:
            step *= 0.5
            x2 = x1
            x1 = chi_at(step)
    optn = x2 - x1
    optd = x0 - 2 * x1 + x2
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):   # CASA: double overflow -> inf
        optfactor = step * (1.5 - np.float64(optn) / np.float64(optd)) if abs(optd) > 0.0 else 0.0
    if optfactor > 0.0:
        dpar = (dpar * np.complex64(np.float32(optfactor))).astype(np.complex64)
    return dpar


def _solve_channel(par, parok, parerr, c: _Chan, nant: int, maxiter: int = 50):
    """VisCalSolver2::solve after verifyConstraints. Modifies par/parok/parerr in place.

    Returns (good, info)."""
    lastchi = DBL_MAX
    cvrg = 0
    it = 0
    grad = hess = None
    lastpar = par.copy()
    chi = 0.0
    while True:
        chi, nwt = _chisq(par, c)
        if chi == 0.0:
            return False, {"iter": it, "why": "chi0"}
        dchi = chi - lastchi
        # converged()
        conv = False
        f = dchi / chi
        if f <= 0.001:
            if abs(dchi) < 0.1 * chi:
                cvrg += 1
            if cvrg > 5:
                conv = True
        else:
            if abs(dchi) > 0.1 * chi:
                cvrg = 0
            else:
                cvrg = max(cvrg - 1, 0)
        if not conv:
            if dchi <= 0.0:
                lastchi = chi
                grad, hess = _gradhess(par, c, nant)
            else:
                par[:] = lastpar           # revert (grad/hess stay from the last good point)
            # solveGradHess
            ok = parok & (hess != 0.0)
            parok &= ok
            dpar = np.zeros_like(par)
            q = np.zeros_like(grad)
            q[ok] = grad[ok] / hess[ok]
            dpar[ok] = q[ok].astype(np.complex64)
            dpar = (dpar / np.complex64(2.0)).astype(np.complex64)
            dpar *= np.complex64(-1.0)
            lastpar = par.copy()
            dpar = _opt_step(chi, lastpar, dpar, c)
            par[:] = lastpar
            dpar[~parok] = 0
            par += dpar
        else:
            grad, hess = _gradhess(par, c, nant)
            ndof = max(2 * (nwt - int(np.count_nonzero(parok))), 1)
            chi = _coherent_chisq_kernel(par, c.V, c.M, c.W, c.a1, c.a2, c.pair, c.npair)
            k2 = chi / ndof
            parerr[:] = 0.0
            m = hess > 0.0
            parerr[m] = (1.0 / np.sqrt(hess[m] / k2 / 2.0)).astype(np.float32)
            return bool(parok.any()), {"iter": it, "chi2": chi, "nwt": nwt}
        if it == maxiter:
            return False, {"iter": it, "why": "maxiter"}
        it += 1


def solve_spw(V: np.ndarray, M: np.ndarray, W: np.ndarray, a1: np.ndarray, a2: np.ndarray, chunk: np.ndarray,
              nant: int, refant: int, minblperant: int = 4, minsnr: float = 3.0,
              maxiter: int = 50) -> Dict[str, np.ndarray]:
    """Solve one SPW.

    V, M: (nrow, nchan, 2) complex64 parallel hands of the cross-correlation rows of all integrations;
    W: (nrow, nchan, 2) float32 weights (0 = flagged); chunk: (nrow,) integration index (0 = first).
    Returns cparam (nant, nchan, 2) complex64, flag, paramerr, snr (before refant phasing) and
    per-channel solver info.
    """
    nrow, nchan, _ = V.shape
    a1 = a1.astype(np.int64)
    a2 = a2.astype(np.int64)
    W = W.astype(np.float32)
    V = np.where(W > 0, V, 0).astype(np.complex64)
    pairs, pair = np.unique(a1 * nant + a2, return_inverse=True)
    pa1, pa2 = pairs // nant, pairs % nant
    cpar = np.ones((nant, nchan, 2), np.complex64)
    ok_all = np.zeros((nant, nchan, 2), bool)
    err_all = np.zeros((nant, nchan, 2), np.float32)
    snr_all = np.zeros((nant, nchan, 2), np.float32)
    info = []
    first = chunk == 0
    par = guess_par(V[first, nchan - 1], W[first, nchan - 1] <= 0, a1[first], a2[first], nant, refant)
    parerr = np.zeros((nant, 2), np.float32)
    snr = np.zeros((nant, 2), np.float32)
    for ich in range(nchan - 1, -1, -1):
        Wc = np.ascontiguousarray(W[:, ich])
        antok = _verify_constraints(Wc, pair, pa1, pa2, nant, minblperant)
        parok = np.repeat(antok[:, None], 2, axis=1)
        par[~antok] = 1.0
        if antok.any():
            Wc = Wc * (antok[a1] & antok[a2])[:, None]
            c = _Chan(np.ascontiguousarray(V[:, ich]), np.ascontiguousarray(M[:, ich]), Wc, a1, a2, pair, pa1.size)
            good, inf = _solve_channel(par, parok, parerr, c, nant, maxiter)
        else:
            good, inf = False, {"why": "no antennas"}
        if good:
            snr = np.zeros((nant, 2), np.float32)
            m = parok & (parerr > 0)
            snr[m] = (np.abs(par[m]) / parerr[m]).astype(np.float32)
            snr[parok & ~(parerr > 0)] = 9999999.0
            parok &= snr > minsnr
        inf["good"] = good
        info.append(inf)
        cpar[:, ich] = par
        ok_all[:, ich] = parok
        err_all[:, ich] = parerr
        snr_all[:, ich] = snr
    return {"cparam": cpar, "flag": ~ok_all, "paramerr": err_all, "snr": snr_all, "info": info[::-1]}


def refant_choices(ant_xyz: np.ndarray, refant: int) -> np.ndarray:
    d2 = ((ant_xyz - ant_xyz[refant]) ** 2).sum(1)
    d2[refant] = DBL_MAX
    order = np.argsort(d2, kind="stable")
    return np.concatenate([[refant, refant], order])


def apply_refant(cparam: np.ndarray, flag: np.ndarray, ant_xyz: np.ndarray, refant: int) -> Tuple[np.ndarray, int]:
    """SolvableVisJones::applyRefAnt (flex mode) for one SPW with a single solution time.

    cparam/flag (nant, nchan, 2). Returns (new cparam, refant used)."""
    nant, nchan, npar = cparam.shape
    npol = 2 if (~flag[:, :, 1]).any() else 1
    used = -1
    for ch in refant_choices(ant_xyz, refant):
        if all((~flag[ch, :, p]).any() for p in range(npol)):
            used = int(ch)
            break
    if used < 0:
        return cparam, -1
    rB = cparam[used].copy()                 # (nchan, 2)
    rfl = flag[used].copy()
    amp = np.abs(rB)
    rfl |= amp < FLT_EPSILON
    rB[rfl] = 1.0
    amp[rfl] = 1.0
    rB = (rB / amp).astype(np.complex64)
    return (cparam / rB[None]).astype(np.complex64), used
