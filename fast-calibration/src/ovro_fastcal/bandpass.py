"""Replica of CASA 6.5 `bandpass(bandtype='B', solint='inf', combine=...)` for one SPW.

Follows casatools/src/code/synthesis/MeasurementComponents (CASA 6.5.5):
  * Calibrater::genericGatherAndSolve: one solution interval per SPW; data time-averaged first
    (AveragingTvi2, weights from WEIGHT; flagged samples skipped; model averaged with the same
    weights) -> inputs of solve_spw are those averages and the summed weights.
  * SolveDataBuffer::enforceSolveWeights(phandonly=True): cross-hand weights 0, flagged weights 0.
  * GJones::guessPar(SDBList): initial guess from the LAST channel's refant baselines, once per
    SPW; the channels are then solved from last to first, each starting from the previous
    channel's solution (warm start; solveCPar is not reset between channels).
  * SolvableVisCal::verifyConstraints: per channel, antennas with < minblperant baselines
    (weight > 0) removed iteratively; their parameters reset to 1 and flagged.
  * VisCalSolver2::solve: diagonal-Hessian gradient steps (lmfact = 2) + optStepSize2 parabolic
    line search; converged() after > 5 "small" chi2 changes; maxIter 50 -> not good.
  * getErrors: nDOF = max(2 (nWt - nParOK), 1), k2 = chi2/nDOF, err = 1/sqrt(hess/k2/2).
  * formSolveSNR / applySNRThreshold: SNR = |g|/err (9999999 if err == 0); OK &= SNR > minsnr.
  * keep1: CPARAM/FLAG/PARAMERR/SNR stored per channel; PARAMERR and SNR are NOT reset for a
    channel whose solve fails (they keep the previous channel's values, as in CASA).
The refant phase (SolvableVisJones::applyRefAnt) is applied afterwards by apply_refant().

Arithmetic follows CASA's types: parameters, residuals and products in single precision,
chi2 / gradient / Hessian sums in double.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

DBL_MAX = np.finfo(np.float64).max
FLT_EPSILON = np.finfo(np.float32).eps


class _Chan:
    """Data of one channel: rows (baselines) x 2 parallel-hand correlations."""

    def __init__(self, V, M, W, a1, a2):
        self.V = V          # (nbl, 2) complex64, zero where flagged
        self.M = M          # (nbl, 2) complex64
        self.W = W          # (nbl, 2) float32, 0 where flagged / not used
        self.a1 = a1
        self.a2 = a2


def _residual(par: np.ndarray, c: _Chan):
    """R = J1 M J2^H - V for the diagonal parallel hands; par (nant, 2) complex64."""
    g1 = par[c.a1]
    g2c = np.conj(par[c.a2])
    R = (g1 * c.M) * g2c - c.V
    return R, g1, g2c


def _chisq(R: np.ndarray, W: np.ndarray) -> Tuple[float, int]:
    m = W > 0
    chi = np.sum((W * (R.real * R.real + R.imag * R.imag))[m], dtype=np.float64)
    return float(chi), int(np.count_nonzero(m))


def _gradhess(R, g1, g2c, c: _Chan, nant: int):
    W = c.W
    dR1 = c.M * g2c                      # dV/dg1
    dR2 = g1 * c.M                       # dV/dg2*
    t1 = W * (R * np.conj(dR1))
    t2 = W * (dR2 * np.conj(R))
    h1 = W * (dR1.real ** 2 + dR1.imag ** 2)
    h2 = W * (dR2.real ** 2 + dR2.imag ** 2)
    grad = np.zeros((nant, 2), np.complex128)
    hess = np.zeros((nant, 2), np.float64)
    for p in range(2):
        grad[:, p].real = (np.bincount(c.a1, t1[:, p].real.astype(np.float64), nant)
                           + np.bincount(c.a2, t2[:, p].real.astype(np.float64), nant))
        grad[:, p].imag = (np.bincount(c.a1, t1[:, p].imag.astype(np.float64), nant)
                           + np.bincount(c.a2, t2[:, p].imag.astype(np.float64), nant))
        hess[:, p] = (np.bincount(c.a1, h1[:, p].astype(np.float64), nant)
                      + np.bincount(c.a2, h2[:, p].astype(np.float64), nant))
    return grad, hess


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


def _verify_constraints(W: np.ndarray, a1, a2, nant: int, minblperant: int):
    blw = W.sum(axis=1)                   # (nbl,) cross-hand weights already 0
    good_bl = blw > 0
    antok = np.ones(nant, bool)
    while True:
        gb = good_bl & antok[a1] & antok[a2]
        nbl = np.bincount(a1[gb], minlength=nant) + np.bincount(a2[gb], minlength=nant)
        bad = antok & (nbl < minblperant)
        if not bad.any():
            break
        antok &= ~bad
    return antok


def _opt_step(chi0: float, lastpar, dpar, c: _Chan) -> np.ndarray:
    """VisCalSolver2::optStepSize2; returns the rescaled dpar (par is reset to lastpar)."""
    def chi_at(f):
        p = (dpar * np.complex64(f)) + lastpar
        return _chisq(_residual(p, c)[0], c.W)[0]
    step = 1.0
    x0 = chi0
    x1 = _chisq(_residual(lastpar + dpar, c)[0], c.W)[0]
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
    optfactor = step * (1.5 - optn / optd) if abs(optd) > 0.0 else 0.0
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
        R, g1, g2c = _residual(par, c)
        chi, nwt = _chisq(R, c.W)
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
                grad, hess = _gradhess(R, g1, g2c, c, nant)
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
            grad, hess = _gradhess(R, g1, g2c, c, nant)
            ndof = max(2 * (nwt - int(np.count_nonzero(parok))), 1)
            k2 = chi / ndof
            parerr[:] = 0.0
            m = hess > 0.0
            parerr[m] = (1.0 / np.sqrt(hess[m] / k2 / 2.0)).astype(np.float32)
            return bool(parok.any()), {"iter": it, "chi2": chi, "nwt": nwt}
        if it == maxiter:
            return False, {"iter": it, "why": "maxiter"}
        it += 1


def solve_spw(V: np.ndarray, M: np.ndarray, W: np.ndarray, a1: np.ndarray, a2: np.ndarray,
              nant: int, refant: int, minblperant: int = 4, minsnr: float = 3.0,
              maxiter: int = 50, warm_start: bool = True) -> Dict[str, np.ndarray]:
    """Solve one SPW. V, M: (nbl, nchan, 2) complex64 time-averaged parallel hands; W (nbl, nchan, 2)
    float32 summed weights (0 = flagged). Rows must be cross-correlations.

    Returns cparam (nant, nchan, 2) complex64, flag, paramerr, snr (before refant phasing)."""
    nbl, nchan, _ = V.shape
    a1 = a1.astype(np.int64)
    a2 = a2.astype(np.int64)
    W = W.astype(np.float32)
    V = np.where(W > 0, V, 0).astype(np.complex64)
    cpar = np.ones((nant, nchan, 2), np.complex64)
    ok_all = np.zeros((nant, nchan, 2), bool)
    err_all = np.zeros((nant, nchan, 2), np.float32)
    snr_all = np.zeros((nant, nchan, 2), np.float32)
    info = []
    par = guess_par(V[:, nchan - 1], W[:, nchan - 1] <= 0, a1, a2, nant, refant)
    parerr = np.zeros((nant, 2), np.float32)
    snr = np.zeros((nant, 2), np.float32)
    for ich in range(nchan - 1, -1, -1):
        if not warm_start:
            par = guess_par(V[:, ich], W[:, ich] <= 0, a1, a2, nant, refant)
        Wc = np.ascontiguousarray(W[:, ich])
        antok = _verify_constraints(Wc, a1, a2, nant, minblperant)
        parok = np.repeat(antok[:, None], 2, axis=1)
        par[~antok] = 1.0
        if antok.any():
            Wc = Wc * (antok[a1] & antok[a2])[:, None]
            c = _Chan(np.ascontiguousarray(V[:, ich]), np.ascontiguousarray(M[:, ich]), Wc, a1, a2)
            good, inf = _solve_channel(par, parok, parerr, c, nant, maxiter)
        else:
            good, inf = False, {"why": "no ants"}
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
    return {"cparam": cpar, "flag": ~ok_all, "paramerr": err_all, "snr": snr_all,
            "info": info[::-1]}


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
