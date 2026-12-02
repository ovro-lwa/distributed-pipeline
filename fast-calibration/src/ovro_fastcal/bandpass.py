"""Replica of CASA 6.5 `bandpass(bandtype='B', solint='inf', combine=...)` for one SPW.

Follows casatools/src/code/synthesis/MeasurementComponents (CASA 6.5.5):
  * Calibrater::genericGatherAndSolve: one solution interval per SPW, one SolveDataBuffer holding the
    model-divided, time-averaged data of all integrations (solvedata.py), model 1.
  * SolveDataBuffer::enforceSolveWeights(phandonly=True): cross-hand weights 0, flagged weights 0.
  * GJones::guessPar(SDBList): initial guess from the (only) SolveDataBuffer, LAST channel, refant
    baselines, once per SPW; the channels are then solved from last to first (Calibrater.cc: `for
    (ich=nChanSol-1; ich>-1; --ich)`), each starting from the previous channel's solution: solveCPar is
    shared by the channels and only verifyConstraints resets the parameters of removed antennas to 1.
  * SolvableVisCal::verifyConstraints: per channel, antennas with < minblperant baselines of positive
    weight removed iteratively; their parameters reset to 1 and flagged.
  * VisCalSolver2::solve (initSolve per channel: lastChiSq = DBL_MAX, convergence count 0):
    diagonal-Hessian gradient steps + optStepSize2 parabolic line search; converged() after > 5
    "small" chi2 changes; maxIter 50 -> not good.
  * getErrors: nDOF = max(2 (nWt - nParOK), 1), k2 = chi2/nDOF, err = 1/sqrt(hess/k2/2), with chi2,
    nWt and hess of the averaged data at the final parameters.
  * formSolveSNR / applySNRThreshold: SNR = |g|/err (9999999 if err == 0); OK &= SNR > minsnr.
  * keep1: CPARAM/FLAG/PARAMERR/SNR stored per channel; PARAMERR and SNR are NOT reset for a
    channel whose solve fails (they keep the previous channel's values, as in CASA).
The refant phase (SolvableVisJones::applyRefAnt) is applied afterwards to all SPWs by apply_refant().

Arithmetic follows CASA's types: parameters, residuals and products in single precision,
chi2 / gradient / Hessian sums in double.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

DBL_MAX = np.finfo(np.float64).max
FLT_EPSILON = np.finfo(np.float32).eps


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


def _opt_step(chi0: float, lastpar, dpar):
    """VisCalSolver2::optStepSize2 (generator: yields ("chisq", par) requests); returns the rescaled dpar."""
    def chi_at(f):
        return (dpar * np.complex64(f)) + lastpar
    step = 1.0
    x0 = chi0
    x1 = (yield ("chisq", lastpar + dpar))[0]
    if x1 < x0:
        x2 = (yield ("chisq", chi_at(2.0 * step)))[0]
        while x2 < x1:
            step *= 2.0
            x1, x2 = x2, (yield ("chisq", chi_at(2.0 * step)))[0]
    else:
        step *= 0.5
        x2 = x1
        x1 = (yield ("chisq", chi_at(step)))[0]
        while x1 > x0:
            step *= 0.5
            x2 = x1
            x1 = (yield ("chisq", chi_at(step)))[0]
    optn = x2 - x1
    optd = x0 - 2 * x1 + x2
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):   # CASA: double overflow -> inf
        optfactor = step * (1.5 - np.float64(optn) / np.float64(optd)) if abs(optd) > 0.0 else 0.0
    if optfactor > 0.0:
        dpar = (dpar * np.complex64(np.float32(optfactor))).astype(np.complex64)
    return dpar


def channel_solver(par, parok, parerr, maxiter: int = 50):
    """VisCalSolver2::solve after verifyConstraints, as a generator.

    Yields requests ("chisq", par) -> (chi2, nwt) and ("gradhess", par) -> (grad, hess) that a backend
    evaluates (one channel, or one channel of many SPWs batched);
    modifies par/parok/parerr in place and returns (good, info)."""
    lastchi = DBL_MAX
    cvrg = 0
    it = 0
    grad = hess = None
    lastpar = par.copy()
    while True:
        chi, nwt = yield ("chisq", par.copy())
        if chi == 0.0:
            return False, {"iter": it, "why": "chi0"}
        dchi = chi - lastchi
        # converged()
        conv = False
        with np.errstate(over="ignore"):      # CASA: Float fChiSq(dChiSq()/chiSq()); first iteration -> -inf
            f = np.float32(np.float64(dchi) / np.float64(chi))
        if np.float64(f) <= 0.001:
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
                grad, hess = yield ("gradhess", par.copy())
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
            dpar = yield from _opt_step(chi, lastpar, dpar)
            par[:] = lastpar
            dpar[~parok] = 0
            par += dpar
        else:
            grad, hess = yield ("gradhess", par.copy())
            ndof = max(2 * (nwt - int(np.count_nonzero(parok))), 1)
            k2 = chi / ndof
            parerr[:] = 0.0
            m = hess > 0.0
            parerr[m] = (1.0 / np.sqrt(hess[m] / k2 / 2.0)).astype(np.float32)
            return bool(parok.any()), {"iter": it, "chi2": chi, "nwt": nwt}
        if it == maxiter:
            return False, {"iter": it, "why": "maxiter"}
        it += 1


def drive(gen, chan):
    """Run a channel_solver generator against one channel object (chisq/gradhess)."""
    calls = {"chisq": chan.chisq, "gradhess": chan.gradhess}
    try:
        kind, par = next(gen)
        while True:
            kind, par = gen.send(calls[kind](par))
    except StopIteration as stop:
        return stop.value


def solve_spw(V: np.ndarray, M: np.ndarray, W: np.ndarray, a1: np.ndarray, a2: np.ndarray, nant: int, refant: int,
              minblperant: int = 4, minsnr: float = 3.0, maxiter: int = 50) -> Dict[str, np.ndarray]:
    """Solve one SPW on the CPU (numba).

    V, M: (nbl, nchan, 2) complex64 parallel hands of the averaged cross-correlation rows (one per
    baseline; solvedata.average_spw: V/M and model 1); W: (nbl, nchan, 2) float32 weights (0 = flagged).
    Returns cparam (nant, nchan, 2) complex64, flag, paramerr, snr (before refant phasing) and
    per-channel solver info.
    """
    from .cpu_kernels import CpuBackend
    a1 = np.asarray(a1, np.int64)
    a2 = np.asarray(a2, np.int64)
    W = np.asarray(W, np.float32)
    V = np.where(W > 0, V, 0).astype(np.complex64)
    backend = CpuBackend(V, np.asarray(M, np.complex64), W, a1, a2, nant)
    return solve_spw_backend(backend, W, V[:, -1], a1, a2, nant, refant, minblperant, minsnr, maxiter)


def solve_spw_backend(backend, W: np.ndarray, V_last: np.ndarray, a1: np.ndarray, a2: np.ndarray, nant: int,
                      refant: int, minblperant: int = 4, minsnr: float = 3.0,
                      maxiter: int = 50) -> Dict[str, np.ndarray]:
    """CASA's per-SPW channel loop with the per-channel arithmetic done by `backend` (CPU or GPU).

    W: host weights (nbl, nchan, 2); V_last: host data of the last channel (nbl, 2) for the initial
    guess; backend.channel(ich, row_ok) gives the channel object."""
    nrow, nchan, _ = W.shape
    pairs, pair = np.unique(a1 * nant + a2, return_inverse=True)
    pa1, pa2 = pairs // nant, pairs % nant
    cpar = np.ones((nant, nchan, 2), np.complex64)
    ok_all = np.zeros((nant, nchan, 2), bool)
    err_all = np.zeros((nant, nchan, 2), np.float32)
    snr_all = np.zeros((nant, nchan, 2), np.float32)
    info = []
    par = guess_par(V_last, W[:, nchan - 1] <= 0, a1, a2, nant, refant)
    parerr = np.zeros((nant, 2), np.float32)
    snr = np.zeros((nant, 2), np.float32)
    for ich in range(nchan - 1, -1, -1):
        Wc = np.ascontiguousarray(W[:, ich])
        antok = _verify_constraints(Wc, pair, pa1, pa2, nant, minblperant)
        parok = np.repeat(antok[:, None], 2, axis=1)
        par[~antok] = 1.0
        if antok.any():
            c = backend.channel(ich, (antok[a1] & antok[a2]).astype(np.float32))
            good, inf = drive(channel_solver(par, parok, parerr, maxiter), c)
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
    """SolvableVisJones::applyRefAnt choice list: [refant, refant, other antennas by distance from it]."""
    d2 = ((ant_xyz - ant_xyz[refant]) ** 2).sum(1)
    d2[refant] = DBL_MAX
    order = np.argsort(d2, kind="stable")
    return np.concatenate([[refant, refant], order])


def apply_refant(cparams, flags, ant_xyz: np.ndarray, refant: int):
    """SolvableVisJones::applyRefAnt (refantmode 'flex') over all SPWs of a table with one solution time.

    cparams/flags: per SPW in SPECTRAL_WINDOW_ID order, (nant, nchan, 2).  Per SPW the reference is the
    first antenna of the choice list [refant, last used, others by distance from refant] that has an
    unflagged solution in every polarisation in use (the second only if it has any unflagged solution
    in that SPW); the choice used becomes the second priority for the following SPWs
    (`refantchoices(1)=currrefant`).  All gains of the SPW are divided by its unit-amplitude gain per
    channel and polarisation (flagged or zero channels: divisor 1).  Without any candidate the whole
    SPW is flagged.  Returns (new cparams, new flags, refant used per SPW, None where none).
    """
    choices = refant_choices(ant_xyz, refant)
    out_c, out_f, used_all = [], [], []
    for cparam, flag in zip(cparams, flags):
        flag = np.array(flag, bool)
        npol = 2 if (~flag[:, :, 1]).any() else 1
        used = None
        for ch in choices:
            if all((~flag[ch, :, p]).any() for p in range(npol)):
                used = int(ch)
                break
        if used is None:
            out_c.append(np.asarray(cparam, np.complex64))
            out_f.append(np.ones_like(flag))
            used_all.append(None)
            continue
        choices[1] = used
        rB = np.array(cparam[used], np.complex64)            # (nchan, 2)
        rfl = flag[used].copy()
        amp = np.abs(rB)
        rfl |= amp < FLT_EPSILON
        rB[rfl] = 1.0
        amp[rfl] = 1.0
        rB = (rB / amp).astype(np.complex64)
        out_c.append((np.asarray(cparam) / rB[None]).astype(np.complex64))
        out_f.append(flag)
        used_all.append(used)
    return out_c, out_f, used_all
