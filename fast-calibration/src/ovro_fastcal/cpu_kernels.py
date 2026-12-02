"""Numba CPU kernels: the CASA-replica bandpass solver (one channel; see bandpass.py), the solve-input
layout and the bandpass application (applycal.py)."""
import numba
import numpy as np


@numba.njit(cache=True)
def chisq(par, V, M, W, a1, a2):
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
def gradhess(par, V, M, W, a1, a2, nant):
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
def coherent_chisq(par, V, M, W, a1, a2, pair, npair):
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


class CpuChannel:
    """One channel on the host: V, M, W (nrow, 2), a1, a2, pair (nrow,)."""

    def __init__(self, V, M, W, a1, a2, pair, npair, nant):
        self.V, self.M, self.W, self.a1, self.a2 = V, M, W, a1, a2
        self.pair, self.npair, self.nant = pair, npair, nant

    def chisq(self, par):
        return chisq(par, self.V, self.M, self.W, self.a1, self.a2)

    def gradhess(self, par):
        return gradhess(par, self.V, self.M, self.W, self.a1, self.a2, self.nant)

    def coherent_chisq(self, par):
        return coherent_chisq(par, self.V, self.M, self.W, self.a1, self.a2, self.pair, self.npair)


class CpuBackend:
    """Host arrays V, M, W (nrow, nchan, 2)."""

    def __init__(self, V, M, W, a1, a2, pair, npair, nant):
        self.V, self.M, self.W, self.a1, self.a2 = V, M, W, a1, a2
        self.pair, self.npair, self.nant = pair, npair, nant

    def channel(self, ich, row_ok):
        W = np.ascontiguousarray(self.W[:, ich]) * row_ok[:, None]
        return CpuChannel(np.ascontiguousarray(self.V[:, ich]), np.ascontiguousarray(self.M[:, ich]), W,
                          self.a1, self.a2, self.pair, self.npair, self.nant)


@numba.njit(cache=True)
def solve_layout(data, flag, weight, rows, vis_out, w_out, wrow_out, nok_out):
    """Bandpass solve inputs of the rows `rows` in the solver's channel-major layout, in one pass.

    data (nrow, nchan, 4) complex64, flag (nrow, nchan, 4) bool, weight (nrow, 4) float32 with
    correlations XX XY YX YY; fills vis_out (nchan, nsel, 2) complex64 and w_out (nchan, nsel, 2)
    float32 for XX and YY: w = WEIGHT where unflagged, else 0; vis = DATA where w > 0, else 0.
    Also the per-row sums solvedata.solution_time needs: wrow_out (nsel,) float64 = sum of w over
    channels and hands, nok_out (nsel,) int64 = channels with w > 0 in either hand.
    Rows are processed in blocks so that the transposition stays in cache."""
    nchan = data.shape[1]
    block = 64
    for r0 in range(0, rows.size, block):
        r1 = min(rows.size, r0 + block)
        for k in range(r0, r1):
            wrow_out[k] = 0.0
            nok_out[k] = 0
        for c in range(nchan):
            for k in range(r0, r1):
                r = rows[k]
                ok = False
                for h in range(2):
                    corr = 3 * h
                    w = np.float32(0.0) if flag[r, c, corr] else weight[r, corr]
                    w_out[c, k, h] = w
                    if w > 0:
                        vis_out[c, k, h] = data[r, c, corr]
                        ok = True
                    else:
                        vis_out[c, k, h] = np.complex64(0)
                    wrow_out[k] += w
                if ok:
                    nok_out[k] += 1


@numba.njit(cache=True)
def apply_bandpass(vis, flag, a1, a2, J, bad):
    """In place: vis[r, :, k] /= J[a1, :, p] conj(J[a2, :, q]) for k = (p, q) in XX XY YX YY, and flag
    the samples where either gain is unusable (applycal.calibrate, one pass).  Returns the number of
    newly flagged samples."""
    n_new = 0
    for r in range(vis.shape[0]):
        i = a1[r]
        j = a2[r]
        for c in range(vis.shape[1]):
            for k in range(4):
                p = k // 2
                q = k % 2
                vis[r, c, k] = vis[r, c, k] / (J[i, c, p] * np.conj(J[j, c, q]))
                if (bad[i, c, p] or bad[j, c, q]) and not flag[r, c, k]:
                    flag[r, c, k] = True
                    n_new += 1
    return n_new
