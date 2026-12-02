"""Numba CPU kernels of the CASA-replica bandpass solver (one channel; see bandpass.py)."""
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
