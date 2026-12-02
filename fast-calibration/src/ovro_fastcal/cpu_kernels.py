"""Numba CPU kernels: the CASA-replica bandpass solver (one channel; see bandpass.py), the solve-input
layout, the bandpass application (applycal.py) and chgcentre's phase rotation (rephase.py)."""
import numba
import numpy as np
from llvmlite import ir
from numba import types
from numba.extending import intrinsic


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


class CpuChannel:
    """One channel on the host: V, M, W (nrow, 2), a1, a2 (nrow,)."""

    def __init__(self, V, M, W, a1, a2, nant):
        self.V, self.M, self.W, self.a1, self.a2, self.nant = V, M, W, a1, a2, nant

    def chisq(self, par):
        return chisq(par, self.V, self.M, self.W, self.a1, self.a2)

    def gradhess(self, par):
        return gradhess(par, self.V, self.M, self.W, self.a1, self.a2, self.nant)


class CpuBackend:
    """Host arrays V, M, W (nrow, nchan, 2)."""

    def __init__(self, V, M, W, a1, a2, nant):
        self.V, self.M, self.W, self.a1, self.a2, self.nant = V, M, W, a1, a2, nant

    def channel(self, ich, row_ok):
        W = np.ascontiguousarray(self.W[:, ich]) * row_ok[:, None]
        return CpuChannel(np.ascontiguousarray(self.V[:, ich]), np.ascontiguousarray(self.M[:, ich]), W,
                          self.a1, self.a2, self.nant)


@numba.njit(cache=True)
def solve_layout(data, flag, weight, rows, vis_out, w_out, nok_cross_out, flagged_out):
    """Bandpass solve inputs of the rows `rows` in the solver's channel-major layout, in one pass.

    data (nrow, nchan, 4) complex64, flag (nrow, nchan, 4) bool, weight (nrow, 4) float32 with
    correlations XX XY YX YY; fills vis_out (nchan, nsel, 2) complex64 and w_out (nchan, nsel, 2)
    float32 for XX and YY: w = WEIGHT where unflagged, else 0; vis = DATA where w > 0, else 0.
    Also what the solution time needs (solvedata.averaged_time_centroid): nok_cross_out (nsel, 2) int64
    = unflagged channels of XY and YX, flagged_out (nsel,) bool = every channel and correlation flagged.
    Rows are processed in blocks so that the transposition stays in cache."""
    nchan = data.shape[1]
    block = 64
    for r0 in range(0, rows.size, block):
        r1 = min(rows.size, r0 + block)
        for k in range(r0, r1):
            nok_cross_out[k, 0] = 0
            nok_cross_out[k, 1] = 0
            flagged_out[k] = True
        for c in range(nchan):
            for k in range(r0, r1):
                r = rows[k]
                for h in range(2):
                    corr = 3 * h
                    if flag[r, c, corr]:
                        w_out[c, k, h] = np.float32(0.0)
                        vis_out[c, k, h] = np.complex64(0)
                    else:
                        flagged_out[k] = False
                        w = weight[r, corr]
                        w_out[c, k, h] = w
                        vis_out[c, k, h] = data[r, c, corr] if w > 0 else np.complex64(0)
                    if not flag[r, c, 1 + h]:
                        nok_cross_out[k, h] += 1
                        flagged_out[k] = False


@numba.njit(cache=True, nogil=True)
def solve_layout_data(data, weight, rows, vis_out, w_out):
    """First pass of solve_layout, before the flags are known: vis_out = DATA (XX, YY) where the row weight is
    positive, else 0, and w_out = WEIGHT, in the channel-major layout.  solve_layout_flags completes it."""
    nchan = data.shape[1]
    block = 64
    for r0 in range(0, rows.size, block):
        r1 = min(rows.size, r0 + block)
        for c in range(nchan):
            for k in range(r0, r1):
                r = rows[k]
                for h in range(2):
                    w = weight[r, 3 * h]
                    w_out[c, k, h] = w
                    vis_out[c, k, h] = data[r, c, 3 * h] if w > 0 else np.complex64(0)


@numba.njit(cache=True, nogil=True)
def solve_layout_flags(flag, rows, vis_out, w_out, nok_cross_out, flagged_out):
    """Second pass of solve_layout: zero vis_out and w_out where XX / YY are flagged and count the unflagged
    XY / YX channels and fully flagged rows.  After solve_layout_data, the result equals solve_layout."""
    nchan = flag.shape[1]
    for k in range(rows.size):
        r = rows[k]
        n0 = 0
        n1 = 0
        any_ok = False
        for c in range(nchan):
            for h in range(2):
                if flag[r, c, 3 * h]:
                    w_out[c, k, h] = np.float32(0.0)
                    vis_out[c, k, h] = np.complex64(0)
                else:
                    any_ok = True
            if not flag[r, c, 1]:
                n0 += 1
                any_ok = True
            if not flag[r, c, 2]:
                n1 += 1
                any_ok = True
        nok_cross_out[k, 0] = n0
        nok_cross_out[k, 1] = n1
        flagged_out[k] = not any_ok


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


@intrinsic
def _fma(typingctx, a, b, c):
    """a * b + c with a single rounding (LLVM llvm.fma.f64: the FMA instruction, or libm's fma)."""
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        d = ir.DoubleType()
        fn = builder.module.declare_intrinsic("llvm.fma", [d], fnty=ir.FunctionType(d, [d, d, d]))
        return builder.call(fn, args)

    return sig, codegen


@numba.njit(cache=True)
def _rotate_row(vis, r, s, lam):
    for c in range(vis.shape[1]):
        phi = s / lam[c]
        sn = np.sin(phi)
        cs = np.cos(phi)
        for p in range(vis.shape[2]):
            v = vis[r, c, p]
            re = np.float64(v.real)
            im = np.float64(v.imag)
            # chgcentre (/opt/bin, GCC with FMA): real = fmsub(re, cos, im * sin), imag = fmadd(re, sin, im * cos)
            vis[r, c, p] = complex(np.float32(_fma(re, cs, -(im * sn))), np.float32(_fma(re, sn, im * cs)))


@numba.njit(cache=True)
def rotate_visibilities(vis, shift, lam):
    """In place: chgcentre's rotateVisibilities for every row.  vis (nrow, nchan, ncorr) complex64, shift (nrow,)
    = -2 pi (w_new - w_old) [m], lam (nchan,) wavelengths [m].  Per channel phi = shift / lam, sin and cos in
    double, then the operations of production's chgcentre binary (disassembly of rotateVisibilities):
    real = fma(re, cos, -(im sin)), imag = fma(re, sin, im cos) in double, rounded to single precision.
    Without the fused multiply-adds ~1e-7 of the samples (those whose real or imaginary part nearly cancels)
    would differ from chgcentre in the last bit."""
    for r in range(vis.shape[0]):
        _rotate_row(vis, r, shift[r], lam)


@numba.njit(cache=True, parallel=True)
def rotate_visibilities_parallel(vis, shift, lam):
    """rotate_visibilities with the rows split over numba threads (same result)."""
    for r in numba.prange(vis.shape[0]):
        _rotate_row(vis, r, shift[r], lam)
