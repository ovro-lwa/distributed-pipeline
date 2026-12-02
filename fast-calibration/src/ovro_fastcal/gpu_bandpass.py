"""Bandpass solve on the GPU (CuPy): all channels of a SPW at once, chi2 minimised to convergence.

Objective, data selection and bookkeeping are CASA's B solve (bandpass.py has the CASA replica and the
source references):
  chi2 = sum over integrations, baselines and parallel hands of w |g_i M conj(g_j) - V|^2
per channel, with diagonal (per-polarisation) antenna gains, w = 0 for flagged samples, cross-hands
and autocorrelations excluded.  The minimum is found with StefCal (alternating weighted least
squares per antenna, averaged every second iteration) instead of CASA's 6-7 diagonal-Hessian gradient
steps; then CASA's bookkeeping is applied:
  * verifyConstraints: per channel, antennas with fewer than minblperant baselines of positive weight
    are removed iteratively, their gains set to 1 and flagged;
  * getErrors: err = 1/sqrt(hess/k2/2), hess = sum w |dV/dg|^2,
    k2 = chi2_coherent / (2 (nWt - nParOK)), chi2_coherent = sum_baseline |sum_integration w R|^2;
  * SNR = |g| / err, flagged unless SNR > minsnr.
The refant phase (SolvableVisJones::applyRefAnt) is applied afterwards by bandpass.apply_refant.

Data layout on the device: V, W (nchan, nrow, 2) and M (nchan, nrow) for the cross-correlation rows
of all integrations of one SPW.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

_ACCUMULATE_SRC = r"""
extern "C" __global__
void stefcal_accumulate(const float2* V, const float2* M, const float* W, const long long* a1, const long long* a2,
                        const float2* g, double* num, double* den, long long nrow, int nant, int nchan)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)nchan * nrow * 2) return;
    float w = W[t];
    if (w <= 0.f) return;
    int p = (int)(t % 2);
    long long r = (t / 2) % nrow;
    int c = (int)(t / (2 * nrow));
    int i = (int)a1[r], j = (int)a2[r];
    long long gi_idx = ((long long)c * nant + i) * 2 + p, gj_idx = ((long long)c * nant + j) * 2 + p;
    float2 gi = g[gi_idx], gj = g[gj_idx];
    float2 m = M[(long long)c * nrow + r], v = V[t];
    // z1 = m conj(gj): V = gi z1 ; z2 = gi m: conj(V) = conj(z2) ... V = z2 conj(gj)
    float z1r = m.x * gj.x + m.y * gj.y, z1i = m.y * gj.x - m.x * gj.y;
    float z2r = gi.x * m.x - gi.y * m.y, z2i = gi.x * m.y + gi.y * m.x;
    // antenna i: num += w V conj(z1), den += w |z1|^2
    atomicAdd(&num[2 * gi_idx], (double)(w * (v.x * z1r + v.y * z1i)));
    atomicAdd(&num[2 * gi_idx + 1], (double)(w * (v.y * z1r - v.x * z1i)));
    atomicAdd(&den[gi_idx], (double)(w * (z1r * z1r + z1i * z1i)));
    // antenna j: num += w conj(V) z2, den += w |z2|^2
    atomicAdd(&num[2 * gj_idx], (double)(w * (v.x * z2r + v.y * z2i)));
    atomicAdd(&num[2 * gj_idx + 1], (double)(w * (v.x * z2i - v.y * z2r)));
    atomicAdd(&den[gj_idx], (double)(w * (z2r * z2r + z2i * z2i)));
}

extern "C" __global__
void coherent_residual(const float2* V, const float2* M, const float* W, const long long* a1, const long long* a2,
                       const long long* pair, const float2* g, double* acc, long long nrow, int nant, int npair,
                       int nchan)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)nchan * nrow * 2) return;
    float w = W[t];
    if (w <= 0.f) return;
    int p = (int)(t % 2);
    long long r = (t / 2) % nrow;
    int c = (int)(t / (2 * nrow));
    float2 gi = g[((long long)c * nant + a1[r]) * 2 + p], gj = g[((long long)c * nant + a2[r]) * 2 + p];
    float2 m = M[(long long)c * nrow + r], v = V[t];
    float z1r = m.x * gj.x + m.y * gj.y, z1i = m.y * gj.x - m.x * gj.y;
    float rr = gi.x * z1r - gi.y * z1i - v.x, ri = gi.x * z1i + gi.y * z1r - v.y;
    long long k = (((long long)c * npair + pair[r]) * 2 + p) * 2;
    atomicAdd(&acc[k], (double)(w * rr));
    atomicAdd(&acc[k + 1], (double)(w * ri));
}
"""
_BATCH_SRC = r"""
// One thread per (request j, row r, pol p); request j evaluates SPW sidx[j] with gains P[j].
__device__ __forceinline__ void resid(const float2* V, const float2* M, const long long* a1, const long long* a2,
                                      const float2* P, const int* sidx, long long nrow, int nant, long long t,
                                      int& j, int& spw, long long& r, int& p, float2& g1, float2& g2,
                                      float2& m, float2& v) {
    p = (int)(t % 2);
    r = (t / 2) % nrow;
    j = (int)(t / (2 * nrow));
    spw = sidx[j];
    long long row = (long long)spw * nrow + r;
    g1 = P[((long long)j * nant + a1[row]) * 2 + p];
    g2 = P[((long long)j * nant + a2[row]) * 2 + p];
    m = M[row];
    v = V[row * 2 + p];
}

extern "C" __global__
void batch_chisq(const float2* V, const float2* M, const float* W, const long long* a1, const long long* a2,
                 const float2* P, const int* sidx, double* chi, long long nrow, int nant, int k)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    double acc = 0.0;
    int j = -1;
    if (t < (long long)k * nrow * 2) {
        int spw, p; long long r; float2 g1, g2, m, v;
        resid(V, M, a1, a2, P, sidx, nrow, nant, t, j, spw, r, p, g1, g2, m, v);
        float w = W[((long long)spw * nrow + r) * 2 + p];
        if (w > 0.f) {
            float z1r = m.x * g2.x + m.y * g2.y, z1i = m.y * g2.x - m.x * g2.y;   // M conj(g2)
            float rr = g1.x * z1r - g1.y * z1i - v.x, ri = g1.x * z1i + g1.y * z1r - v.y;
            acc = (double)(w * (rr * rr + ri * ri));
        }
    }
    // rows of one request are contiguous in t; reduce per warp when the warp has one request
    unsigned mask = 0xffffffffu;
    int j0 = __shfl_sync(mask, j, 0);
    bool same = __all_sync(mask, j == j0);
    if (same) {
        for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(mask, acc, o);
        if ((threadIdx.x & 31) == 0 && j0 >= 0) atomicAdd(&chi[j0], acc);
    } else if (j >= 0 && acc != 0.0) {
        atomicAdd(&chi[j], acc);
    }
}

extern "C" __global__
void batch_gradhess(const float2* V, const float2* M, const float* W, const long long* a1, const long long* a2,
                    const float2* P, const int* sidx, double* grad, double* hess, long long nrow, int nant, int k)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)k * nrow * 2) return;
    int j, spw, p; long long r; float2 g1, g2, m, v;
    resid(V, M, a1, a2, P, sidx, nrow, nant, t, j, spw, r, p, g1, g2, m, v);
    long long row = (long long)spw * nrow + r;
    float w = W[row * 2 + p];
    if (w <= 0.f) return;
    float d1r = m.x * g2.x + m.y * g2.y, d1i = m.y * g2.x - m.x * g2.y;   // dV/dg1 = M conj(g2)
    float d2r = g1.x * m.x - g1.y * m.y, d2i = g1.x * m.y + g1.y * m.x;   // dV/dg2* = g1 M
    float rr = g1.x * d1r - g1.y * d1i - v.x, ri = g1.x * d1i + g1.y * d1r - v.y;
    long long i1 = ((long long)j * nant + a1[row]) * 2 + p, i2 = ((long long)j * nant + a2[row]) * 2 + p;
    // grad1 += w R conj(d1); grad2 += w d2 conj(R)
    atomicAdd(&grad[2 * i1], (double)(w * (rr * d1r + ri * d1i)));
    atomicAdd(&grad[2 * i1 + 1], (double)(w * (ri * d1r - rr * d1i)));
    atomicAdd(&hess[i1], (double)(w * (d1r * d1r + d1i * d1i)));
    atomicAdd(&grad[2 * i2], (double)(w * (d2r * rr + d2i * ri)));
    atomicAdd(&grad[2 * i2 + 1], (double)(w * (d2i * rr - d2r * ri)));
    atomicAdd(&hess[i2], (double)(w * (d2r * d2r + d2i * d2i)));
}

extern "C" __global__
void batch_coherent(const float2* V, const float2* M, const float* W, const long long* a1, const long long* a2,
                    const long long* pair, const float2* P, const int* sidx, double* acc, long long nrow, int nant,
                    int npair, int k)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)k * nrow * 2) return;
    int j, spw, p; long long r; float2 g1, g2, m, v;
    resid(V, M, a1, a2, P, sidx, nrow, nant, t, j, spw, r, p, g1, g2, m, v);
    long long row = (long long)spw * nrow + r;
    float w = W[row * 2 + p];
    if (w <= 0.f) return;
    float z1r = m.x * g2.x + m.y * g2.y, z1i = m.y * g2.x - m.x * g2.y;
    float rr = g1.x * z1r - g1.y * z1i - v.x, ri = g1.x * z1i + g1.y * z1r - v.y;
    long long q = (((long long)j * npair + pair[row]) * 2 + p) * 2;
    atomicAdd(&acc[q], (double)(w * rr));
    atomicAdd(&acc[q + 1], (double)(w * ri));
}
"""
_kernels: Dict[str, object] = {}
_batch_kernels: Dict[str, object] = {}


def _batch_kernel(name: str):
    if not _batch_kernels:
        mod = _cp().RawModule(code=_BATCH_SRC)
        for n in ("batch_chisq", "batch_gradhess", "batch_coherent"):
            _batch_kernels[n] = mod.get_function(n)
    return _batch_kernels[name]


def _cp():
    import cupy
    return cupy


def _kernel(name: str):
    if name not in _kernels:
        cp = _cp()
        mod = cp.RawModule(code=_ACCUMULATE_SRC)
        _kernels["stefcal_accumulate"] = mod.get_function("stefcal_accumulate")
        _kernels["coherent_residual"] = mod.get_function("coherent_residual")
    return _kernels[name]


def _launch(name: str, n: int, args) -> None:
    threads = 256
    _kernel(name)(((n + threads - 1) // threads,), (threads,), args)


def verify_constraints(cp, W, pair, pa1, pa2, nant: int, minblperant: int):
    """(nchan, nant) antennas kept per channel (SolvableVisCal::verifyConstraints)."""
    nchan = W.shape[0]
    npair = int(pa1.size)
    ch = cp.arange(nchan, dtype=cp.int64)[:, None]
    blw = cp.bincount((ch * npair + pair[None, :]).ravel(), weights=W.sum(axis=2).ravel(), minlength=nchan * npair)
    good_pair = blw.reshape(nchan, npair) > 0
    antok = cp.ones((nchan, nant), bool)
    chn = ch * nant
    while True:
        gp = (good_pair & antok[:, pa1] & antok[:, pa2]).astype(cp.float64).ravel()
        nbl = (cp.bincount((chn + pa1[None, :]).ravel(), weights=gp, minlength=nchan * nant)
               + cp.bincount((chn + pa2[None, :]).ravel(), weights=gp, minlength=nchan * nant)).reshape(nchan, nant)
        bad = antok & (nbl < minblperant)
        if not bool(bad.any()):
            return antok
        antok &= ~bad


def initial_gains(cp, V, W, a1, a2, first, nant: int, refant: int):
    """Per-channel analogue of GJones::guessPar: refant baselines of the first integration."""
    nchan = V.shape[0]
    g = cp.zeros((nchan, nant, 2), cp.complex64)
    rows = cp.nonzero(first & ((a1 == refant) | (a2 == refant)))[0]
    is_a1 = (a1[rows] == refant)[None, :, None]
    other = cp.where(a1[rows] == refant, a2[rows], a1[rows])
    v = cp.where(W[:, rows, :] > 0, V[:, rows, :], 0)
    g[:, other, :] = cp.where(is_a1, cp.conj(v), v)
    amp = cp.abs(g)
    ampave = cp.sqrt(amp.sum(axis=(1, 2)) / cp.maximum((amp > 0).sum(axis=(1, 2)), 1)).astype(cp.float32)
    ampave = cp.where(ampave > 0, ampave, 1.0)
    g = g / ampave[:, None, None]
    g[:, refant, :] = ampave[:, None]
    g = cp.where(cp.abs(g) == 0, ampave[:, None, None], g)
    return g.astype(cp.complex64)


def stefcal(cp, V, M, W, a1, a2, g, tol: float, maxiter: int):
    """Minimise chi2 per channel and pol. Returns (g, hess, iterations)."""
    nchan, nrow, _ = V.shape
    nant = g.shape[1]
    n = nchan * nrow * 2
    num = cp.empty(nchan * nant * 2 * 2, cp.float64)
    den = cp.empty(nchan * nant * 2, cp.float64)
    args = lambda gg: (V, M, W, a1, a2, gg, num, den, np.int64(nrow), np.int32(nant), np.int32(nchan))
    it = 0
    active = cp.ones(nchan, bool)          # channels still iterating (per-channel convergence)
    for it in range(1, maxiter + 1):
        num.fill(0)
        den.fill(0)
        _launch("stefcal_accumulate", n, args(g))
        d = den.reshape(nchan, nant, 2)
        z = num.reshape(nchan, nant, 2, 2)
        gnew = cp.where(d > 0, (z[..., 0] + 1j * z[..., 1]) / cp.where(d > 0, d, 1.0), g).astype(cp.complex64)
        if it % 2 == 0:
            gnew = (0.5 * (gnew + g)).astype(cp.complex64)
        change = (cp.abs(gnew - g) / cp.maximum(cp.abs(gnew), 1e-30)).max(axis=(1, 2))
        g = cp.where(active[:, None, None], gnew, g)
        active &= change >= tol
        if not bool(active.any()):
            break
    num.fill(0)
    den.fill(0)
    _launch("stefcal_accumulate", n, args(g))
    return g, den.reshape(nchan, nant, 2).astype(cp.float64), it


def errors(cp, V, M, W, a1, a2, pair, npair: int, g, hess, parok):
    """CASA getErrors with the coherent chi2 (module docstring). Returns err (nchan, nant, 2)."""
    nchan, nrow, _ = V.shape
    nant = g.shape[1]
    acc = cp.zeros(nchan * npair * 2 * 2, cp.float64)
    _launch("coherent_residual", nchan * nrow * 2,
            (V, M, W, a1, a2, pair, g, acc, np.int64(nrow), np.int32(nant), np.int32(npair), np.int32(nchan)))
    chi = (acc.reshape(nchan, -1) ** 2).sum(axis=1)
    nwt = (W > 0).sum(axis=(1, 2))
    ndof = cp.maximum(2 * (nwt - parok.sum(axis=(1, 2))), 1)
    k2 = chi / ndof
    safe = cp.where(hess > 0, hess, 1.0)
    return cp.where(hess > 0, 1.0 / cp.sqrt(safe / k2[:, None, None] / 2.0), 0.0).astype(cp.float32)


def solve_spw_converged(V, M, W, a1, a2, first, nant: int, refant: int, minblperant: int = 4,
                        minsnr: float = 3.0, tol: float = 1e-6, maxiter: int = 300) -> Dict[str, np.ndarray]:
    """Solve one SPW from device arrays: V, W (nchan, nrow, 2), M (nchan, nrow); a1, a2 (nrow,) int64;
    first (nrow,) bool (rows of the first integration).  Returns host arrays cparam (nant, nchan, 2),
    flag, paramerr, snr (before refant phasing) and info."""
    import time
    cp = _cp()
    t0 = time.time()
    pairs, pair = cp.unique(a1 * nant + a2, return_inverse=True)
    pair = pair.astype(cp.int64)
    pa1, pa2 = pairs // nant, pairs % nant
    antok = verify_constraints(cp, W, pair, pa1, pa2, nant, minblperant)
    W = W * (antok[:, a1] & antok[:, a2])[:, :, None]
    g = initial_gains(cp, V, W, a1, a2, first, nant, refant)
    g, hess, nit = stefcal(cp, V, M, W, a1, a2, g, tol, maxiter)
    cp.cuda.Device().synchronize()
    t1 = time.time()
    parok = antok[:, :, None] & (hess > 0)
    g = cp.where(antok[:, :, None], g, 1.0).astype(cp.complex64)
    err = errors(cp, V, M, W, a1, a2, pair, int(pairs.size), g, hess, parok)
    snr = cp.where(parok & (err > 0), cp.abs(g) / cp.where(err > 0, err, 1.0), 0.0)
    snr = cp.where(parok & ~(err > 0), 9999999.0, snr).astype(cp.float32)
    ok = parok & (snr > minsnr)
    cp.cuda.Device().synchronize()
    t2 = time.time()
    host = lambda x: np.ascontiguousarray(cp.asnumpy(x).transpose(1, 0, 2))
    out = {"cparam": host(g), "paramerr": host(err), "snr": host(snr), "flag": ~host(ok)}
    out["info"] = {"stefcal_iterations": nit, "timings": {"stefcal": t1 - t0, "errors_snr": t2 - t1,
                                                          "device_to_host": time.time() - t2}}
    return out


class GpuChannel:
    """One channel on the device for the CASA-replica iteration (bandpass._solve_channel).

    Same arithmetic as cpu_kernels: residuals in single precision, sums in double."""

    def __init__(self, cp, V, M, W, a1, a2, pair, npair: int, nant: int):
        self.cp, self.V, self.M, self.W, self.a1, self.a2 = cp, V, M, W, a1, a2
        self.pair, self.npair, self.nant = pair, npair, nant
        self.nwt = int((W > 0).sum())

    def _resid(self, par):
        cp = self.cp
        p = cp.asarray(par)
        g1 = p[self.a1]
        g2c = cp.conj(p[self.a2])
        return g1, g2c, (g1 * self.M[:, None]) * g2c - self.V

    def chisq(self, par):
        _, _, R = self._resid(par)
        chi = self.cp.sum(self.W * (R.real * R.real + R.imag * R.imag), dtype=self.cp.float64)
        return float(chi), self.nwt

    def _sum2(self, x1, x2, idx_size):
        cp = self.cp
        out = cp.empty((idx_size, 2), x1.dtype if not cp.iscomplexobj(x1) else cp.complex128)
        for p in range(2):
            if cp.iscomplexobj(x1):
                re = (cp.bincount(self.a1, weights=x1[:, p].real.astype(cp.float64), minlength=idx_size)
                      + cp.bincount(self.a2, weights=x2[:, p].real.astype(cp.float64), minlength=idx_size))
                im = (cp.bincount(self.a1, weights=x1[:, p].imag.astype(cp.float64), minlength=idx_size)
                      + cp.bincount(self.a2, weights=x2[:, p].imag.astype(cp.float64), minlength=idx_size))
                out[:, p] = re + 1j * im
            else:
                out[:, p] = (cp.bincount(self.a1, weights=x1[:, p].astype(cp.float64), minlength=idx_size)
                             + cp.bincount(self.a2, weights=x2[:, p].astype(cp.float64), minlength=idx_size))
        return out

    def gradhess(self, par):
        cp = self.cp
        g1, g2c, R = self._resid(par)
        d1 = self.M[:, None] * g2c
        d2 = g1 * self.M[:, None]
        W = self.W
        grad = self._sum2(W * (R * cp.conj(d1)), W * (d2 * cp.conj(R)), self.nant)
        hess = self._sum2(W * (d1.real ** 2 + d1.imag ** 2), W * (d2.real ** 2 + d2.imag ** 2), self.nant)
        return cp.asnumpy(grad), cp.asnumpy(hess.real.astype(cp.float64))

    def coherent_chisq(self, par):
        cp = self.cp
        _, _, R = self._resid(par)
        WR = self.W * R
        chi = 0.0
        for p in range(2):
            re = cp.bincount(self.pair, weights=WR[:, p].real.astype(cp.float64), minlength=self.npair)
            im = cp.bincount(self.pair, weights=WR[:, p].imag.astype(cp.float64), minlength=self.npair)
            chi += float(cp.sum(re * re + im * im))
        return chi


class GpuBackend:
    """Device arrays V, W (nchan, nrow, 2), M (nchan, nrow) of one SPW for bandpass.solve_spw_backend."""

    def __init__(self, V, M, W, a1, a2, nant: int):
        cp = _cp()
        self.cp, self.V, self.M, self.W = cp, V, M, W
        self.a1, self.a2 = a1, a2
        pairs, pair = cp.unique(a1 * nant + a2, return_inverse=True)
        self.pair, self.npair, self.nant = pair.astype(cp.int64), int(pairs.size), nant

    def channel(self, ich: int, row_ok: np.ndarray) -> GpuChannel:
        cp = self.cp
        W = self.W[ich] * cp.asarray(row_ok)[:, None]
        return GpuChannel(cp, self.V[ich], self.M[ich], W, self.a1, self.a2, self.pair, self.npair, self.nant)


class _Batch:
    """Device data of one channel for several SPWs, evaluated with fused kernels (_BATCH_SRC).

    V, W (nspw, nrow, 2), M (nspw, nrow), a1, a2, pair (nspw, nrow); every subband has the same nrow."""

    def __init__(self, cp, V, M, W, a1, a2, pair, npair: int, nant: int):
        self.cp, self.V, self.M, self.W, self.a1, self.a2 = cp, V, M, W, a1, a2
        self.pair, self.npair, self.nant = pair, npair, nant
        self.nrow = V.shape[1]
        self.nwt = cp.asnumpy((W > 0).sum(axis=(1, 2)))

    def _launch(self, name, k, args):
        n = k * self.nrow * 2
        _batch_kernel(name)(((n + 255) // 256,), (256,), args)

    def chisq(self, s, P):
        cp = self.cp
        sidx = cp.asarray(np.asarray(s, np.int32))
        chi = cp.zeros(len(s), cp.float64)
        self._launch("batch_chisq", len(s), (self.V, self.M, self.W, self.a1, self.a2, P, sidx, chi,
                                             np.int64(self.nrow), np.int32(self.nant), np.int32(len(s))))
        return [(float(c), int(self.nwt[i])) for c, i in zip(cp.asnumpy(chi), s)]

    def gradhess(self, s, P):
        cp = self.cp
        k = len(s)
        sidx = cp.asarray(np.asarray(s, np.int32))
        grad = cp.zeros(k * self.nant * 2 * 2, cp.float64)
        hess = cp.zeros(k * self.nant * 2, cp.float64)
        self._launch("batch_gradhess", k, (self.V, self.M, self.W, self.a1, self.a2, P, sidx, grad, hess,
                                           np.int64(self.nrow), np.int32(self.nant), np.int32(k)))
        g = cp.asnumpy(grad).reshape(k, self.nant, 2, 2)
        h = cp.asnumpy(hess).reshape(k, self.nant, 2)
        return [(g[j, ..., 0] + 1j * g[j, ..., 1], h[j]) for j in range(k)]

    def coherent(self, s, P):
        cp = self.cp
        k = len(s)
        sidx = cp.asarray(np.asarray(s, np.int32))
        acc = cp.zeros(k * self.npair * 2 * 2, cp.float64)
        self._launch("batch_coherent", k, (self.V, self.M, self.W, self.a1, self.a2, self.pair, P, sidx, acc,
                                           np.int64(self.nrow), np.int32(self.nant), np.int32(self.npair),
                                           np.int32(k)))
        chi = (acc.reshape(k, -1) ** 2).sum(axis=1)
        return [float(c) for c in cp.asnumpy(chi)]


def verify_constraints_batched(cp, W, pair, pa1, pa2, npair: int, nant: int, minblperant: int) -> np.ndarray:
    """SolvableVisCal::verifyConstraints for one channel of several SPWs at once (device).

    W (nspw, nrow, 2); pair (nspw, nrow) antenna-pair index per row; pa1/pa2 (nspw, npair).
    Returns host bool (nspw, nant): antennas with at least minblperant baselines of positive weight
    after iterative removal (the fixed point does not depend on the removal order)."""
    nspw = W.shape[0]
    base = cp.arange(nspw, dtype=cp.int64)[:, None]
    blw = cp.bincount((base * npair + pair).ravel(), weights=W.sum(axis=2).ravel(), minlength=nspw * npair)
    good = blw.reshape(nspw, npair) > 0
    antok = cp.ones((nspw, nant), bool)
    rows = cp.arange(nspw)[:, None]
    while True:
        gp = (good & antok[rows, pa1] & antok[rows, pa2]).astype(cp.float64).ravel()
        nbl = (cp.bincount((base * nant + pa1).ravel(), weights=gp, minlength=nspw * nant)
               + cp.bincount((base * nant + pa2).ravel(), weights=gp, minlength=nspw * nant)).reshape(nspw, nant)
        bad = antok & (nbl < minblperant)
        if not bool(bad.any()):
            return cp.asnumpy(antok)
        antok &= ~bad


def solve_spws_casa(subbands, sources, nant: int, refant: int, minblperant: int = 4, minsnr: float = 3.0,
                    maxiter: int = 50, log=None):
    """CASA's iteration scheme (bandpass.channel_solver) for several SPWs at once on the GPU.

    subbands: list of dicts with host arrays vis (nchan, nrow, 2) complex64, W (nchan, nrow, 2) float32,
    uvw (nrow, 3), antenna1/antenna2 (nrow,), time (nrow,), freqs (nchan,), phase_dir (ra, dec); all with
    the same nchan and row structure.  The SPWs advance through the channels together (last to first,
    CASA's order and warm start per SPW); in every round the pending chi2 / gradient / coherent-chi2
    requests of all SPWs are evaluated in one batched computation.  Returns one result dict per SPW
    (as bandpass.solve_spw_backend)."""
    from . import bandpass, model
    cp = _cp()
    nspw = len(subbands)
    nchan, nrow, _ = subbands[0]["vis"].shape
    a1 = cp.asarray(np.stack([np.asarray(x["antenna1"], np.int64) for x in subbands]))
    a2 = cp.asarray(np.stack([np.asarray(x["antenna2"], np.int64) for x in subbands]))
    pair_h = [np.unique(np.asarray(x["antenna1"], np.int64) * nant + np.asarray(x["antenna2"], np.int64),
                        return_inverse=True) for x in subbands]
    npair = max(p[0].size for p in pair_h)
    pair = cp.asarray(np.stack([p[1] for p in pair_h]).astype(np.int64))
    pa = [(p[0] // nant, p[0] % nant) for p in pair_h]
    # model: per SPW and source, geometric delay (rows) and flux (channels)
    delays, fluxes = [], []
    for x in subbands:
        ra0, dec0 = x["phase_dir"]
        uvw = np.asarray(x["uvw"])
        d, f = [], []
        for src in sources:
            l, m, n = model.lmn(src.ra, src.dec, ra0, dec0)
            d.append(uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1.0))
            f.append(model.sample_spectrum(src, x["freqs"]))
        delays.append(d)
        fluxes.append(f)
    delays = cp.asarray(np.asarray(delays))                    # (nspw, nsrc, nrow)
    fluxes = np.asarray(fluxes)                                 # (nspw, nsrc, nchan)
    kvec = np.stack([2.0 * np.pi * np.asarray(x["freqs"]) / model.C_LIGHT for x in subbands])   # (nspw, nchan)
    out = [{"cparam": np.ones((nant, nchan, 2), np.complex64), "flag": np.ones((nant, nchan, 2), bool),
            "paramerr": np.zeros((nant, nchan, 2), np.float32), "snr": np.zeros((nant, nchan, 2), np.float32),
            "info": [None] * nchan} for _ in subbands]
    firsts = [np.asarray(x["time"]) == np.min(x["time"]) for x in subbands]
    a1_h = [np.asarray(x["antenna1"], np.int64) for x in subbands]
    a2_h = [np.asarray(x["antenna2"], np.int64) for x in subbands]
    par = [bandpass.guess_par(np.asarray(x["vis"][nchan - 1])[firsts[i]], np.asarray(x["W"][nchan - 1])[firsts[i]] <= 0,
                              a1_h[i][firsts[i]], a2_h[i][firsts[i]], nant, refant) for i, x in enumerate(subbands)]
    parerr = [np.zeros((nant, 2), np.float32) for _ in subbands]
    snr = [np.zeros((nant, 2), np.float32) for _ in subbands]
    rounds = 0
    V = cp.empty((nspw, nrow, 2), cp.complex64)
    Wd = cp.empty((nspw, nrow, 2), cp.float32)
    pa1_d = cp.asarray(np.stack([p[0] for p in pa]))
    pa2_d = cp.asarray(np.stack([p[1] for p in pa]))
    for ich in range(nchan - 1, -1, -1):
        for i, x in enumerate(subbands):                       # host -> device without a host-side stack
            V[i].set(np.asarray(x["vis"][ich]))
            Wd[i].set(np.asarray(x["W"][ich]))
        phase = delays * cp.asarray(kvec[:, ich])[:, None, None]
        M = (cp.asarray(fluxes[:, :, ich])[:, :, None] * cp.exp(1j * phase)).sum(axis=1).astype(cp.complex64)
        antok_all = verify_constraints_batched(cp, Wd, pair, pa1_d, pa2_d, npair, nant, minblperant)
        gens, parok = {}, {}
        for i in range(nspw):
            antok = antok_all[i]
            parok[i] = np.repeat(antok[:, None], 2, axis=1)
            par[i][~antok] = 1.0
            if antok.any():
                gens[i] = bandpass.channel_solver(par[i], parok[i], parerr[i], maxiter)
        row_ok = cp.asarray(antok_all)[cp.arange(nspw)[:, None], a1] & cp.asarray(antok_all)[cp.arange(nspw)[:, None], a2]
        Wd *= row_ok[:, :, None]
        V *= Wd > 0
        batch = _Batch(cp, V, M, Wd, a1, a2, pair, npair, nant)
        results = {i: (False, {"why": "no antennas"}) for i in range(nspw) if i not in gens}
        pending = {i: next(g) for i, g in gens.items()}
        while pending:
            rounds += 1
            replies = {}
            for kind in ("chisq", "gradhess", "coherent"):
                s = [i for i, (k, _) in pending.items() if k == kind]
                if s:
                    P = cp.asarray(np.ascontiguousarray(np.stack([pending[i][1] for i in s]), np.complex64))
                    for i, r in zip(s, getattr(batch, kind)(s, P)):
                        replies[i] = r
            nxt = {}
            for i, r in replies.items():
                try:
                    nxt[i] = gens[i].send(r)
                except StopIteration as stop:
                    results[i] = stop.value
            pending = nxt
        for i in range(nspw):
            good, inf = results[i]
            if good:
                snr[i] = np.zeros((nant, 2), np.float32)
                m = parok[i] & (parerr[i] > 0)
                snr[i][m] = (np.abs(par[i][m]) / parerr[i][m]).astype(np.float32)
                snr[i][parok[i] & ~(parerr[i] > 0)] = 9999999.0
                parok[i] &= snr[i] > minsnr
            inf["good"] = good
            o = out[i]
            o["info"][ich] = inf
            o["cparam"][:, ich] = par[i]
            o["flag"][:, ich] = ~parok[i]
            o["paramerr"][:, ich] = parerr[i]
            o["snr"][:, ich] = snr[i]
    if log is not None:
        log.info("CASA-scheme solve of %d SPWs x %d channels: %d batched rounds", nspw, nchan, rounds)
    return out
