"""Bandpass solve on the GPU (CuPy) with CASA's iteration scheme, all SPWs of a run batched per channel.

The arithmetic per channel is bandpass.channel_solver's (the CASA replica; source references there and
in solvedata.py): the SPWs advance through the channels together, last to first, and in every round
the pending chi2 and gradient/Hessian requests of all SPWs are evaluated by one fused kernel.  The
data each SPW's solver sees are CASA's: per channel, the visibilities of all integrations divided by
the model (divideCorrByModel) and averaged over the integrations per baseline (AveragingTvi2), model 1.
The solution TIME (aggregateTimeCentroid) follows from the same weights.

Results are not bitwise reproducible between runs: the chi2 and gradient sums use floating-point
atomics whose order varies (VALIDATION.md, "Determinism").
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from . import bandpass, model, solvedata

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

"""

_batch_kernels: Dict[str, object] = {}


def _cp():
    import cupy
    return cupy


def _batch_kernel(name: str):
    if not _batch_kernels:
        mod = _cp().RawModule(code=_BATCH_SRC)
        for n in ("batch_chisq", "batch_gradhess"):
            _batch_kernels[n] = mod.get_function(n)
    return _batch_kernels[name]


class _Batch:
    """Device data of one channel for several SPWs, evaluated with fused kernels (_BATCH_SRC).

    V, W (nspw, nrow, 2), M (nspw, nrow), a1, a2 (nspw, nrow); every SPW has the same nrow (padded with
    zero-weight rows)."""

    def __init__(self, cp, V, M, W, a1, a2, nant: int):
        self.cp, self.V, self.M, self.W, self.a1, self.a2, self.nant = cp, V, M, W, a1, a2, nant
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


def _pad(arrays: List[np.ndarray], fill, width: int) -> np.ndarray:
    """Stack 1-D/2-D arrays padded along their last axis to `width` with `fill`."""
    out = []
    for a in arrays:
        pad = [(0, 0)] * (a.ndim - 1) + [(0, width - a.shape[-1])]
        out.append(np.pad(a, pad, constant_values=fill))
    return np.stack(out)


def solve_spws_casa(subbands, sources, nant: int, refant: int, minblperant: int = 4, minsnr: float = 3.0,
                    maxiter: int = 50, log=None) -> List[Dict]:
    """CASA's B solve (bandpass.channel_solver) for several SPWs at once on the GPU.

    subbands: list of dicts with host arrays (prepare.load_solve_inputs) vis, W (nchan, nrow, 2)
    (W: solve weights, 0 = flagged or outside the uvrange selection), uvw (nrow, 3), antenna1,
    antenna2, time, time_centroid (nrow,), wmed_cross (nrow, 2), row_flagged (nrow,), freqs (nchan,),
    phase_dir (ra, dec) and optionally selected (nrow,) bool (uvrange selection); all with the same
    nchan.  Returns one dict per SPW as bandpass.solve_spw_backend plus "time" (the solution TIME)."""
    cp = _cp()
    nspw = len(subbands)
    nchan = subbands[0]["vis"].shape[0]
    nrows = [x["vis"].shape[1] for x in subbands]
    nrow = max(nrows)
    lay = [solvedata.baseline_slots(x["antenna1"], x["antenna2"], x["time"], nant, x.get("selected"))
           for x in subbands]
    npair = max(l[0].size for l in lay)
    nint = max(l[2].shape[0] for l in lay)
    pa1_h = _pad([l[0] for l in lay], 0, npair)
    pa2_h = _pad([l[1] for l in lay], 0, npair)
    slot_h = np.stack([np.pad(l[2], ((0, nint - l[2].shape[0]), (0, npair - l[2].shape[1])), constant_values=-1)
                       for l in lay])
    pa1, pa2, slot = cp.asarray(pa1_h), cp.asarray(pa2_h), cp.asarray(slot_h)
    pair = cp.asarray(np.tile(np.arange(npair, dtype=np.int64), (nspw, 1)))
    # model: per SPW and source, geometric delay (rows) and flux (channels)
    delays = np.zeros((nspw, len(sources), nrow))
    fluxes = np.zeros((nspw, len(sources), nchan))
    for i, x in enumerate(subbands):
        ra0, dec0 = x["phase_dir"]
        uvw = np.asarray(x["uvw"])
        for k, src in enumerate(sources):
            l, m, n = model.lmn(src.ra, src.dec, ra0, dec0)
            delays[i, k, :nrows[i]] = uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1.0)
            fluxes[i, k] = model.sample_spectrum(src, x["freqs"])
    delays = cp.asarray(delays)
    kvec = np.stack([2.0 * np.pi * np.asarray(x["freqs"]) / model.C_LIGHT for x in subbands])   # (nspw, nchan)
    out = [{"cparam": np.ones((nant, nchan, 2), np.complex64), "flag": np.ones((nant, nchan, 2), bool),
            "paramerr": np.zeros((nant, nchan, 2), np.float32), "snr": np.zeros((nant, nchan, 2), np.float32),
            "info": [None] * nchan} for _ in subbands]
    par: List[np.ndarray] = []
    parerr = [np.zeros((nant, 2), np.float32) for _ in subbands]
    snr = [np.zeros((nant, 2), np.float32) for _ in subbands]
    rounds = 0
    V = cp.zeros((nspw, nrow, 2), cp.complex64)
    Wd = cp.zeros((nspw, nrow, 2), cp.float32)
    wpar = cp.empty((nchan, nspw, nrow, 2), cp.float32)       # model-weighted W of every channel (row WEIGHT)
    wavg = cp.empty((nchan, nspw, npair, 2), cp.float32)      # averaged weights (solution TIME)
    ones = cp.ones((nspw, npair), cp.complex64)
    for ich in range(nchan - 1, -1, -1):
        for i, x in enumerate(subbands):                       # host -> device without a host-side stack
            V[i, :nrows[i]].set(np.asarray(x["vis"][ich]))
            Wd[i, :nrows[i]].set(np.asarray(x["W"][ich]))
        phase = delays * cp.asarray(kvec[:, ich])[:, None, None]
        M = (cp.asarray(fluxes[:, :, ich])[:, :, None] * cp.exp(1j * phase)).sum(axis=1).astype(cp.complex64)
        Vm, Wm = solvedata.divide_by_model(cp, V, M, Wd)
        wpar[ich] = Wm
        Va, Wa = solvedata.time_average(cp, Vm, Wm, slot)
        del Vm, Wm
        wavg[ich] = Wa
        if ich == nchan - 1:                                   # GJones::guessPar: averaged data, last channel
            Vl, Wl = cp.asnumpy(Va), cp.asnumpy(Wa)
            par = [bandpass.guess_par(Vl[i], Wl[i] <= 0, pa1_h[i], pa2_h[i], nant, refant) for i in range(nspw)]
        antok_all = verify_constraints_batched(cp, Wa, pair, pa1, pa2, npair, nant, minblperant)
        gens, parok = {}, {}
        for i in range(nspw):
            antok = antok_all[i]
            parok[i] = np.repeat(antok[:, None], 2, axis=1)
            par[i][~antok] = 1.0
            if antok.any():
                gens[i] = bandpass.channel_solver(par[i], parok[i], parerr[i], maxiter)
        ad = cp.asarray(antok_all)
        rows = cp.arange(nspw)[:, None]
        Wa *= (ad[rows, pa1] & ad[rows, pa2])[:, :, None]
        Va *= Wa > 0
        batch = _Batch(cp, Va, ones, Wa, pa1, pa2, nant)
        results = {i: (False, {"why": "no antennas"}) for i in range(nspw) if i not in gens}
        pending = {i: next(g) for i, g in gens.items()}
        while pending:
            rounds += 1
            replies = {}
            for kind in ("chisq", "gradhess"):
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
    pw = cp.asnumpy(solvedata.pair_weight_sums(cp, wavg))
    del wavg
    for i, x in enumerate(subbands):
        med = cp.asnumpy(solvedata.channel_median(cp, wpar[:, i, :nrows[i]], axis=0))
        wrow = solvedata.row_weight(med, np.asarray(x["wmed_cross"]))
        tc = solvedata.averaged_time_centroid(np.asarray(x["time"]), np.asarray(x["time_centroid"]),
                                              np.asarray(x["row_flagged"]), wrow, lay[i][2])
        out[i]["time"] = solvedata.solution_time(pw[i, :lay[i][0].size], tc, float(np.mean(x["time"])))
    del wpar
    if log is not None:
        log.info("CASA-scheme solve of %d SPWs x %d channels: %d batched rounds", nspw, nchan, rounds)
    return out
