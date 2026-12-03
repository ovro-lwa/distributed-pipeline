"""GPU imaging engine for the calibration QA images (CuPy + cuFINUFFT + ttcalx_imager).

Runs in the GPU imager environment as ``python -m ovro_fastcal._imager_main <request.json> <summary.json>``,
one process per GPU; ``imaging.run_imaging`` writes the requests, prepares the shared Stokes-I set
(``_msread``) and reads the JSON summaries (files, per-stage timings).

Emulated behaviour of the production WSClean 3.4 runs (imaging.py of the calibration pipeline):

* chgcentre to the target: per-integration UVW from casacore measures for the new direction,
  visibilities re-phased by the w difference on the GPU (ttcalx_imager.rotate, chgcentre-exact).
* Stokes I, flags and natural weights as ``-pol I`` (see _msread).
* Briggs weighting and inner Tukey taper on WSClean's padded density grid
  (ttcalx_imager.weights); with ``-join-channels`` one density grid over all output channels
  (WSClean's MF weighting), otherwise one per output image (channel and interval).
* Full w-term gridding: cuFINUFFT (pruned-FFT variant of ttcalx_imager) with an SVD factorisation of
  exp(-2 pi i w (n - 1)) over the image's own range of n - 1, on WSClean's pixel grid, with WSClean's
  default small inversion: images made at the Nyquist size of the theoretical beam and
  Fourier-resampled, models resampled down before degridding (``inversion_layout``).  Optionally
  (``ProductRequest.w_bins``, used for the full-sky images) the samples are ordered into equal |w|
  bins, each with its own factorisation about the bin centre: fewer terms per sample, same error bound.
* CLEAN as radler's generic CLEAN with sub-minor optimisation (WSClean 3.4 source): ``-gain``,
  ``-mgain`` major-cycle thresholds, ``-niter``, ``-threshold``, ``-auto-mask``/``-auto-threshold``/
  ``-local-rms``, ``-horizon-mask``; with ``-join-channels`` peaks are found on the weighted channel
  average and each component's channel values are replaced by the weighted ``-fit-spectral-pol``
  polynomial fit.  Every major cycle recomputes the residuals from the visibilities (degridding as
  WSClean), including the final one.
* Restoring beam fitted per output channel and for the MFS image as WSClean (``_beamfit``, in worker
  processes); MFS images are the channel images averaged with the channel imaging-weight sums, the
  MFS model restored with the MFS beam.
* Output names as WSClean: ``<prefix>[-tNNNN][-NNNN|-MFS]-image.fits`` and ``<prefix>-horizon-mask.fits``.

Not WSClean: the 512 x 512 source images may average channels before gridding (``ProductRequest.chan_avg``).
"""
from __future__ import annotations

import functools
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import cufinufft
import cupy as cp
import cupyx
import numpy as np
from astropy.io import fits

from ttcalx_imager.clean import Convolver, gaussian_kernel, horizon_mask, mad_std, rms_image
from ttcalx_imager.fits import make_header
from ttcalx_imager.rotate import measures_uvw, parse_phase_centre, parse_phase_centre_chgcentre
from ttcalx_imager.weights import WeightGrid

from ._beamfit import fit_beam_file, fit_beam_host, make_pool
from ._msread import ArrayInfo, Subband, load_stokes_i
from .imaging import CleanSpec, ImagingRequest, ProductRequest

log = logging.getLogger("ovro_fastcal.gpu_imager")

C_LIGHT = 299792458.0
SVD_TOL = 1e-4          # max error of the w-term factorisation (ttcalx_imager default)
NUFFT_EPS = 1e-4        # cuFINUFFT accuracy (ttcalx_imager default)


class Stages:
    """Accumulated wall time per processing stage; the GPU is synchronised at the end of each stage."""

    def __init__(self) -> None:
        self.seconds: Dict[str, float] = defaultdict(float)

    @contextmanager
    def __call__(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            cp.cuda.get_current_stream().synchronize()
            self.seconds[name] += time.perf_counter() - t0

    def merge(self, other: "Stages") -> None:
        for k, v in other.seconds.items():
            self.seconds[k] += v


# ----------------------------------------------------------------------------- gridding

# exp(i (a w + f y)): the w-term centring carrier times the one-row shift of the image grid (f y = 2 pi v d)
_phase_c = cp.ElementwiseKernel(
    "float64 a, float32 w, float32 y, float64 f", "complex64 out",
    "double s, c; sincos(a * (double)w + f * (double)y, &s, &c); out = complex<float>((float)c, (float)s);",
    "fastcal_phase_c")

# a_k(w) by linear interpolation on the uniform w grid of the factorisation (w >= 0 after folding)
_AK = """const float x = w * inv_dw; const int j = min(max((int)x, 0), n - 2);
         const float t = fminf(fmaxf(x - j, 0.f), 1.f);
         const complex<float> a(ar[j] + t * (ar[j + 1] - ar[j]), ai[j] + t * (ai[j + 1] - ai[j]));"""
_ak_times = cp.ElementwiseKernel(
    "complex64 c, float32 w, raw float32 ar, raw float32 ai, float32 inv_dw, int32 n", "complex64 out",
    _AK + "out = c * a;", "fastcal_ak_times")
_ak_conj_acc = cp.ElementwiseKernel(
    "complex64 r, float32 w, raw float32 ar, raw float32 ai, float32 inv_dw, int32 n", "complex64 q",
    _AK + "q += conj(a) * r;", "fastcal_ak_conj_acc")
# b_k at each pixel by linear interpolation of its 1-D table (cell j, fraction t of the pixel's n - 1)
_BK = "const complex<float> b(br[j] + t * (br[j + 1] - br[j]), bi[j] + t * (bi[j + 1] - bi[j]));"
_bk_acc_re = cp.ElementwiseKernel(
    "complex64 f, int32 j, float32 t, raw float32 br, raw float32 bi", "float32 acc",
    _BK + "acc += f.real() * b.real() - f.imag() * b.imag();", "fastcal_bk_acc_re")
_bk_conj_times = cp.ElementwiseKernel(
    "float32 m, int32 j, float32 t, raw float32 br, raw float32 bi", "complex64 out",
    _BK + "out = m * conj(b);", "fastcal_bk_conj_times")

_PLANS: Dict[Tuple[int, float, bool, int], list] = {}


def plans(N: int, eps: float = NUFFT_EPS, pruned: bool = True, wbin: int = 0) -> list:
    """[type-1 plan, type-2 plan, sample set of each] for N x N images, made once per process: cuFINUFFT, or
    ttcalx_imager's pruned-FFT NUFFT (cuFINUFFT spreading with a pruned fine-grid FFT, the same transform to
    float32 rounding).  wbin: one pair of plans per w bin (each holds the points of its bin)."""
    key = (N, eps, pruned, wbin)
    if key not in _PLANS:
        if pruned:
            from ttcalx_imager.pruned import PrunedPlan
            _PLANS[key] = [PrunedPlan(1, N, eps, 1), PrunedPlan(2, N, eps, -1), None, None]
        else:
            _PLANS[key] = [cufinufft.Plan(1, (N, N), n_trans=1, eps=eps, isign=1, dtype="complex64"),
                           cufinufft.Plan(2, (N, N), n_trans=1, eps=eps, isign=-1, dtype="complex64"), None, None]
    return _PLANS[key]


# cuFFT plans kept per thread (CuPy's default is 16): a 512 x 512 product with WSClean's small inversion uses
# ~30 FFT sizes per pass over its channels (each channel's coarse size, the padded size, rfft and irfft), so
# with 16 every plan was rebuilt on every pass (~0.1 s for the padded 616 x 616 size)
FFT_PLAN_CACHE_SIZE = 128


def size_plan_cache() -> None:
    """Let this thread's CuPy cuFFT plan cache hold FFT_PLAN_CACHE_SIZE plans (the same plans, made once)."""
    cache = cp.fft.config.get_plan_cache()
    if cache.get_size() < FFT_PLAN_CACHE_SIZE:
        cache.set_size(FFT_PLAN_CACHE_SIZE)


def release_plans(large: bool) -> None:
    """Drop the NUFFT plans and CuPy's cached cuFFT plans of the finished product; after a large image also
    the pruned-FFT buffers and kernel calibrations (kept after small images: the next small product
    reuses their calibrations, ~0.1-0.2 s per size)."""
    _PLANS.clear()
    cp.fft.config.get_plan_cache().clear()
    pruned = sys.modules.get("ttcalx_imager.pruned")
    if pruned is not None and large:
        pruned.clear()


@functools.lru_cache(maxsize=64)
def w_factors(width: float, half: float, n: int, tol: float, centred: bool
              ) -> Tuple[int, np.ndarray, np.ndarray]:
    """SVD factorisation exp(-2 pi i w t) = sum_k A[:, k](w) Vh[k](t) on n x n grids, w in [0, width] (centred:
    w - width / 2) and t in [-half, half], with the fewest terms K whose largest error is below tol; (K, A, Vh).
    Cached: the source products of a target (spectrum, scintillation intervals) need the same tables (an
    SVD of up to ~1000 x 1000 on the CPU, 0.2-0.5 s each)."""
    wg = np.linspace(0.0, width, n)
    tg = np.linspace(-half, half, n)
    M = np.exp(-2j * np.pi * np.outer(wg - (0.5 * width if centred else 0.0), tg))
    U, S, Vh = np.linalg.svd(M, full_matrices=False)
    K = 1
    while K < len(S) and np.abs(M - (U[:, :K] * S[:K]) @ Vh[:K]).max() >= tol:
        K += 1
    A = U[:, :K] * S[:K]
    Vk = Vh[:K].copy()
    A.flags.writeable = False
    Vk.flags.writeable = False
    return K, A, Vk


@dataclass(frozen=True)
class WBins:
    """n equal bins of the folded |w| range [0, wmax] [lambda] (``WGridder`` with w bins)."""

    n: int
    wmax: float

    @property
    def width(self) -> float:
        return self.wmax / self.n

    def centres(self) -> List[float]:
        return [(b + 0.5) * self.width for b in range(self.n)]

    def order(self, wabs: cp.ndarray) -> Tuple[cp.ndarray, List[int], cp.ndarray]:
        """(permutation that orders the samples by bin, keeping their order within a bin; the first sample of
        each bin and the end; each sample's w - lower edge of its bin, float32, in the new order)."""
        b = cp.minimum(cp.floor(wabs / np.float32(self.width)), self.n - 1).astype(cp.int32)
        order = cp.empty(wabs.size, cp.int64)
        wl = cp.empty(wabs.size, cp.float32)
        starts = [0]
        for k in range(self.n):          # a stable partition (no sort: little extra memory)
            idx = cp.flatnonzero(b == k)
            lo, hi = starts[-1], starts[-1] + int(idx.size)
            order[lo:hi] = idx
            wl[lo:hi] = cp.maximum(wabs[idx] - np.float32(k * self.width), 0)
            starts.append(hi)
            del idx
        return order, starts, wl


class WGridder:
    """Gridding and degridding of an N x N image with the full w-term, on WSClean's pixel grid.

    Sign conventions of ttcalx_imager.gridder: I(l, m) = Re sum_j c_j exp(2 pi i (u l + v m - w (n - 1))),
    samples folded to w >= 0.  Image row y, column x (WSClean/FITS [y, x] order) is at l = (x - N/2) d,
    m = (N/2 - y) d here, the pixels WSClean's wgridder images (ducc0 rows m' = -m from -N/2 to N/2 - 1):
    the NUFFT modes are shifted by one row (a phase exp(i 2 pi v d) per sample) instead of wrapping the
    row m' = -N/2 to m' = +N/2.  exp(-2 pi i w (n - 1)) = exp(-2 pi i w c0) sum_k a_k(w) b_k(t) with
    t = (n - 1) - c0 centred on the image's own range of n - 1, so that a 512-pixel field near a
    source at |w| ~ 600 lambda needs a few terms, as the full sky at zenith.  Pixels beyond the
    horizon (l^2 + m^2 > 1) are imaged with n - 1 = -1 - sqrt(l^2 + m^2 - 1) as ducc0.
    """

    def __init__(self, N: int, scale_rad: float, wmax: float, tol: float = SVD_TOL, eps: float = NUFFT_EPS,
                 pruned: bool = True, wbins: int = 1):
        """wbins > 1: the w range is cut into that many equal bins (``WBins``), each factorised about its centre
        (a_k(w - w_b) b_k(t) exp(-2 pi i w_b t), b_k tables per bin): fewer terms K, so each sample is spread
        fewer times, for more (cheap) FFTs.  The factorisation error stays below ``tol`` in every bin.  The
        samples must then be ordered by bin (``Samples(..., wbins=WBins(...))``)."""
        self.N, self.sc = N, scale_rad
        j = (cp.arange(N, dtype=cp.float64) - N // 2) * scale_rad
        r2 = j[:, None] ** 2 + (j[None, :] + scale_rad) ** 2         # raw [ix(l), iy(m)], m one row up
        nm1 = cp.where(r2 <= 1.0, -r2 / (cp.sqrt(cp.maximum(1.0 - r2, 0.0)) + 1.0),
                       -1.0 - cp.sqrt(cp.maximum(r2 - 1.0, 0.0)))
        lo = float(nm1.min())
        self.c0 = 0.5 * lo
        half = max(-0.5 * lo, 1e-12)
        span = max(wmax, 1e-6) * 2 * half
        n = 513 + 64 * int(math.ceil(span))
        self.wbins = WBins(max(int(wbins), 1), max(wmax, 1e-6)) if wbins > 1 else None
        width = self.wbins.width if self.wbins else max(wmax, 1e-6)
        wg = np.linspace(0.0, width, n)                  # w, or w - (lower edge of its bin)
        tg = np.linspace(-half, half, n)
        K, A, Vh = w_factors(width, half, n, tol, self.wbins is not None)
        self.K = K
        self.wmax = float(wg[-1]) if not self.wbins else self.wbins.wmax
        self.inv_dw = np.float32((n - 1) / wg[-1])
        self.a_re = [cp.asarray(A[:, k].real, cp.float32) for k in range(K)]
        self.a_im = [cp.asarray(A[:, k].imag, cp.float32) for k in range(K)]
        x = (nm1 - self.c0 + half) * ((n - 1) / (2 * half))      # position on the t grid
        del nm1, r2
        self.bj = cp.clip(cp.floor(x), 0, n - 2).astype(cp.int32)
        self.bt = (x - self.bj).astype(cp.float32)
        del x
        # b tables per bin: b_k(t) exp(-2 pi i w_b t) with w_b the bin centre (one bin: b_k(t))
        centres = self.wbins.centres() if self.wbins else [0.0]
        Bt = [Vh[:K] * np.exp(-2j * np.pi * wc * tg)[None, :] for wc in centres] if self.wbins else [Vh[:K]]
        self.b_re = [[cp.asarray(b[k].real, cp.float32) for k in range(K)] for b in Bt]
        self.b_im = [[cp.asarray(b[k].imag, cp.float32) for k in range(K)] for b in Bt]
        self._plan_key = (N, eps, pruned)

    def _plans(self, b: int) -> list:
        return plans(*self._plan_key, b)

    @property
    def plans(self) -> list:
        return self._plans(0)

    def release(self) -> None:
        """Drop this size's NUFFT plans: they keep the last sample coordinates and sort buffers on the GPU."""
        for b in range(self.wbins.n if self.wbins else 1):
            _PLANS.pop(self._plan_key + (b,), None)

    def _ranges(self, s: "Samples") -> List[Tuple[int, int, int]]:
        """(bin, first, end) of the samples' non-empty w bins (one range of all samples without bins)."""
        if self.wbins is None:
            return [(0, 0, s.npts)]
        if s.wbins != self.wbins:
            raise ValueError("samples not ordered by this gridder's w bins")
        return [(b, lo, hi) for b, (lo, hi) in enumerate(zip(s.bin_starts[:-1], s.bin_starts[1:])) if hi > lo]

    def _setpts(self, t: int, s: "Samples", b: int = 0, lo: int = 0, hi: Optional[int] = None) -> list:
        """Point the type-t plan (of w bin b) at the samples lo:hi, in this grid's pixel scale (the samples'
        x, y are for theirs); returns the plans."""
        pl = self._plans(b)
        key = (s.token, self.sc)
        if pl[t + 1] != key:
            if cp.cuda.runtime.memGetInfo()[0] < 64 * s.npts + (1 << 30):
                cp.get_default_memory_pool().free_all_blocks()
            x, y = s.coords(self.sc)
            if hi is not None:
                x, y = x[lo:hi], y[lo:hi]
            pl[t - 1].setpts(x, y)
            pl[t + 1] = key
        return pl

    def grid(self, s: "Samples", vis: cp.ndarray) -> cp.ndarray:
        """Weighted, unnormalised image (WSClean [y, x] order) of unfolded visibilities ``vis``."""
        c = cp.where(s.flip, cp.conj(vis), vis) * s.wt
        c *= _phase_c(-2 * np.pi * self.c0, s.wf, s.y, self.sc / s.sc)
        acc = cp.zeros((self.N, self.N), cp.float32)
        n = np.int32(self.a_re[0].size)
        if self.wbins is None:
            pl = self._setpts(1, s)
            ca = cp.empty_like(c)
            for k in range(self.K):
                _ak_times(c, s.wf, self.a_re[k], self.a_im[k], self.inv_dw, n, ca)
                _bk_acc_re(pl[0].execute(ca), self.bj, self.bt, self.b_re[0][k], self.b_im[0][k], acc)
            return acc.T[::-1, :]
        for b, lo, hi in self._ranges(s):
            pl = self._setpts(1, s, b, lo, hi)
            cb, wl = c[lo:hi], s.wl[lo:hi]
            ca = cp.empty_like(cb)
            for k in range(self.K):
                _ak_times(cb, wl, self.a_re[k], self.a_im[k], self.inv_dw, n, ca)
                _bk_acc_re(pl[0].execute(ca), self.bj, self.bt, self.b_re[b][k], self.b_im[b][k], acc)
        return acc.T[::-1, :]

    def degrid(self, s: "Samples", model_ws: cp.ndarray) -> cp.ndarray:
        """Unfolded visibilities of a model image [Jy/pixel, WSClean order] (adjoint of ``grid``)."""
        m = cp.ascontiguousarray(model_ws[::-1, :].T, dtype=cp.float32)
        q = cp.zeros(s.npts, cp.complex64)
        n = np.int32(self.a_re[0].size)
        if self.wbins is None:
            pl = self._setpts(2, s)
            for k in range(self.K):
                r = pl[1].execute(_bk_conj_times(m, self.bj, self.bt, self.b_re[0][k], self.b_im[0][k]))
                _ak_conj_acc(r, s.wf, self.a_re[k], self.a_im[k], self.inv_dw, n, q)
        else:
            for b, lo, hi in self._ranges(s):
                pl = self._setpts(2, s, b, lo, hi)
                qb, wl = q[lo:hi], s.wl[lo:hi]
                for k in range(self.K):
                    r = pl[1].execute(_bk_conj_times(m, self.bj, self.bt, self.b_re[b][k], self.b_im[b][k]))
                    _ak_conj_acc(r, wl, self.a_re[k], self.a_im[k], self.inv_dw, n, qb)
        q *= cp.conj(_phase_c(-2 * np.pi * self.c0, s.wf, s.y, self.sc / s.sc))
        return cp.where(s.flip, cp.conj(q), q)


def inversion_layout(N: int, scale_rad: float, theo_rad: float, padding: float = 1.2
                     ) -> Optional[Tuple[int, int, int, float]]:
    """WSClean 3.4's small inversion (default on; MSGridderBase::initializeMetaData, CalculateFFTSize,
    WGriddingMSGridder): the N x N image is padded to Np, imaged at the Nyquist resolution of the
    theoretical beam on Nc < Np pixels (the wgridder fills the central T = Nc / padding of them, the rest
    is zero) and Fourier-resampled to Np, then the central N are kept.  Returns (Np, Nc, T, coarse
    scale) or None when no smaller inversion size applies."""
    from ttcalx_imager.weights import padded_size
    Np = padded_size(N, padding)
    total = Np * scale_rad
    size = int(math.ceil(total * 2 / theo_rad))
    size += (4 - size % 4) % 4

    def low_primes(n: int) -> bool:
        while n > 7:
            for p in (2, 3, 5, 7):
                if n % p == 0:
                    n //= p
                    break
            else:
                return False
        return True

    while not low_primes(size) and size < Np:
        size += 4
    if size >= Np:
        return None
    Nc = max(size, 32)
    T = int(math.ceil(Nc / padding))
    T = min(T + (4 - T % 4) % 4, Nc)
    return Np, Nc, T, Np * scale_rad / Nc


def fourier_resample(img: cp.ndarray, n_out: int) -> cp.ndarray:
    """schaapcommon::fft::Resampler (square images): the spectrum's low-frequency block copied into the new
    size (the x Nyquist column only when downsampling), scaled as WSClean (values kept when upsampling,
    the sum kept when downsampling)."""
    n_in = img.shape[0]
    F = cp.fft.rfft2(img.astype(cp.float32))
    mn = min(n_in, n_out)
    mid = mn // 2
    rows = cp.arange(mn) - mid
    G = cp.zeros((n_out, n_out // 2 + 1), cp.complex64)
    G[rows % n_out, :mid] = F[rows % n_in, :mid]
    if n_in >= n_out:
        G[rows % n_out, n_out // 2] = F[rows % n_in, n_in // 2]
    return (cp.fft.irfft2(G, s=(n_out, n_out)) * (float(n_out) ** 2 / float(mn) ** 2)).astype(cp.float32)


# chgcentre's re-phasing of one sample: vis * exp(2 pi i (w_old - w_new) f / c), phase in double precision
_rephase = cp.ElementwiseKernel(
    "complex64 v, float64 dw, float64 lf", "complex64 out",
    "double s, c; sincos(6.283185307179586 * dw * lf, &s, &c); out = v * complex<float>((float)c, (float)s);",
    "fastcal_rephase")


def _take(src: np.ndarray, rows, pinned: bool) -> np.ndarray:
    """src[rows] (a copy), in page-locked memory when pinned (fast, asynchronous-capable upload)."""
    if not pinned:
        return np.ascontiguousarray(src[rows])
    view = src[rows] if isinstance(rows, slice) else None
    n = view.shape[0] if view is not None else len(rows)
    out = cupyx.empty_pinned((n,) + src.shape[1:], src.dtype)
    if view is not None:
        np.copyto(out, view)
    else:
        np.take(src, rows, axis=0, out=out)
    return out


@dataclass
class HostRows:
    """Host-side inputs of Samples for one subband's rows: the per-row target-frame uvw [m] and w change,
    the flags, natural weights and (optionally) visibilities, as read from the Stokes-I set."""

    uvw: np.ndarray
    dw: np.ndarray
    ok: np.ndarray
    natw: np.ndarray
    vis: Optional[np.ndarray]

    @classmethod
    def read(cls, sb: Subband, rows, rot: np.ndarray, with_vis: bool, pinned: bool = False) -> "HostRows":
        ti = sb.tidx[rows]
        uvw = rot[ti, sb.a1[rows]] - rot[ti, sb.a2[rows]]
        dw = sb.uvw[rows, 2] - uvw[:, 2]
        return cls(uvw, dw, _take(sb.ok, rows, pinned), _take(sb.natw, rows, pinned),
                   _take(sb.vis, rows, pinned) if with_vis else None)


def host_uvmax(sb: Subband, host: HostRows, chan_avg: int = 1) -> float:
    """Estimate of Samples(...).uvmax from the rows' host inputs (largest |uvw| times the highest unflagged
    frequency, or channel group, of each row), to choose a channel's small-inversion size before its
    samples are on the GPU; only exact to float32 rounding, which moves the size only at a boundary
    (then it is made later)."""
    ok, lamf = host.ok, sb.freqs / C_LIGHT
    if chan_avg > 1 and ok.shape[1] % chan_avg == 0:
        nr, nc = ok.shape
        ok = ok.reshape(nr, nc // chan_avg, chan_avg).any(axis=2)
        lamf = lamf.reshape(nc // chan_avg, chan_avg).mean(axis=1)
    used = ok.any(axis=1)
    if not used.any():
        return 0.0
    last = ok.shape[1] - 1 - np.argmax(ok[used, ::-1], axis=1)
    return float((np.sqrt((host.uvw[used] ** 2).sum(axis=1)) * lamf[last]).max())


class HostPrefetch:
    """Reads the HostRows of the channel expected next (the next one of the image's channel list, cyclically:
    the order of the dirty-image and major-cycle passes) in a background thread into page-locked memory,
    while the GPU works on the current one.  The data are the same as a direct read; only the timing
    changes."""

    _pool: Optional[ThreadPoolExecutor] = None
    _tables: Optional[ThreadPoolExecutor] = None

    def __init__(self, rot: np.ndarray, on_read: Optional[Callable[["Channel", HostRows], None]] = None):
        """on_read(channel, host_rows): further preparation after a read, in the tables thread."""
        self.rot = rot
        self.on_read = on_read
        self.order: List[Channel] = []
        self.pending: Optional[Tuple[Tuple[int, int, bool], Future]] = None

    @classmethod
    def background(cls, fn: Callable, *args) -> Future:
        """Run fn(*args) in the prefetch thread."""
        if cls._pool is None:
            cls._pool = ThreadPoolExecutor(1, thread_name_prefix="host-prefetch")
        return cls._pool.submit(fn, *args)

    @classmethod
    def tables(cls, fn: Callable, *args) -> Future:
        """Run fn(*args) in the thread that makes w-term tables ahead (not to delay the reads)."""
        if cls._tables is None:
            cls._tables = ThreadPoolExecutor(1, thread_name_prefix="tables-ahead")
        return cls._tables.submit(fn, *args)

    def _read(self, ch: "Channel", with_vis: bool) -> HostRows:
        host = HostRows.read(ch.subband, ch.rows, self.rot, with_vis, True)
        if self.on_read is not None:
            self.tables(self.on_read, ch, host)
        return host

    @staticmethod
    def _key(ch: "Channel", with_vis: bool) -> Tuple[int, int, bool]:
        return id(ch.subband), ch.interval, with_vis

    def _submit(self, ch: "Channel", with_vis: bool) -> None:
        self.pending = (self._key(ch, with_vis), self.background(self._read, ch, with_vis))

    def get(self, ch: "Channel", with_vis: bool) -> HostRows:
        key = self._key(ch, with_vis)
        host = None
        if self.pending is not None and self.pending[0] == key:
            host = self.pending[1].result()
        self.pending = None
        if host is None:
            host = HostRows.read(ch.subband, ch.rows, self.rot, with_vis, True)
        keys = [self._key(c, with_vis) for c in self.order]
        if key in keys:
            i = keys.index(key)
            if i + 1 < len(self.order):
                self._submit(self.order[i + 1], with_vis)
            elif not with_vis or len(self.order) > 1:      # the weights pass is followed by the dirty pass
                self._submit(self.order[0], True)
        return host


class Samples:
    """The unflagged Stokes-I samples of one subband (all or one integration) on the GPU, in the target frame."""

    def __init__(self, sb: Subband, rows, rot: np.ndarray, scale_rad: float, with_vis: bool = True,
                 chan_avg: int = 1, host: Optional[HostRows] = None, wbins: Optional[WBins] = None):
        """chan_avg > 1: groups of that many channels averaged after the phase rotation (unflagged samples, weights
        summed) and placed at the group's mean frequency (small fields only: bandwidth smearing).  host: the
        rows' host inputs if already read (HostPrefetch), else they are read here.  wbins: samples with
        visibilities are ordered by these |w| bins (a deterministic order: the same for a rebuild), for a
        ``WGridder`` with the same bins."""
        if host is None:
            host = HostRows.read(sb, rows, rot, with_vis)
        uvw_new = host.uvw
        ok = cp.asarray(host.ok)
        lamf = cp.asarray(sb.freqs / C_LIGHT)
        natw = cp.asarray(host.natw)
        dw = cp.asarray(host.dw)
        vis = None
        if chan_avg > 1 and ok.shape[1] % chan_avg == 0:
            nr, nc = ok.shape
            count = ok.reshape(nr, nc // chan_avg, chan_avg).sum(axis=2)
            if with_vis:
                vis = _rephase(cp.asarray(host.vis), dw[:, None], lamf[None, :])
                vis = cp.where(ok, vis, 0).reshape(nr, nc // chan_avg, chan_avg).sum(axis=2)
                vis = (vis / cp.maximum(count, 1)).astype(cp.complex64)
            ok = count > 0
            natw = natw[:, None] * count.astype(cp.float32)
            lamf = lamf.reshape(nc // chan_avg, chan_avg).mean(axis=1)
            del count
        nchan = ok.shape[1]
        flat = cp.flatnonzero(ok)
        del ok
        r = (flat // nchan).astype(cp.int32)
        lf = lamf[flat % nchan]
        uvw = cp.asarray(uvw_new)
        self.u, self.v, w = ((uvw[r, k] * lf).astype(cp.float32) for k in range(3))
        self.nw = natw.ravel()[flat] if natw.ndim == 2 else natw[r]
        self.vis = None
        if with_vis:
            if vis is None:
                vis = _rephase(cp.asarray(host.vis).ravel()[flat], dw[r], lf)
            else:
                vis = vis.ravel()[flat]
            self.vis = vis
        del flat, r, lf, uvw, dw, natw
        cp.cuda.get_current_stream().synchronize()      # the uploads from the host buffers are complete
        del host
        self.wbins: Optional[WBins] = None
        self.bin_starts: List[int] = []
        self.wl: Optional[cp.ndarray] = None
        if wbins is not None and with_vis:
            order, self.bin_starts, self.wl = wbins.order(cp.abs(w))
            self.u = self.u[order]                  # one array at a time (GPU memory)
            self.v = self.v[order]
            w = w[order]
            self.nw = self.nw[order]
            self.vis = self.vis[order]
            self.wbins = wbins
            del order
        self.npts = int(w.size)
        self.uvmax = float(cp.sqrt(self.u ** 2 + self.v ** 2 + w ** 2).max()) if self.npts else 0.0
        self.flip = w < 0
        sg = cp.where(self.flip, np.float32(-1), np.float32(1))
        f = np.float32(2 * np.pi * scale_rad)
        self.x = self.u * sg * f
        self.y = self.v * sg * f
        self.wf = w * sg
        del sg
        self.sc = scale_rad
        self._scaled: Optional[Tuple[float, cp.ndarray, cp.ndarray]] = None
        self.wt: Optional[cp.ndarray] = None
        self.sumw = 0.0
        self.token = object()

    def set_weights(self, wg: WeightGrid) -> None:
        self.wt = wg.weights(self.u, self.v, self.nw)
        self.sumw = float(self.wt.sum())

    def coords(self, scale_rad: float) -> Tuple[cp.ndarray, cp.ndarray]:
        """NUFFT coordinates (2 pi u scale, 2 pi v scale) for a pixel scale (for another scale, new arrays; with w
        bins kept for the next call with the same scale, so that the type-1 and type-2 plans of all bins share
        one copy)."""
        if scale_rad == self.sc:
            return self.x, self.y
        if self.wbins is None:
            f = np.float32(scale_rad / self.sc)
            return self.x * f, self.y * f
        if self._scaled is None or self._scaled[0] != scale_rad:
            f = np.float32(scale_rad / self.sc)
            self._scaled = (scale_rad, self.x * f, self.y * f)
        return self._scaled[1], self._scaled[2]

    def drop_density_inputs(self) -> None:
        """u, v and the natural weights are only needed for the weights."""
        self.u = self.v = self.nw = None

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in vars(self).values() if isinstance(a, cp.ndarray))


# ----------------------------------------------------------------------------- restoring beam

def fit_beam(psf: cp.ndarray, scale_deg: float, theo_pix: float, box_scale: float = 10.0
             ) -> Tuple[float, float, float]:
    """``_beamfit.fit_beam_host`` of a device (or host) PSF."""
    return fit_beam_host(cp.asnumpy(psf), scale_deg, theo_pix, box_scale)


_BEAM_POOL: Optional[ProcessPoolExecutor] = None
_BEAM_POOL_LOCK = threading.Lock()
_BEAM_POOL_DISABLED = False                       # the workers failed or timed out once: threads from then on


def beam_fit_pool() -> Optional[ProcessPoolExecutor]:
    """BEAM_FIT_PROCESSES worker processes for the restoring-beam fits (spawned once, without CuPy), or None
    (BEAM_FIT_PROCESSES = 0, or the workers failed earlier in this process)."""
    global _BEAM_POOL
    with _BEAM_POOL_LOCK:
        if _BEAM_POOL is None and BEAM_FIT_PROCESSES > 0 and not _BEAM_POOL_DISABLED:
            _BEAM_POOL = make_pool(BEAM_FIT_PROCESSES)
        return _BEAM_POOL


def close_beam_fit_pool() -> None:
    global _BEAM_POOL, _BEAM_POOL_DISABLED
    with _BEAM_POOL_LOCK:
        if _BEAM_POOL is not None:
            _BEAM_POOL.shutdown()
            _BEAM_POOL = None
        _BEAM_POOL_DISABLED = False


def _discard_beam_fit_pool(pool: ProcessPoolExecutor) -> None:
    """Stop a broken or stuck pool (its workers terminated) and fit in threads for the rest of the process."""
    global _BEAM_POOL, _BEAM_POOL_DISABLED
    with _BEAM_POOL_LOCK:
        _BEAM_POOL_DISABLED = True
        if _BEAM_POOL is pool:
            _BEAM_POOL = None
    for p in list((getattr(pool, "_processes", None) or {}).values()):   # a stuck fit never returns
        p.terminate()
    pool.shutdown(wait=False, cancel_futures=True)


def fit_beams(jobs: Sequence[Tuple[np.ndarray, float]], scale_deg: float,
              timeout: Optional[float] = None) -> List[Tuple[float, float, float]]:
    """fit_beam_host of each (host PSF, theoretical beam [px]): in the worker processes (the same results), or
    in threads if there are none, or if they died or did not finish within `timeout` seconds (default
    BEAM_FIT_TIMEOUT).  An exception raised by a fit itself is raised here."""
    pool = beam_fit_pool()
    if pool is not None:
        timeout = BEAM_FIT_TIMEOUT if timeout is None else timeout
        with tempfile.TemporaryDirectory(prefix="fastcal_beamfit_", dir=BEAM_FIT_DIR) as d:
            paths = [os.path.join(d, f"{i}.npy") for i in range(len(jobs))]
            for path, (p, _) in zip(paths, jobs):
                np.save(path, p)
            try:
                futures = [pool.submit(fit_beam_file, path, scale_deg, t) for path, (_, t) in zip(paths, jobs)]
                deadline = time.monotonic() + timeout
                return [f.result(timeout=max(deadline - time.monotonic(), 0.0)) for f in futures]
            except BrokenProcessPool as e:                 # a worker died (killed, out of memory)
                why = f"{type(e).__name__}: {e}"
            except FutureTimeout:
                why = f"not done after {timeout:.0f} s"
            except RuntimeError as e:                      # submit after a concurrent discard; else the fit's own
                if "after shutdown" not in str(e):
                    raise
                why = f"{type(e).__name__}: {e}"
            log.warning("Beam-fit worker processes unavailable (%s); fitting in threads from now on", why)
            _discard_beam_fit_pool(pool)                   # before the files go: no worker still reads them
    with ThreadPoolExecutor(min(BEAM_FIT_THREADS, len(jobs)) or 1) as tp:
        return list(tp.map(lambda j: fit_beam_host(j[0], scale_deg, j[1]), jobs))


# ----------------------------------------------------------------------------- CLEAN

_JOINED_HOGBOM = r"""
extern "C" __global__ void hogbom_joined(const float* __restrict__ psf, const int pn, const int pc, const int nch,
    const int* __restrict__ px, const int* __restrict__ py, float* val, const float* __restrict__ fac,
    const float* __restrict__ cw, const float* __restrict__ P, float* comp, const int K,
    const float gain, const float thresh, const int maxiter, int* out_niter, float* out_peak)
{
    // Hogbom CLEAN of nch joined channels on K candidate pixels (px, py).  val, comp: [nch][K] residual
    // values and component sums; the peak is |sum_c cw[c] val[c]| * fac (weighted channel average,
    // local-RMS factor); a component's channel values are P (the spectral-fit projection) applied to the
    // channel values at the peak, times gain; psf: [nch][pn][pn] with centre pc.
    __shared__ float sv[1024];
    __shared__ int si[1024];
    __shared__ float amp[64];
    const int tid = threadIdx.x, nt = blockDim.x;
    int it = 0;
    float peak = 0.f;
    for (; it < maxiter; ++it) {
        float best = -1.f; int bi = -1;
        for (int k = tid; k < K; k += nt) {
            float s = 0.f;
            for (int c = 0; c < nch; ++c) s += cw[c] * val[(size_t)c * K + k];
            const float a = fabsf(s) * fac[k];
            if (a > best) { best = a; bi = k; }
        }
        sv[tid] = best; si[tid] = bi;
        __syncthreads();
        for (int s = nt >> 1; s > 0; s >>= 1) {
            if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
            __syncthreads();
        }
        peak = sv[0];
        const int ip = si[0];
        if (peak <= thresh || ip < 0) break;
        if (tid < nch) {
            float f = 0.f;
            for (int c = 0; c < nch; ++c) f += P[tid * nch + c] * val[(size_t)c * K + ip];
            amp[tid] = gain * f;
        }
        __syncthreads();
        if (tid < nch) comp[(size_t)tid * K + ip] += amp[tid];
        const int x0 = px[ip], y0 = py[ip];
        for (int k = tid; k < K; k += nt) {
            const int dx = px[k] - x0 + pc, dy = py[k] - y0 + pc;
            if (dx >= 0 && dx < pn && dy >= 0 && dy < pn)
                for (int c = 0; c < nch; ++c)
                    val[(size_t)c * K + k] -= amp[c] * psf[((size_t)c * pn + dy) * pn + dx];
        }
        __syncthreads();
    }
    if (tid == 0) { *out_niter = it; *out_peak = peak; }
}
"""
_hogbom_joined = cp.RawKernel(_JOINED_HOGBOM, "hogbom_joined")
MAX_JOINED_CHANNELS = 64
BEAM_FIT_THREADS = 8
# worker processes for the restoring-beam fits (0: threads of the imager process, as before)
BEAM_FIT_PROCESSES = 4
# a batch of fits (one product's channels) not done in the workers after this long is fitted in threads
BEAM_FIT_TIMEOUT = 300.0
# where the PSFs are handed to the fit workers (RAM disk; None: the system's temporary directory)
BEAM_FIT_DIR = "/dev/shm" if os.path.isdir("/dev/shm") else None
# images at least this large use one small-inversion size for all their channels
SHARED_INVERSION_MIN_SIZE = 2048
# samples are kept across major cycles for images up to this size, leaving this much device memory free
CACHE_MAX_SIZE = 1024
CACHE_RESERVE_BYTES = 7e9


def local_rms_factor(image: cp.ndarray, theo_pix: float, window: float) -> Tuple[cp.ndarray, float]:
    """radler local RMS: sqrt of image^2 smoothed by a Gaussian of FWHM window x theoretical beam; returns the
    peak weighting min(rms) / rms and min(rms), the minimum over the whole image ("Lowest RMS in image")."""
    rms = rms_image(image, theo_pix, window)
    minrms = float(rms[rms > 0].min())
    return (minrms / cp.maximum(rms, minrms)).astype(cp.float32), minrms


def spectral_projection(freqs: np.ndarray, weights: np.ndarray, nterms: int) -> np.ndarray:
    """P with P @ values = the weighted least-squares polynomial (``nterms`` terms in frequency) evaluated
    at ``freqs`` (WSClean -fit-spectral-pol; the identity when there is no fit or nterms >= channels)."""
    n = len(freqs)
    if nterms <= 0 or nterms >= n:
        return np.eye(n)
    x = freqs / freqs.mean() - 1.0
    X = np.vander(x, nterms, increasing=True)
    W = np.diag(weights / weights.sum())
    return X @ np.linalg.solve(X.T @ W @ X, X.T @ W)


class JoinedClean:
    """radler generic CLEAN (sub-minor optimisation) over one or more joined channels."""

    def __init__(self, psfs: Sequence[cp.ndarray], weights: np.ndarray, freqs: np.ndarray, spec: CleanSpec,
                 stages: Optional[Stages] = None):
        self.stages = stages or Stages()
        self.nch = len(psfs)
        if self.nch > MAX_JOINED_CHANNELS:
            raise ValueError(f"{self.nch} joined channels; at most {MAX_JOINED_CHANNELS}")
        self.N = int(psfs[0].shape[0])
        self.spec = spec
        self.psf = cp.ascontiguousarray(cp.stack(psfs).astype(cp.float32))
        self.cw = weights / weights.sum()
        self.cw_d = cp.asarray(self.cw, cp.float32)
        nterms = spec.fit_spectral_pol if spec.join_channels else 0
        self.P = cp.asarray(spectral_projection(np.asarray(freqs, float), self.cw, nterms), cp.float32)
        self.mask = (horizon_mask(self.N, spec.scale_deg, spec.horizon_deg) if spec.horizon_deg is not None
                     else cp.ones((self.N, self.N), bool))
        self.cv = Convolver(self.N, self.N, extra=1)
        self.kpsf = [self.cv.kfft(p) for p in self.psf]

    def integrated(self, stack: cp.ndarray) -> cp.ndarray:
        """Weighted channel average (radler ImageSet linear integration)."""
        return cp.tensordot(self.cw_d, stack, axes=1)

    def minor(self, R: cp.ndarray, M: cp.ndarray, stop: float, fac: cp.ndarray, region: cp.ndarray,
              maxiter: int, nit: int) -> Tuple[cp.ndarray, int]:
        """radler GenericClean minor loop with sub-minor optimisation (SubMinorLoop::Run): the pixels of
        ``region`` whose weighted peak value is >= ``stop`` are selected once, Hogbom CLEAN runs on them
        until their peak is <= ``stop``, then the full residuals are updated by FFT convolution with the
        PSFs (CorrectResidualDirty).  R, M are updated in place."""
        N, nch = self.N, self.nch
        a = cp.where(region, cp.abs(self.integrated(R)) * fac, 0)
        ys, xs = cp.nonzero(a >= stop)
        K = int(ys.size)
        if K == 0 or nit >= maxiter:
            return R, nit
        val = cp.ascontiguousarray(R[:, ys, xs])
        comp = cp.zeros((nch, K), cp.float32)
        out = cp.zeros(2, cp.int32)
        _hogbom_joined((1,), (1024,), (self.psf, np.int32(N), np.int32(N // 2), np.int32(nch),
                                       xs.astype(cp.int32), ys.astype(cp.int32), val,
                                       cp.ascontiguousarray(fac[ys, xs], dtype=cp.float32), self.cw_d, self.P,
                                       comp, np.int32(K), np.float32(self.spec.gain), np.float32(stop),
                                       np.int32(maxiter - nit), out[0:1], out[1:2]))
        n = int(out[0].get())
        if n:
            for c in range(nch):
                dm = cp.zeros((N, N), cp.float32)
                dm[ys, xs] = comp[c]
                M[c] += dm
                R[c] -= self.cv(dm, self.kpsf[c])
        return R, nit + n

    def deconvolve(self, R: cp.ndarray, residual_fn: Callable[[cp.ndarray], cp.ndarray], theo_pix: float,
                   max_major: int = 20) -> Tuple[cp.ndarray, cp.ndarray, Dict]:
        """WSClean/radler major-cycle driver (as ttcalx_imager.clean.deconvolve_multiscale).

        Each minor loop stops at max(threshold, (1 - mgain) * peak), then residual_fn(M) recomputes the
        residuals from the visibilities.  With -auto-mask, phase 1 cleans to auto_mask * sigma (local-RMS
        weighted with -local-rms), then the component pixels become the mask and phase 2 cleans inside it
        to auto_threshold * sigma.  sigma is the MAD noise of the whole image, or with -local-rms in
        phase 1 the lowest local RMS, as WSClean logs them.  Returns (R, M, info)."""
        sp = self.spec
        N = self.N
        M = cp.zeros_like(R)
        ones = cp.ones((N, N), cp.float32)
        phase = 1 if sp.auto_mask else 2
        automask = None
        nit = nmajor = 0
        majors: List[Dict] = []
        while True:
            with self.stages("clean: noise / local RMS"):
                I = self.integrated(R)
                if sp.local_rms and phase == 1:
                    fac, sigma = local_rms_factor(I, theo_pix, sp.local_rms_window)
                else:
                    fac = ones
                    sigma = mad_std(I) if (sp.auto_mask or sp.auto_threshold) else 0.0
            region = self.mask if automask is None else (self.mask & automask)
            peak = float(cp.where(region, cp.abs(I) * fac, 0).max())
            level = sp.auto_mask if phase == 1 else sp.auto_threshold
            thr = max(sp.threshold, level * sigma)
            stop = max(thr, (1.0 - sp.mgain) * peak)
            majors.append(dict(phase=phase, sigma=sigma, peak=peak, stop=stop, nit=nit))
            if peak < thr or peak == 0.0:
                if phase == 1:
                    phase, automask = 2, (M != 0).any(axis=0)
                    continue
                break
            done_before = nit
            with self.stages("clean: minor loops"):
                R, nit = self.minor(R, M, stop, fac, region, sp.niter, nit)
            if nit > done_before:
                R = residual_fn(M)
                nmajor += 1
            if nit == done_before or nit >= sp.niter or nmajor >= max_major:
                break
            if stop <= thr * (1 + 1e-7):
                if phase == 1:
                    phase, automask = 2, (M != 0).any(axis=0)
                    continue
                break
        return R, M, dict(niter=nit, nmajor=nmajor, majors=majors)


# ----------------------------------------------------------------------------- products

@dataclass
class Channel:
    """One output channel: a subband, all integrations (interval -1) or one."""

    subband: Subband
    interval: int = -1

    @property
    def rows(self) -> np.ndarray:
        return self.subband.rows(self.interval)


@dataclass
class Cleaned:
    """CLEAN result of the output channels of one run before restoration (device arrays)."""

    residual: List[cp.ndarray]
    model: List[cp.ndarray]
    psf: List[cp.ndarray]
    sumw: List[float]           # imaging-weight sum per channel (0: no data)
    theo: List[float]           # WSClean theoretical beam per channel [px]
    info: Dict

    @staticmethod
    def merge(parts: Sequence["Cleaned"]) -> "Cleaned":
        return Cleaned(*(sum((getattr(p, f) for p in parts), []) for f in ("residual", "model", "psf", "sumw", "theo")),
                       info=dict(channels=[p.info for p in parts]))


@dataclass
class Restored:
    images: List[np.ndarray]    # per channel, host float32
    beams: List[Tuple[float, float, float]]
    mfs: Optional[np.ndarray]
    mfs_beam: Optional[Tuple[float, float, float]]
    info: Dict


class ProductImager:
    """Images, cleans and restores the output channels of one WSClean-equivalent run."""

    def __init__(self, spec: CleanSpec, rot: np.ndarray, wmax: float, uvwmax: float, cache_bytes: float,
                 stages: Optional[Stages] = None, pruned: bool = True, chan_avg: int = 1,
                 accuracy: float = NUFFT_EPS, w_bins: int = 1):
        """w_bins > 1: w-term factorisation in that many |w| bins (``WGridder``)."""
        self.stages = stages or Stages()
        self.accuracy = accuracy
        self.uvwmax = uvwmax
        self.chan_avg = chan_avg
        self.spec = spec
        self.rot = rot
        self.sc = math.radians(spec.scale_deg)
        self.cache_bytes = cache_bytes
        self.wmax = wmax * 1.0001 + 1e-6
        self.w_bins = max(int(w_bins), 1)
        self.wbins = WBins(self.w_bins, self.wmax) if self.w_bins > 1 else None
        self.pruned = pruned
        self._coarse: Dict[Tuple[int, float], WGridder] = {}
        self._full: Optional[WGridder] = None
        self._last: Optional[Tuple[int, float]] = None
        # w-term tables (CPU SVD) of the sizes expected next, made in a background thread: of the shared
        # size of a large image at once, of each channel's size when its rows have been prefetched
        self._ahead: Dict[Tuple[int, float], Future] = {}
        shared = spec.size >= SHARED_INVERSION_MIN_SIZE
        self._prefetch = HostPrefetch(rot, None if shared else self._tables_ahead_for)
        if shared and uvwmax > 0:
            fut = self._reserve(self._layout(uvwmax))
            if fut is not None:
                HostPrefetch.tables(self._make_tables, fut, self._layout(uvwmax))

    @property
    def G(self) -> WGridder:
        """Gridder of the full N x N image (made when an image needs no small inversion)."""
        if self._full is None:
            with self.stages("w-term tables"):
                self._full = WGridder(self.spec.size, self.sc, self.wmax, self.accuracy, self.accuracy,
                                      self.pruned, self.w_bins)
        return self._full

    def _layout(self, uvmax: float) -> Optional[Tuple[int, int, int, float]]:
        return inversion_layout(self.spec.size, self.sc, 1.0 / uvmax) if uvmax > 0 else None

    def _reserve(self, lay: Optional[Tuple[int, int, int, float]]) -> Optional[Future]:
        """A future for the coarse gridder of a layout that neither exists nor is being made, else None."""
        if lay is None or (lay[2], lay[3]) in self._coarse or (lay[2], lay[3]) in self._ahead:
            return None
        fut: Future = Future()
        self._ahead[(lay[2], lay[3])] = fut
        return fut

    def _make_tables(self, fut: Future, lay: Tuple[int, int, int, float]) -> None:
        try:
            fut.set_result(WGridder(lay[2], lay[3], self.wmax, self.accuracy, self.accuracy, self.pruned,
                                    self.w_bins))
        except Exception as e:                  # raised in the imaging thread if it needs this gridder
            fut.set_exception(e)

    def _tables_ahead_for(self, ch: Channel, host: HostRows) -> None:
        """Speculative (in the tables thread): the layout the channel's samples will have and its tables; a
        different layout is simply made later."""
        try:
            lay = self._layout(host_uvmax(ch.subband, host, self.chan_avg))
        except Exception:
            log.debug("No layout ahead for %.0f MHz", ch.subband.mhz, exc_info=True)
            return
        fut = self._reserve(lay)
        if fut is not None:
            self._make_tables(fut, lay)

    def _inversion(self, s: Samples):
        """(Np, Nc, T, coarse gridder) of WSClean's small inversion for these samples, or None."""
        # large images: one inversion size for all channels (that of the highest frequency), so that one set
        # of NUFFT plans stays on the GPU (WSClean sizes each channel; full-sky noise and fluxes unchanged)
        lay = self._layout(self.uvwmax if self.spec.size >= SHARED_INVERSION_MIN_SIZE else s.uvmax)
        if lay is None:
            return None
        Np, Nc, T, sc_c = lay
        key = (T, sc_c)
        if self._last is not None and self._last != key:
            self._coarse[self._last].release()      # each channel has its own size: keep one set of plans
        self._last = key
        if key not in self._coarse:
            with self.stages("w-term tables"):
                ahead = self._ahead.pop(key, None)
                self._coarse[key] = (ahead.result() if ahead is not None else
                                     WGridder(T, sc_c, self.wmax, self.accuracy, self.accuracy, self.pruned,
                                              self.w_bins))
        return Np, Nc, T, self._coarse[key]

    def grid(self, s: Samples, vis: cp.ndarray) -> cp.ndarray:
        """Unnormalised image of the samples as WSClean makes it (small inversion and resampling, or direct)."""
        if self.spec.size > CACHE_MAX_SIZE:          # large images: hand cached blocks back before each pass
            cp.get_default_memory_pool().free_all_blocks()
        inv = self._inversion(s)
        if inv is None:
            return self.G.grid(s, vis)
        Np, Nc, T, G = inv
        coarse = cp.zeros((Nc, Nc), cp.float32)
        d = (Nc - T) // 2
        coarse[d:d + T, d:d + T] = G.grid(s, vis)
        o = (Np - self.spec.size) // 2
        return fourier_resample(coarse, Np)[o:o + self.spec.size, o:o + self.spec.size]

    def degrid(self, s: Samples, model: cp.ndarray) -> cp.ndarray:
        """Model visibilities as WSClean predicts them (model resampled to the inversion size, or direct)."""
        inv = self._inversion(s)
        if inv is None:
            return self.G.degrid(s, model)
        Np, Nc, T, G = inv
        N = self.spec.size
        o = (Np - N) // 2
        padded = cp.zeros((Np, Np), cp.float32)
        padded[o:o + N, o:o + N] = model
        d = (Nc - T) // 2
        return G.degrid(s, cp.ascontiguousarray(fourier_resample(padded, Nc)[d:d + T, d:d + T]))

    def image(self, channels: Sequence[Channel]) -> Restored:
        """Joined channels share weights and CLEAN; otherwise each channel is an independent image."""
        return self.restore(self.clean(channels))

    def clean(self, channels: Sequence[Channel]) -> Cleaned:
        """Weights, dirty images, PSFs and CLEAN of one run.  If the GPU runs out of memory, the run is repeated
        without keeping samples across major cycles (same result)."""
        cleaned = None
        self._prefetch.order = list(channels)
        try:
            cleaned = self._clean_all(channels)
        except cp.cuda.memory.OutOfMemoryError:
            if self.cache_bytes <= 0:
                raise
            log.warning("GPU out of memory; imaging again without the sample cache")
        if cleaned is None:                 # outside the handler: the failed attempt's arrays are released
            self.cache_bytes = 0
            cp.get_default_memory_pool().free_all_blocks()
            cleaned = self._clean_all(channels)
        return cleaned

    def _clean_all(self, channels: Sequence[Channel]) -> Cleaned:
        if self.spec.join_channels:
            return self._clean(channels)
        return Cleaned.merge([self._clean([ch]) for ch in channels])

    def _weight_grid(self) -> WeightGrid:
        sp = self.spec
        return WeightGrid(sp.size, self.sc, sp.robust, sp.taper_inner_tukey or None)

    def _clean(self, channels: Sequence[Channel]) -> Cleaned:
        """Weights, dirty images and PSFs, CLEAN with exact major cycles."""
        sp, N = self.spec, self.spec.size
        st = self.stages
        t0 = time.perf_counter()

        def part(ch: Channel, vis: bool = True) -> Samples:
            if N > CACHE_MAX_SIZE:
                cp.get_default_memory_pool().free_all_blocks()
            with st("rotate + upload samples"):
                return Samples(ch.subband, ch.rows, self.rot, self.sc, with_vis=vis, chan_avg=self.chan_avg,
                               host=self._prefetch.get(ch, vis), wbins=self.wbins)

        shared = None
        if len(channels) > 1:              # -join-channels: MF weighting over all output channels
            shared = self._weight_grid()
            for ch in channels:
                s = part(ch, False)
                with st("weights"):
                    shared.add(s.u, s.v, s.nw)
                del s
            with st("weights"):
                shared.finalize()
        cache: Dict[int, Samples] = {}
        weights: Dict[int, Tuple[np.ndarray, float]] = {}
        free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
        budget = [max(0.0, min(self.cache_bytes, free - CACHE_RESERVE_BYTES)) if N <= CACHE_MAX_SIZE else 0.0]

        def samples(i: int) -> Samples:
            """Samples of channel i: kept on the GPU within the budget, else rebuilt with the stored weights."""
            if i in cache:
                return cache[i]
            cp.get_default_memory_pool().free_all_blocks()
            s = part(channels[i])
            with st("weights"):
                if i in weights:
                    s.wt, s.sumw = cp.asarray(weights[i][0]), weights[i][1]
                else:
                    wg = shared
                    if wg is None:
                        wg = self._weight_grid()
                        wg.add(s.u, s.v, s.nw)
                        wg.finalize()
                    s.set_weights(wg)
                s.drop_density_inputs()
            if s.nbytes <= budget[0]:
                cache[i] = s
                budget[0] -= s.nbytes
            elif i not in weights:
                weights[i] = (cp.asnumpy(s.wt), s.sumw)
            return s

        R, psfs, sumw, theo, freqs, npts = [], [], [], [], [], []
        for i, ch in enumerate(channels):
            s = samples(i)
            freqs.append(float(ch.subband.freqs.mean()))
            npts.append(s.npts)
            if s.npts == 0 or s.sumw <= 0:
                R.append(cp.zeros((N, N), cp.float32))
                psfs.append(cp.zeros((N, N), cp.float32))
                sumw.append(0.0)
                theo.append(1.0)
                del s
                continue
            with st("grid (NUFFT + w-terms)"):
                R.append(self.grid(s, s.vis) / s.sumw)
                p = self.grid(s, cp.ones(s.npts, cp.complex64))
                psfs.append(p / p[N // 2, N // 2])
            sumw.append(s.sumw)
            theo.append(1.0 / s.uvmax / self.sc)
            del s, p                 # before the next channel's samples are built
        t_dirty = time.perf_counter() - t0
        M = [cp.zeros((N, N), cp.float32) for _ in channels]
        live = [i for i, w in enumerate(sumw) if w > 0]
        info = dict(samples=npts, wmax=self.wmax, seconds_dirty=t_dirty,
                    inversions=sorted([k[0] for k in self._coarse]) or [self.spec.size],
                    w_terms=sorted({g.K for g in list(self._coarse.values()) + [self._full] if g is not None}),
                    w_bins=self.w_bins)
        if live and sp.niter > 0:
            wts = np.asarray([sumw[i] for i in live])
            theo_mfs = min(theo[i] for i in live)
            with st("clean: PSF FFTs"):
                D = JoinedClean([psfs[i] for i in live], wts, np.asarray([freqs[i] for i in live]), sp, st)

            def residual(Ml: cp.ndarray) -> cp.ndarray:
                out = []
                for j, i in enumerate(live):
                    s = samples(i)
                    m = Ml[j]
                    with st("predict (degrid)"):
                        pred = self.degrid(s, m)
                    with st("grid (NUFFT + w-terms)"):
                        out.append(self.grid(s, s.vis - pred) / s.sumw)
                    del pred, s
                return cp.stack(out)

            Rl, Ml, cinfo = D.deconvolve(cp.stack([R[i] for i in live]), residual, theo_mfs)
            for j, i in enumerate(live):
                R[i], M[i] = Rl[j], Ml[j]
            info.update(cinfo)
        cache.clear()
        info.update(seconds_clean=time.perf_counter() - t0 - t_dirty, model_flux=[float(m.sum()) for m in M])
        return Cleaned(R, M, psfs, sumw, theo, info)

    def _restore(self, R: cp.ndarray, M: cp.ndarray, beam: Tuple[float, float, float]) -> np.ndarray:
        """Residual + model convolved with the (peak 1) restoring beam, as WSClean's restored image."""
        if not bool(cp.any(M)):
            return cp.asnumpy(R)
        k, h = gaussian_kernel(self.spec.size, *beam, self.spec.scale_deg)
        cv = Convolver(self.spec.size, 2 * h + 1, extra=1)
        return cp.asnumpy(R + cv(M, cv.kfft(k)))

    def restore(self, c: Cleaned, stages: Optional[Stages] = None) -> Restored:
        """Channel images with their own fitted beams; MFS = weighted channel averages, MFS beam.  The beam
        fits (CPU) run in parallel threads.  stages: timing record when run in another thread."""
        st = stages or self.stages
        size_plan_cache()
        N, scale = self.spec.size, self.spec.scale_deg
        live = [i for i, w in enumerate(c.sumw) if w > 0]
        jobs = [(c.psf[i], c.theo[i]) for i in live]
        mfs = len(c.sumw) > 1 and live
        if mfs:
            wts = np.asarray([c.sumw[i] for i in live])
            cw = cp.asarray(wts / wts.sum(), cp.float32)
            avg = (lambda X: cp.tensordot(cw, cp.stack([X[i] for i in live]), axes=1))
            jobs.append((avg(c.psf), min(c.theo[i] for i in live)))
        with st("restoring beam fit (CPU)"):
            fitted = fit_beams([(cp.asnumpy(p), theo) for p, theo in jobs], scale)
        beam = dict(zip(live, fitted))
        images = [np.zeros((N, N), np.float32)] * len(c.sumw)
        beams = [(0.0, 0.0, 0.0)] * len(c.sumw)
        with st("restore"):
            for i in live:
                images[i] = self._restore(c.residual[i], c.model[i], beam[i])
                beams[i] = beam[i]
            if not mfs:
                return Restored(images, beams, None, None, c.info)
            return Restored(images, beams, self._restore(avg(c.residual), avg(c.model), fitted[-1]), fitted[-1],
                            c.info)


# ----------------------------------------------------------------------------- driver

def max_uvw(subbands: Sequence[Subband], rot: np.ndarray) -> Tuple[float, float]:
    """Largest |w| and |uvw| [lambda] of the unflagged samples in the target frame."""
    wmax = uvwmax = 0.0
    for sb in subbands:
        used = sb.ok.any(axis=1)
        if not used.any():
            continue
        ti = sb.tidx[used]
        uvw = rot[ti, sb.a1[used]] - rot[ti, sb.a2[used]]
        fmax = float(sb.freqs[sb.ok.any(axis=0)].max()) / C_LIGHT
        wmax = max(wmax, float(np.abs(uvw[:, 2]).max()) * fmax)
        uvwmax = max(uvwmax, float(np.sqrt((uvw ** 2).sum(axis=1)).max()) * fmax)
    return wmax, uvwmax


def rotation_table(info: ArrayInfo, times: np.ndarray, ra: float, dec: float) -> np.ndarray:
    """Per-integration J2000 antenna uvw [m] (nint, nant, 3) for the phase centre (ra, dec), as chgcentre."""
    return np.stack([measures_uvw(info.ant_pos, float(t), ra, dec) for t in times])


def phase_centre(radec: str) -> Tuple[float, float]:
    """(ra, dec) rad of a chgcentre 'XXhYYmZZs +DDdMMmSSs' string, as chgcentre parses it."""
    try:
        return parse_phase_centre_chgcentre(radec)
    except ValueError:
        return parse_phase_centre(radec)


def write_fits(path: str, image: np.ndarray, header: fits.Header) -> str:
    """Write the image atomically (a temporary name, then renamed), so a reader never sees a partial file."""
    tmp = path + ".part"
    fits.writeto(tmp, np.asarray(image, np.float32)[None, None], header, overwrite=True)
    os.replace(tmp, path)
    return path


def wsclean_crval(h: fits.Header, ra: float, dec: float) -> None:
    """CRVAL1/2 as WSClean writes them: the phase centre's angles in degrees as stored in the MS (RA in
    (-180, 180], e.g. -9.15 for Cas A, not 350.85), with CFITSIO's 15 significant digits."""
    ra = math.remainder(ra, 2 * math.pi)
    h["CRVAL1"] = float(f"{ra * 180.0 / math.pi:.15g}")
    h["CRVAL2"] = float(f"{dec * 180.0 / math.pi:.15g}")


def write_horizon_mask(prefix: str, spec: CleanSpec) -> str:
    """<prefix>-horizon-mask.fits as WSClean writes it (1 where cleaning is allowed)."""
    N = spec.size
    mask = (horizon_mask(N, spec.scale_deg, spec.horizon_deg) if spec.horizon_deg is not None
            else cp.ones((N, N), bool))
    h = make_header(N, spec.scale_deg, 0.0, 0.0, [0.0], [0.0], 0.0)
    del h["TELESCOP"]
    h["ORIGIN"] = "ovro_fastcal"
    return write_fits(f"{prefix}-horizon-mask.fits", cp.asnumpy(mask).astype(np.float32), h)


def write_product(prefix: str, res: Restored, channels: Sequence[Channel], spec: CleanSpec, info: ArrayInfo,
                  ra: float, dec: float, history: str) -> List[str]:
    """Channel and MFS images with WSClean names and headers (one channel: <prefix>-image.fits)."""
    files = []
    tstart = min(float(ch.subband.times[max(ch.interval, 0)]) for ch in channels)

    def header(freqs, widths, beam):
        h = make_header(spec.size, spec.scale_deg, ra, dec, freqs, widths, tstart, beam=beam,
                        telescope=info.telescope, observer=info.observer, obj=info.field_name,
                        history=[history], extra={"ORIGIN": "ovro_fastcal"})
        wsclean_crval(h, ra, dec)
        return h

    if len(channels) == 1:
        sb = channels[0].subband
        return [write_fits(f"{prefix}-image.fits", res.images[0], header(sb.freqs, sb.chan_width, res.beams[0]))]
    for i, (ch, img, beam) in enumerate(zip(channels, res.images, res.beams)):
        sb = ch.subband
        files.append(write_fits(f"{prefix}-{i:04d}-image.fits", img, header(sb.freqs, sb.chan_width, beam)))
    if res.mfs is not None:
        freqs = np.concatenate([ch.subband.freqs for ch in channels])
        widths = np.concatenate([ch.subband.chan_width for ch in channels])
        files.append(write_fits(f"{prefix}-MFS-image.fits", res.mfs, header(freqs, widths, res.mfs_beam)))
    return files


def wsclean_history(spec: CleanSpec, nchan: int, intervals: int) -> str:
    opts = [f"-size {spec.size} {spec.size}", f"-scale {spec.scale_deg:g}", f"-weight briggs {spec.robust:g}",
            f"-niter {spec.niter}", f"-mgain {spec.mgain:g}"]
    if spec.taper_inner_tukey:
        opts.append(f"-taper-inner-tukey {spec.taper_inner_tukey:g}")
    if spec.horizon_deg is not None:
        opts.append(f"-horizon-mask {spec.horizon_deg:g}deg")
    if spec.auto_mask:
        opts.append(f"-auto-mask {spec.auto_mask:g}")
    if spec.auto_threshold:
        opts.append(f"-auto-threshold {spec.auto_threshold:g}")
    if spec.local_rms:
        opts.append("-local-rms")
    if spec.join_channels and nchan > 1:
        opts.append("-join-channels")
        if spec.fit_spectral_pol:
            opts.append(f"-fit-spectral-pol {min(spec.fit_spectral_pol, nchan)}")
    if intervals > 1:
        opts.append(f"-intervals-out {intervals}")
    opts.append(f"-channels-out {nchan}")
    return "ovro_fastcal GPU imager emulating wsclean -pol I " + " ".join(opts)


def wait_for(path: str, timeout: float) -> None:
    t0 = time.monotonic()
    while not os.path.exists(path):
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"{path} did not appear within {timeout:.0f} s")
        time.sleep(0.1)


def product_order(req: ImagingRequest) -> List[Tuple[int, ProductRequest]]:
    """(target index, product) in the order this process takes them: as requested or, when the products are
    claimed from a directory shared with other processes, its planned ones largest expected cost first,
    then the others smallest first (those another process would image last)."""
    units = [(ti, p) for ti, t in enumerate(req.targets) for p in t.products]
    if not req.claim_dir:
        return units
    mine = [u for u in units if u[1].prefix in set(req.planned)]
    rest = [u for u in units if u[1].prefix not in set(req.planned)]
    return sorted(mine, key=lambda u: -u[1].cost) + sorted(rest, key=lambda u: u[1].cost)


def claim(claim_dir: str, prefix: str) -> bool:
    """Atomically claim a product for this process (exclusive create of <claim_dir>/<name>)."""
    try:
        fd = os.open(os.path.join(claim_dir, os.path.basename(prefix)), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def run(req: ImagingRequest) -> Dict:
    """Image the requested targets from the shared Stokes-I set; returns the summary (files, timings with a
    per-stage breakdown, per-product info).  FITS files are written in a background thread."""
    t0 = time.perf_counter()
    st = Stages()
    pool = beam_fit_pool()                        # its workers start while CUDA starts
    if pool is not None:
        for _ in range(BEAM_FIT_PROCESSES):
            pool.submit(math.sqrt, 1.0)
    with st("start-up: CUDA and cuFFT"):          # overlaps the preparation of the Stokes-I set
        size_plan_cache()
        plans(64, NUFFT_EPS, req.nufft_pruned)
    with st("wait for the Stokes-I set"):
        wait_for(os.path.join(req.set_dir, "READY"), req.wait_seconds)
    with st("map the Stokes-I set"):
        subbands, info = load_stokes_i(req.set_dir)
    times = subbands[0].times
    live = [sb for sb in subbands if sb.live]
    dead = [sb.mhz for sb in subbands if not sb.live]
    if dead:
        log.warning("Subbands fully flagged, excluded from imaging: %s MHz", dead)
    summary: Dict = dict(files={}, timings={}, products={}, dead_subbands_mhz=dead)
    nint = len(times)
    writes: List = []
    write_seconds = [0.0]
    lock = threading.Lock()

    def write(prefix, res, channels, spec, ra, dec, hist) -> List[str]:
        t = time.perf_counter()
        files = write_product(prefix, res, channels, spec, info, ra, dec, hist)
        with lock:
            write_seconds[0] += time.perf_counter() - t
        return files

    rotations: Dict[int, Tuple[float, float, np.ndarray]] = {}

    def rotation(ti: int) -> Tuple[float, float, np.ndarray]:
        if ti not in rotations:
            ra, dec = phase_centre(req.targets[ti].radec)
            with st("phase rotation (measures uvw)"):
                rotations[ti] = (ra, dec, rotation_table(info, times, ra, dec))
            log.info("Imaging %s at %s", req.targets[ti].name, req.targets[ti].radec)
        return rotations[ti]

    def write_restored(prefix, restored, channels, spec, ra, dec, hist) -> List[str]:
        return write(prefix, restored.result(), channels, spec, ra, dec, hist)

    pending: List[Tuple[str, Stages, List[Tuple[Stages, Future]]]] = []
    with ThreadPoolExecutor(1) as writer, ThreadPoolExecutor(1) as restorer:
        for ti, prod in (product_order(req) if live else []):
            if req.claim_dir and not claim(req.claim_dir, prod.prefix):
                continue
            radec = req.targets[ti].radec
            ra, dec, rot = rotation(ti)
            t2 = time.perf_counter()
            spec = prod.spec
            name = os.path.basename(prod.prefix)
            chans = [sb for sb in live if prod.min_mhz <= sb.mhz <= prod.max_mhz]
            if not chans:
                log.warning("Skipping %s: no live subbands in %d-%d MHz", name, prod.min_mhz, prod.max_mhz)
                continue
            if prod.per_interval and nint < 2:
                log.info("Skipping %s: only one integration", name)
                continue
            os.makedirs(os.path.dirname(prod.prefix), exist_ok=True)
            pst = Stages()
            imager = ProductImager(spec, rot, *max_uvw(chans, rot), req.gpu_cache_gb * 1e9, pst,
                                   req.nufft_pruned, prod.chan_avg, prod.accuracy, prod.w_bins)
            futures = [writer.submit(write_horizon_mask, prod.prefix, spec)]
            pinfo: Dict = {}
            # small images: each interval's restoration (CPU beam fits) runs in a thread while the GPU
            # cleans the next interval; large ones are restored in turn (GPU memory)
            overlap = spec.size <= CACHE_MAX_SIZE
            restores: List[Tuple[Stages, Future]] = []
            for t in (range(nint) if prod.per_interval else [-1]):
                channels = [Channel(sb, t) for sb in chans]
                cleaned = imager.clean(channels)
                prefix = prod.prefix if t < 0 else f"{prod.prefix}-t{t:04d}"
                hist = wsclean_history(spec, len(channels), nint if prod.per_interval else 1)
                if overlap:
                    rst = Stages()
                    restored = restorer.submit(imager.restore, cleaned, rst)
                    restores.append((rst, restored))
                    futures.append(writer.submit(write_restored, prefix, restored, channels, spec, ra, dec, hist))
                else:
                    futures.append(writer.submit(write, prefix, imager.restore(cleaned), channels, spec, ra, dec,
                                                 hist))
                pinfo[f"t{t:04d}" if t >= 0 else "all"] = cleaned.info
                del cleaned
            # the restorations still running overlap the next product (their stage times are added at the end)
            pending.append((prod.prefix, pst, restores))
            del imager, restores
            release_plans(spec.size > CACHE_MAX_SIZE)
            cp.get_default_memory_pool().free_all_blocks()
            writes.append((prod.prefix, futures))
            summary["products"][prod.prefix] = dict(info=pinfo, phase_centre=radec,
                                                    subbands_mhz=[sb.mhz for sb in chans])
            summary["timings"][name] = time.perf_counter() - t2
            log.info("%s imaged in %.1f s: %s", name, time.perf_counter() - t2,
                     ", ".join(f"{k} {v:.1f}" for k, v in sorted(pst.seconds.items(), key=lambda kv: -kv[1])))
        t3 = time.perf_counter()
        for prefix, pst, restores in pending:
            for rst, restored in restores:
                restored.result()
                pst.merge(rst)
            summary["products"][prefix]["stages"] = dict(pst.seconds)
            st.merge(pst)
        st.seconds["wait for restorations"] += time.perf_counter() - t3
        t3 = time.perf_counter()
        for prefix, futures in writes:
            done = [fut.result() for fut in futures]
            summary["files"][prefix] = [f for r in done for f in ([r] if isinstance(r, str) else r)]
        st.seconds["wait for FITS writes"] += time.perf_counter() - t3
    close_beam_fit_pool()
    summary["timings"]["stages"] = dict(st.seconds)
    summary["timings"]["write FITS (background)"] = write_seconds[0]
    summary["timings"]["total"] = time.perf_counter() - t0
    log.info("Stage totals: %s",
             ", ".join(f"{k} {v:.1f} s" for k, v in sorted(st.seconds.items(), key=lambda kv: -kv[1])))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if len(argv) != 2:
        print("usage: python -m ovro_fastcal._imager_main <request.json> <summary.json>", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    with open(argv[0]) as f:
        req = ImagingRequest.from_json(json.load(f))
    summary = run(req)
    with open(argv[1], "w") as f:
        json.dump(summary, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    sys.exit(main())
