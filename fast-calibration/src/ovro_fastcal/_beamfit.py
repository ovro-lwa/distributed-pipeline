"""Restoring-beam fits of the GPU imager (numpy and SciPy only), and the worker processes that run them.

Kept out of ``_gpu_imager`` so that they can run in worker processes that do not import CuPy: the fits are
Python-heavy (MINPACK with Python callbacks), and in threads of the imager process they hold the GIL that the
GPU driving thread needs.  The workers are spawned; the imager runs as ``python -m ovro_fastcal._imager_main``
so that they do not re-import ``_gpu_imager`` (and CuPy) as their main module.  Each worker exits by itself
within PARENT_POLL_SECONDS once its imager has gone (killed, out of memory), so no fit worker outlives it.
A PSF reaches a worker as a file on the RAM disk (``fit_beam_file``), not through the executor's pipe: with
megabyte-sized items in the pipe, a worker that dies leaves the executor's feeder thread blocked on a full pipe
and the imager hangs at exit (CPython 3.10's ProcessPoolExecutor).
"""
from __future__ import annotations

import math
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Tuple

import numpy as np

PARENT_POLL_SECONDS = 1.0     # how often a worker checks that its imager still runs


def _exit_with_parent(parent_pid: int, poll: float) -> None:
    while os.getppid() == parent_pid:
        time.sleep(poll)
    os._exit(1)                                   # reparented: the imager has gone


def fit_beam_file(path: str, scale_deg: float, theo_pix: float, box_scale: float = 10.0
                  ) -> Tuple[float, float, float]:
    """fit_beam_host of a PSF saved with numpy.save (run in a fit worker)."""
    return fit_beam_host(np.load(path), scale_deg, theo_pix, box_scale)


def worker_init(parent_pid: int, poll: float = PARENT_POLL_SECONDS) -> None:
    """Initializer of a fit worker: a daemon thread ends the worker once it is no longer `parent_pid`'s child.
    (Not prctl's parent-death signal: that fires when the thread that spawned the worker ends, and the
    executor may spawn workers from a restoration thread.)"""
    if os.getppid() != parent_pid:
        os._exit(1)
    threading.Thread(target=_exit_with_parent, args=(parent_pid, poll), name="parent-watch", daemon=True).start()


def make_pool(n: int) -> ProcessPoolExecutor:
    """`n` spawned fit workers (no CUDA state is inherited) that end with this process."""
    return ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=worker_init,
                               initargs=(os.getpid(),))


def _fit_gaussian_in_box(img: np.ndarray, beam_estimate: float) -> Tuple[float, float, float]:
    """schaapcommon GaussianFitter::SingleFit2DGaussianCentred: centred, peak-1 elliptical Gaussian fitted by
    Levenberg-Marquardt to a (h, w) box; (major, minor [px], pa [rad]).  As in the C++ (unsigned index
    arithmetic), only the quadrant x >= 0, y >= 0 of the box constrains the fit (ttcalx_imager.beam): the
    other pixels have a constant residual and no derivative, so they enter as one constant residual of the
    same norm (identical LM steps and convergence tests, a quarter of the work).  MINPACK with an initial
    step bound factor of 1 stays in the local minimum next to the estimate, as GSL lmsder does in WSClean;
    the default bound (100) can jump to a wider minimum in the large boxes."""
    from scipy.optimize import leastsq

    from ttcalx_imager.beam import SIGMA_TO_FWHM, to_fwhm_pa
    h, w = img.shape
    s = (w + h) // 2
    q = img[h // 2:, w // 2:].astype(np.float64)
    X, Y = np.meshgrid(np.arange(q.shape[1]) / s, np.arange(q.shape[0]) / s)
    X, Y, d = X.ravel(), Y.ravel(), q.ravel()
    rest = math.sqrt(max(float(np.sum(img.astype(np.float64) ** 2)) - float(np.sum(d * d)), 0.0))

    def model(p):
        sx, sy, beta = p
        return np.exp(-X * X / (2 * sx * sx) + beta * X * Y / (sx * sy) - Y * Y / (2 * sy * sy))

    def residual(p):
        return np.append(model(p) - d, rest)

    def jacobian(p):
        sx, sy, beta = p
        e = model(p)
        J = np.zeros((e.size + 1, 3))
        J[:-1, 0] = (beta * X * Y / (sx * sx * sy) + X * X / sx ** 3) * e
        J[:-1, 1] = (beta * X * Y / (sy * sy * sx) + Y * Y / sy ** 3) * e
        J[:-1, 2] = X * Y / (sx * sy) * e
        return J

    p0 = beam_estimate / (s * SIGMA_TO_FWHM)
    p = leastsq(residual, [p0, p0, 0.0], Dfun=jacobian, factor=1.0, xtol=1e-7, ftol=1e-10, maxfev=2000)[0]
    maj, mnr, pa = to_fwhm_pa(*p)
    return maj * s, mnr * s, pa


def fit_beam_host(psf: np.ndarray, scale_deg: float, theo_pix: float, box_scale: float = 10.0
                  ) -> Tuple[float, float, float]:
    """Restoring beam (BMAJ, BMIN [deg], BPA [deg]) as WSClean 3.4 fits it (ImageOperations::FitBeamSize,
    GaussianFitter::Fit2DGaussianCentred with -beam-fitting-size 10): a box of 10 theoretical beams around
    the PSF centre, enlarged to 10 fitted beams (at most 5 fits) while the beam exceeds 0.8 of the box."""
    p = np.asarray(psf).astype(np.float64)
    H, W = p.shape
    if p[H // 2, W // 2] != 0:
        p = p / p[H // 2, W // 2]
    est = max(float(theo_pix), 1.0)
    pref = max(int(math.ceil(box_scale)), int(math.ceil(est * box_scale)))
    pref += pref % 2
    if not (pref < W or pref < H):
        maj, mnr, pa = _fit_gaussian_in_box(p, est)
    else:
        for _ in range(5):
            bw, bh = min(pref, W), min(pref, H)
            x0, y0 = (W - bw) // 2, (H - bh) // 2
            maj, mnr, pa = _fit_gaussian_in_box(p[y0:(H + bh) // 2, x0:x0 + bw], est)
            if (maj * box_scale * 0.8 < bw or bw >= W) and (maj * box_scale * 0.8 < bh or bh >= H):
                break
            pref = max(int(math.ceil(box_scale)), int(math.ceil(maj * box_scale)))
            pref += pref % 2
            est = max(maj, est)
    return maj * scale_deg, mnr * scale_deg, math.degrees(pa)
