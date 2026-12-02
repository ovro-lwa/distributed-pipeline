"""Bandpass diagnostic plots of production run_bandpass_flagging, rendered in parallel.

Production (bandpass_calibration.run_bandpass_flagging) draws, after writing .B.flagged:
  * summarize_and_plot_flags: logs the newly-flagged summary and writes
    QA/QA_plot_bandpass_flag_summary_<tid>.png,
  * generate_per_antenna_bpplots_pdf: one page per antenna (amplitude and phase, initial and
    final flags) into QA/OOD/bp_solutions_per_antenna_<tid>.pdf and the same figure as
    QA/QA_website/bandpass_plots/bp_ant_NNN.png.
At ~1 s per antenna this is ~6 min serial. Here the production functions draw chunks of antennas
on a process pool (matplotlib Agg); the chunk PDFs are joined in antenna order with pdfunite.
PNGs are byte-identical to production; the PDF has the same pages (text and drawing), only its
document metadata and font-subset objects differ.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import subprocess
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

PDFUNITE = os.environ.get("PDFUNITE_BIN", "pdfunite")
ANTENNAS_PER_TASK = 8


def _init_worker(cpus: Optional[Sequence[int]], iers_a: Optional[str] = None, nice: int = 0) -> None:
    """Pool initializer: single-threaded numerics, CPU pinning, `nice` added to the priority, astropy
    offline (the parent's IERS-A file, offline.use_offline_astropy), quiet production logger.

    The production messages of these functions are logged once by the parent instead.
    """
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    if nice:
        os.nice(nice)
    from . import offline, production
    offline.use_offline_astropy(iers_a)
    production.module("bandpass_calibration").logger.setLevel(logging.ERROR)


def _antenna_pages(gains: np.ndarray, flags0: np.ndarray, flags1: np.ndarray, freqs: np.ndarray,
                   antennas: List[int], pdf_path: str, png_dir: Optional[str]) -> str:
    """Production generate_per_antenna_bpplots_pdf for one chunk of antennas."""
    from . import production
    production.module("bandpass_calibration").generate_per_antenna_bpplots_pdf(
        gains, flags0, flags1, freqs, antennas, pdf_path, png_dir)
    if not os.path.exists(pdf_path):
        raise RuntimeError(f"No pages written to {pdf_path}")
    return pdf_path


def _flag_summary_png(flagged_path: str, flags0: np.ndarray, flags1: np.ndarray, freqs: np.ndarray,
                      antennas: List[int], context: Dict) -> None:
    """Production summarize_and_plot_flags (the text summary is logged by the parent)."""
    from . import production
    production.module("bandpass_calibration").summarize_and_plot_flags(
        flagged_path, flags0, flags1, freqs, antennas, context)


def _log_flag_summary(bpc, flagged_path: str, flags0: np.ndarray, flags1: np.ndarray,
                      freqs: np.ndarray, antennas: List[int], context: Dict) -> None:
    """The log part of production summarize_and_plot_flags (its plot is drawn by a worker)."""
    plotting = bpc.PLOTTING_AVAILABLE
    bpc.PLOTTING_AVAILABLE = False
    try:
        bpc.summarize_and_plot_flags(flagged_path, flags0, flags1, freqs, antennas, context)
    finally:
        bpc.PLOTTING_AVAILABLE = plotting


class BandpassPlots:
    """Background rendering of production's bandpass flagging plots.

    start() logs the flag summary (in the calling thread), then draws on a process pool while the
    caller continues; wait() blocks until the PDF and PNGs are complete. Paths and names are
    production's (context keys qa_dir, ood_dir, web_bp_dir, time_identifier).
    """

    def __init__(self, bp_path: str, flagged_path: str, context: Dict, n_workers: int = 24,
                 cpus: Optional[Sequence[int]] = None, nice: int = 0) -> None:
        self.bp_path = bp_path
        self.flagged_path = flagged_path
        self.context = {k: context[k] for k in ("qa_dir", "ood_dir", "web_bp_dir", "time_identifier")
                        if k in context}
        self.n_workers = max(1, n_workers)
        self.cpus = list(cpus) if cpus else None
        self.nice = nice
        from . import offline
        self.iers_a = offline.cached_iers_a()
        self.elapsed: Optional[float] = None
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[BaseException] = None

    @property
    def pdf_path(self) -> str:
        tid = self.context.get("time_identifier", "unknown")
        return os.path.join(self.context["ood_dir"], f"bp_solutions_per_antenna_{tid}.pdf")

    def start(self) -> "BandpassPlots":
        from . import production

        bpc = production.module("bandpass_calibration")
        gains, flags0, freqs, ants = bpc.load_bandpass_data(self.bp_path)
        _, flags1, _, _ = bpc.load_bandpass_data(self.flagged_path)
        _log_flag_summary(bpc, self.flagged_path, flags0, flags1, freqs, ants, self.context)
        self._thread = threading.Thread(target=self._run, args=(bpc, gains, flags0, flags1, freqs, ants),
                                        name="bandpass-plots", daemon=True)
        self._thread.start()
        return self

    def _run(self, bpc, gains, flags0, flags1, freqs, ants) -> None:
        t0 = time.time()
        try:
            self._render(bpc, gains, flags0, flags1, freqs, list(ants))
        except BaseException as exc:          # re-raised in wait()
            self._error = exc
        self.elapsed = time.time() - t0

    def _render(self, bpc, gains, flags0, flags1, freqs, ants: List[int]) -> None:
        pdf = self.pdf_path
        png_dir = self.context.get("web_bp_dir")
        bpc.logger.info("Generating multi-page PDF of per-antenna bandpass solutions...")
        chunks = [c for c in np.array_split(np.arange(len(ants)),
                                            max(1, -(-len(ants) // ANTENNAS_PER_TASK))) if c.size]
        parts = [f"{pdf}.part{i:03d}" for i in range(len(chunks))]
        with ProcessPoolExecutor(max_workers=min(self.n_workers, len(chunks) + 1),
                                 mp_context=mp.get_context("spawn"), initializer=_init_worker,
                                 initargs=(self.cpus, self.iers_a, self.nice)) as pool:
            summary = pool.submit(_flag_summary_png, self.flagged_path, flags0, flags1, freqs, ants,
                                  self.context)
            futures: List[Future] = [
                pool.submit(_antenna_pages, gains[:, c], flags0[:, c], flags1[:, c], freqs,
                            [ants[i] for i in c], part, png_dir)
                for c, part in zip(chunks, parts)]
            for fut in futures:
                fut.result()
            summary.result()
        try:
            subprocess.run([PDFUNITE, *parts, pdf], check=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT)
        finally:
            for part in parts:
                if os.path.exists(part):
                    os.remove(part)
        bpc.logger.info(f"Saved per-antenna diagnostic PDF to {os.path.basename(pdf)}")
        if png_dir:
            bpc.logger.info(f"Saved individual antenna PNGs to {os.path.basename(png_dir)}")

    def wait(self) -> float:
        """Block until done; returns the seconds spent waiting. Raises if rendering failed."""
        t0 = time.time()
        if self._thread is not None:
            self._thread.join()
        if self._error is not None:
            raise RuntimeError("Bandpass plot rendering failed") from self._error
        return time.time() - t0


def render_bandpass_plots(bp_path: str, flagged_path: str, context: Dict, n_workers: int = 24,
                          cpus: Optional[Sequence[int]] = None) -> float:
    """Blocking BandpassPlots; returns the wall time."""
    t0 = time.time()
    BandpassPlots(bp_path, flagged_path, context, n_workers, cpus).start().wait()
    return time.time() - t0
