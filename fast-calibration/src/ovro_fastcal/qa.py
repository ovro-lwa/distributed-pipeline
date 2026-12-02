"""Parallel, streaming post-imaging QA: production qa.run_qa with its per-image work on a pool.

Production run_qa (qa.py) is serial. Almost all of its time goes to run_imfit_imstat (CASA
imstat + imfit and a matplotlib JPG snapshot) for every per-channel spectrum image and every
per-integration, per-channel scintillation image of each modeled source, and to
generate_3color_image (three 4096^2 all-sky snapshots and the RGB composite). These calls are
independent of each other, so they run first on a process pool; production run_qa then runs
unchanged, with run_imfit_imstat answered from the precomputed results and
generate_3color_image waiting for its pool task. File names, locations and contents (CSV, PNG,
JPG, FITS deletion, PDF report) are therefore those of production.

QAWorkerPool lets imaging hand over each finished image (submit) so that this work overlaps
imaging; finalize() then only runs production's aggregate plots and PDF report. run_qa is the
one-shot form.

Any image (or the 3-colour task) whose worker fails is redone serially in the parent with the
production function, so a worker crash costs time, not output. Workers are started with
'spawn': a script using this module needs an ``if __name__ == "__main__":`` guard
(``python -m ovro_fastcal`` is safe).
"""
from __future__ import annotations

import contextlib
import glob
import logging
import multiprocessing as mp
import os
import re
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

ImfitResult = Tuple[Any, Any]
"""(fit_results, stats) as returned by production qa.run_imfit_imstat."""

_CONTEXT_KEYS_3COLOR = ("time_identifier", "web_allsky_dir", "qa_dir")
ALLSKY_BANDS = ("18-41MHz", "41-64MHz", "64-82MHz")       # qa.generate_3color_image
WORKER_MEMORY_BYTES = 2 * 1024 ** 3     # budget per worker (CASA tools + 4096^2 all-sky image)


def image_inputs(context: Dict) -> List[str]:
    """FITS images production run_qa passes to run_imfit_imstat, in production order.

    Same globs as qa.analyze_spectrum_images and qa.analyze_scintillation_spectra.
    """
    tid = context.get("time_identifier", "unknown_time")
    files: List[str] = []
    for source in context.get("model_sources", []) or []:
        files += sorted(glob.glob(os.path.join(
            context["web_spec_dir"], f"{source}_spectrum_{tid}-????-image.fits")))
        files += sorted(glob.glob(os.path.join(
            context["web_scint_dir"], f"{source}_scintillation_{tid}-t????-????-image.fits")))
    return files


def _allsky_mfs(context: Dict) -> List[str]:
    """The all-sky MFS images generate_3color_image reads."""
    tid = context.get("time_identifier", "unknown_time")
    return [os.path.join(context["web_allsky_dir"], f"FullSky_zenith_{band}_{tid}-MFS-image.fits")
            for band in ALLSKY_BANDS]


def _image_pattern(context: Dict) -> "re.Pattern[str]":
    """Basenames production run_qa analyses (the globs of image_inputs as one regex)."""
    tid = re.escape(context.get("time_identifier", "unknown_time"))
    sources = "|".join(re.escape(s) for s in context.get("model_sources", []) or []) or "(?!)"
    return re.compile(rf"^(?:{sources})_(?:spectrum_{tid}-[^/]{{4}}|"
                      rf"scintillation_{tid}-t[^/]{{4}}-[^/]{{4}})-image\.fits$")


def _init_worker(cpus: Optional[Sequence[int]], iers_a: Optional[str] = None, nice: int = 0) -> None:
    """Pool initializer: single-threaded numerics, CPU pinning, `nice` added to the priority, astropy
    offline (the parent's IERS-A file, offline.use_offline_astropy), production qa imported once."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    if nice:
        os.nice(nice)
    from . import offline, production
    offline.use_offline_astropy(iers_a)
    production.module("qa")


def _ready() -> None:
    """No-op task that makes the pool start (and import) its workers."""


def _imfit_imstat(fits_file: str) -> Tuple[str, ImfitResult]:
    """Production qa.run_imfit_imstat (imstat, imfit, JPG snapshot next to the image)."""
    from . import production
    return fits_file, production.module("qa").run_imfit_imstat(fits_file, {}, is_cube=False)


def _three_color(context: Dict) -> None:
    """Production qa.generate_3color_image (all-sky snapshots and QA_3color_allsky JPG)."""
    from . import production
    production.module("qa").generate_3color_image(context)


@contextlib.contextmanager
def _precomputed(qa: Any, results: Dict[str, ImfitResult], three_color: Optional[Future]
                 ) -> Iterator[None]:
    """Serve qa.run_imfit_imstat from `results` and qa.generate_3color_image from its task."""
    run_imfit_imstat = qa.run_imfit_imstat
    generate_3color_image = qa.generate_3color_image

    def cached(fits_file: str, context: Dict, is_cube: bool = False) -> ImfitResult:
        if fits_file in results and not is_cube:
            return results[fits_file]
        return run_imfit_imstat(fits_file, context, is_cube=is_cube)

    def wait_three_color(context: Dict) -> None:
        if three_color is None:
            generate_3color_image(context)
            return
        try:
            three_color.result()
        except Exception:
            log.exception("3-color all-sky task failed in its worker; running it serially.")
            generate_3color_image(context)

    qa.run_imfit_imstat = cached
    qa.generate_3color_image = wait_three_color
    try:
        yield
    finally:
        qa.run_imfit_imstat = run_imfit_imstat
        qa.generate_3color_image = generate_3color_image


def worker_count(requested: int, n_tasks: int) -> int:
    """Workers to start: at most `requested`, the task count and available memory allows."""
    try:
        available = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        by_memory = max(1, int(available // WORKER_MEMORY_BYTES))
    except (ValueError, OSError):
        by_memory = requested
    return max(1, min(requested, n_tasks, by_memory))


def _collect(futures: Sequence[Future]) -> Dict[str, ImfitResult]:
    """Results of the finished per-image tasks; failed ones are left to the serial fallback."""
    results: Dict[str, ImfitResult] = {}
    failed = 0
    for fut in futures:
        try:
            fits_file, result = fut.result()
        except Exception as exc:
            failed += 1
            log.warning("QA image task failed in its worker (redone serially): %s: %s", type(exc).__name__, exc)
            continue
        results[fits_file] = result
    if failed:
        log.warning("QA: %d image tasks failed in workers; they are redone serially.", failed)
    return results


class QAWorkerPool:
    """Streaming QA: imstat/imfit/snapshots of each image as soon as imaging has written it.

    submit(path) queues a finished FITS file (others are ignored); call it only after the file
    is complete. finalize() queues whatever was not submitted, waits for the pool and runs
    production qa.run_qa with the precomputed results (aggregate plots, CSVs, PDF report).
    The pool starts its workers immediately so their CASA imports overlap imaging.
    """

    def __init__(self, context: Dict, n_workers: int = 24, cpus: Optional[Sequence[int]] = None, nice: int = 0):
        self.context = context
        self.workers = worker_count(n_workers, n_workers)
        self._pattern = _image_pattern(context)
        self._dirs = {os.path.realpath(context["web_spec_dir"]): context["web_spec_dir"],
                      os.path.realpath(context["web_scint_dir"]): context["web_scint_dir"]}
        self._allsky = {os.path.realpath(p) for p in _allsky_mfs(context)}
        self._allsky_seen: set = set()
        self._futures: Dict[str, Future] = {}
        self._three_color: Optional[Future] = None
        self._t0 = time.time()
        from . import offline
        self._pool = ProcessPoolExecutor(max_workers=self.workers,
                                         mp_context=mp.get_context("spawn"),
                                         initializer=_init_worker,
                                         initargs=(list(cpus) if cpus else None, offline.cached_iers_a(), nice))
        self._pool.submit(_ready)

    def __enter__(self) -> "QAWorkerPool":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def submit(self, fits_path: str) -> bool:
        """Queue a finished imaging product; True if production QA uses it."""
        real = os.path.realpath(fits_path)
        if real in self._allsky:
            self._allsky_seen.add(real)
            if self._allsky_seen == self._allsky:
                self._submit_three_color()
            return True
        folder, name = os.path.split(real)
        if folder not in self._dirs or not self._pattern.match(name):
            return False
        key = os.path.join(self._dirs[folder], name)          # path as production's glob gives it
        if key not in self._futures:
            self._submit_image(key)
        return True

    def _try_submit(self, fn: Any, *args: Any) -> Optional[Future]:
        """Submit to the pool; None if the pool is broken (the work is then done serially)."""
        try:
            return self._pool.submit(fn, *args)
        except Exception:
            log.warning("QA pool unavailable; %s will run serially.", fn.__name__, exc_info=True)
            return None

    def _submit_image(self, fits_file: str) -> None:
        fut = self._try_submit(_imfit_imstat, fits_file)
        if fut is not None:
            self._futures[fits_file] = fut

    def _submit_three_color(self) -> None:
        if self._three_color is None:
            self._three_color = self._try_submit(
                _three_color, {k: self.context[k] for k in _CONTEXT_KEYS_3COLOR if k in self.context})

    def finalize(self) -> bool:
        """Finish the per-image work and run production qa.run_qa; returns its result."""
        from . import production

        qa = production.module("qa")
        images = image_inputs(self.context)
        late = [f for f in images if f not in self._futures]
        for f in late:
            self._submit_image(f)
        self._submit_three_color()
        log.info("QA: %d images (%d submitted during imaging) on %d workers.", len(images),
                 len(images) - len(late), self.workers)
        t0 = time.time()
        qa.load_flux_models()
        results = _collect([self._futures[f] for f in images if f in self._futures])
        log.info("QA: per-image analysis finished %.1f s after finalize().", time.time() - t0)
        with _precomputed(qa, results, self._three_color):
            ok = bool(qa.run_qa(self.context))
        self.close()
        log.info("QA finalize took %.1f s.", time.time() - t0)
        return ok

    def close(self) -> None:
        self._pool.shutdown(wait=True)


def run_qa(context: Dict, n_workers: int = 24, cpus: Optional[Sequence[int]] = None) -> bool:
    """Production qa.run_qa(context) with the per-image work on up to `n_workers` processes.

    cpus: CPU ids the workers are pinned to (None keeps the inherited affinity).
    """
    with QAWorkerPool(context, n_workers, cpus) as pool:
        return pool.finalize()
