"""Parallel post-imaging QA: production qa.run_qa with its per-image work on a process pool.

Production run_qa (qa.py) is serial. Almost all of its time goes to run_imfit_imstat (CASA
imstat + imfit and a matplotlib JPG snapshot) for every per-channel spectrum image and every
per-integration, per-channel scintillation image of each modeled source, and to
generate_3color_image (three 4096^2 all-sky snapshots and the RGB composite). These calls are
independent of each other, so they run first on a process pool; production run_qa then runs
unchanged, with run_imfit_imstat answered from the precomputed results and
generate_3color_image waiting for its pool task. File names, locations and contents (CSV, PNG,
JPG, FITS deletion, PDF report) are therefore those of production.

Any image (or the 3-colour task) whose worker fails is redone serially in the parent with the
production function, so a worker crash costs time, not output. Workers are started with
'spawn': a script calling run_qa needs an ``if __name__ == "__main__":`` guard
(``python -m ovro_fastcal`` is safe).
"""
from __future__ import annotations

import contextlib
import glob
import logging
import multiprocessing as mp
import os
import time
from concurrent.futures import Future, ProcessPoolExecutor
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

ImfitResult = Tuple[Any, Any]
"""(fit_results, stats) as returned by production qa.run_imfit_imstat."""

_CONTEXT_KEYS_3COLOR = ("time_identifier", "web_allsky_dir", "qa_dir")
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


def _init_worker(cpus: Optional[Sequence[int]]) -> None:
    """Pool initializer: single-threaded numerics, CPU pinning, production qa imported once."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    from . import production
    production.module("qa")


def _imfit_imstat(fits_file: str) -> Tuple[str, ImfitResult]:
    """Production qa.run_imfit_imstat (imstat, imfit, JPG snapshot next to the image)."""
    from . import production
    return fits_file, production.module("qa").run_imfit_imstat(fits_file, {}, is_cube=False)


def _three_color(context: Dict) -> None:
    """Production qa.generate_3color_image (all-sky snapshots and QA_3color_allsky JPG)."""
    from . import production
    production.module("qa").generate_3color_image(context)


@contextlib.contextmanager
def _precomputed(qa: Any, results: Dict[str, ImfitResult], three_color: Future) -> Iterator[None]:
    """Serve qa.run_imfit_imstat from `results` and qa.generate_3color_image from its task."""
    run_imfit_imstat = qa.run_imfit_imstat
    generate_3color_image = qa.generate_3color_image

    def cached(fits_file: str, context: Dict, is_cube: bool = False) -> ImfitResult:
        if fits_file in results and not is_cube:
            return results[fits_file]
        return run_imfit_imstat(fits_file, context, is_cube=is_cube)

    def wait_three_color(context: Dict) -> None:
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
            log.debug("QA image task failed: %s", exc)
            continue
        results[fits_file] = result
    if failed:
        log.warning("QA: %d image tasks failed in workers; they are redone serially.", failed)
    return results


def run_qa(context: Dict, n_workers: int = 24, cpus: Optional[Sequence[int]] = None) -> bool:
    """Production qa.run_qa(context) with the per-image work on up to `n_workers` processes.

    cpus: CPU ids the workers are pinned to (None keeps the inherited affinity).
    """
    from . import production

    qa = production.module("qa")
    images = image_inputs(context)
    workers = worker_count(n_workers, len(images) + 1)
    t0 = time.time()
    log.info("QA: %d images for imstat/imfit/snapshots on %d workers.", len(images), workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=_init_worker, initargs=(list(cpus) if cpus else None,)
                             ) as pool:
        three_color = pool.submit(_three_color, {k: context[k] for k in _CONTEXT_KEYS_3COLOR
                                                 if k in context})
        futures = [pool.submit(_imfit_imstat, f) for f in images]
        qa.load_flux_models()
        results = _collect(futures)
        log.info("QA: per-image analysis done in %.1f s.", time.time() - t0)
        with _precomputed(qa, results, three_color):
            ok = bool(qa.run_qa(context))
    log.info("QA finished in %.1f s.", time.time() - t0)
    return ok
