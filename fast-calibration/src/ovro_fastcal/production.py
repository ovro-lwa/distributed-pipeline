"""Access to the pinned production calibration pipeline (vendor/ovro_lwa_calibration_pipeline).

The fast pipeline reuses the production modules for everything that is not slow: observation
metadata and context/output tree (pipeline_utils), configuration (pipeline_config), source
selection and beam-weighted flux models (add_sky_model), bad-antenna lookup (data_preparation),
the custom `.B.flagged` logic and plots (bandpass_calibration), delay diagnostics and QA (qa).

The vendored copy is GitHub ovro-lwa/ovro-lwa-calibration-pipeline main (75517ff, identical to the
production commit 388734f) plus the production server's local edits (vendor/production_local_edits.patch).
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

VENDOR_DIR = Path(os.environ.get(
    "FASTCAL_VENDOR_DIR",
    Path(__file__).resolve().parents[2] / "vendor" / "ovro_lwa_calibration_pipeline"))


def _ensure_path() -> None:
    p = str(VENDOR_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def module(name: str):
    """Import a production module (pipeline_config, pipeline_utils, add_sky_model, ...)."""
    _ensure_path()
    return importlib.import_module(name)


class ArrayMSMetadata:
    """Stand-in for casatools.msmetadata built from per-subband metadata.

    add_sky_model.main only needs datadescids(), nchan(), chanfreqs() and timesforfield(0) of the
    concatenated MS; the fast pipeline never builds that MS, so the same values are served from the
    subband MS metadata (SPW id = subband index in frequency order, as after CASA concat).
    """

    def __init__(self, chan_freqs: Sequence[np.ndarray], times: np.ndarray):
        self._freqs = [np.asarray(f, float) for f in chan_freqs]
        self._times = np.unique(np.asarray(times, float))

    def open(self, *_args, **_kw) -> bool:
        return True

    def done(self) -> bool:
        return True

    close = done

    def datadescids(self) -> list:
        return list(range(len(self._freqs)))

    spwids = datadescids

    def nchan(self, spw: int) -> int:
        return int(self._freqs[spw].size)

    def chanfreqs(self, spw: int) -> np.ndarray:
        return self._freqs[spw]

    def timesforfield(self, _field: int) -> np.ndarray:
        return self._times


@contextlib.contextmanager
def msmetadata_from_arrays(chan_freqs: Sequence[np.ndarray], times: np.ndarray) -> Iterator[None]:
    """Temporarily serve production's CASA_IMPORTS['msmetadata'] from arrays."""
    utils = module("pipeline_utils")
    saved = utils.CASA_IMPORTS.get("msmetadata")
    utils.CASA_IMPORTS["msmetadata"] = lambda: ArrayMSMetadata(chan_freqs, times)
    try:
        yield
    finally:
        utils.CASA_IMPORTS["msmetadata"] = saved


def finalize(ctx: Dict, success: bool, skip_cleanup: bool, no_move_results: bool) -> None:
    """calibration_master.finalize_pipeline (cleanup and move to <date>/<LST>/successful|unsuccessful).

    calibration_master refuses to import outside its conda environment (REQUIRED_CONDA_ENV); the
    caller already runs in that environment's interpreter, so the check is satisfied explicitly.
    """
    cfg = module("pipeline_config")
    saved = os.environ.get("CONDA_DEFAULT_ENV")
    if cfg.REQUIRED_CONDA_ENV:
        os.environ["CONDA_DEFAULT_ENV"] = cfg.REQUIRED_CONDA_ENV
    try:
        cm = module("calibration_master")
    finally:
        if saved is None:
            os.environ.pop("CONDA_DEFAULT_ENV", None)
        else:
            os.environ["CONDA_DEFAULT_ENV"] = saved
    cm.finalize_pipeline(ctx, success, skip_cleanup, no_move_results)


def config_dict() -> Dict:
    cfg = module("pipeline_config")
    return {k: getattr(cfg, k) for k in dir(cfg) if k.isupper()}


def chgcentre_command(obs_info: Dict, ms_path: str = "<subband>") -> Optional[List[str]]:
    """The chgcentre command production's set_phase_center would run for `ms_path`: [binary, ms, RA, Dec]
    (RA/Dec strings of the zenith at the observation midpoint or of the configured source), or None when
    no phase centre is configured.  Computed by production's own function with its command runner
    replaced by a recorder, so the strings are production's to the last digit."""
    utils = module("pipeline_utils")
    recorded: List[List[str]] = []
    original = utils.run_command

    def record(cmd, *_args, **_kw):
        recorded.append([str(c) for c in cmd])
        return True

    utils.run_command = record
    try:
        ok = utils.set_phase_center(ms_path, {"obs_info": obs_info})
    finally:
        utils.run_command = original
    if not ok:
        raise RuntimeError("production set_phase_center failed to determine the phase centre")
    return recorded[0] if recorded else None
