"""Compare a candidate calibration result with a CASA reference result.

Both arguments are result directories in the production layout
(``<results>/<date>/<LST>h/successful/<timestamp>/`` with ``tables/`` and ``QA/``);
a ``<LST>h`` or ``successful`` directory resolves to its newest timestamp.  The
comparison covers the bandpass tables (``.B`` and ``.B.flagged``), the diagnostic
delay table (``.K``), the QA products (images, CSVs, PDFs), the flag versions and the
file tree, and ends in a PASS/FAIL verdict per criterion.  Thresholds are the named
constants below, with their justification.

    python -m ovro_fastcal.validate REF CAND [--json out.json] [--plots DIR]

Exit status: 0 when every criterion passes, 1 when any fails.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger("ovro_fastcal.validate")

# --- Thresholds ---------------------------------------------------------------
# The candidate solves the SAME data as the reference, so its gains should differ from CASA's only by
# arithmetic (rounding, GPU summation order) amplified by CASA's unconverged iteration, far below the
# noise.  The noise unit is the reference PARAMERR (err_r): for two solves of independent data of the
# same quality, |g_c - g_r| / err_r is Rayleigh with sigma = sqrt(2) (p99 4.3, P(> 5) = 4e-6); the
# thresholds below are fractions of that.  Calibration: two runs of the fast pipeline on the same input
# (GPU summation order only) differ by at most 0.03 err_r; CASA itself is deterministic (two CASA runs
# of the same data give identical tables), so CASA-vs-CASA has no spread to calibrate against.
#
# Per solution: z_ref = |g_c - g_r| / err_r after removing the phase common to all antennas.
GAIN_ZREF_P99_MAX = 0.5        # 99 % of solutions agree to half their error
GAIN_ZREF_MAX = 3.0            # no solution off by 3 err_r (independent data: 1 % of solutions would be)
GAIN_ZREF_N5_MAX = 0           # none off by 5 err_r
# Combined-error z = |g_c - g_r| / sqrt(err_r^2 + err_c^2) (kept for continuity with earlier reports).
GAIN_Z99_MAX = 2.0
GAIN_Z3_FRAC_MAX = 1e-3
# Array-wide offset per (spw, channel, pol): median over antennas of (|g_c|/|g_r| - 1) / (err_r/|g_r|),
# and of the phase difference in the same units, times sqrt(N)/1.2533 (the standard error of a median).
# Pure noise gives N(0, 1) per channel and at most ~4.1 over the 2 x 5760 channel-pols of a table;
# 5 is beyond noise even for independent data.  Catches a channel solved from a different start (e.g.
# the first channel of a SPW) whose gains move together.
CHAN_OFFSET_Z_MAX = 5.0
CHAN_OFFSET_MIN_ANTENNAS = 10
# Coherent per (spw, antenna, pol) mean of (g_c/g_r - 1) over channels, in units of
# its own standard error: catches systematics below the per-channel noise (slopes,
# per-antenna scale errors).  Same Rayleigh scale as z under pure noise.
GAIN_BLOCK_Z99_MAX = 2.5
BLOCK_MIN_CHANNELS = 16
# Median |g_c|/|g_r| - 1, over all solutions and per spectral window.
GAIN_AMP_BIAS_MAX = 0.005
SPW_AMP_BIAS_MAX = 0.005
# PARAMERR: median err_c/err_r - 1 per spectral window.  A bias b moves SNR = |g|/err by -b and flips
# the minsnr flag of solutions within |b| of the threshold; 0.2 % keeps such flips to a few per table.
SPW_PARAMERR_BIAS_MAX = 0.002
# Flags: fraction of solutions flagged in exactly one table; antenna-polarisations
# fully flagged in one table but not the other.  Two CASA solves of different data
# (22h vs 23h of one night) already disagree on only 0.17-0.37 % of raw .B flags.
FLAG_DISAGREE_MAX = 0.001
ANTPOL_FLAG_DIFF_MAX = 0
# Raw .B flags: a solution flagged in one table only is acceptable only at the SNR threshold (minsnr,
# CASA's SNR > minsnr rule), i.e. with the SNR of either table within SNR_EDGE_FRAC of minsnr;
# anything else (minblperant, failed solve, refant) must agree exactly.
BANDPASS_MINSNR = 3.0
SNR_EDGE_FRAC = 0.01
FLAG_OFF_EDGE_MAX = 0
# .B.flagged: production's flagging (scatter and deviation thresholds, channel quorum) applied to gains
# that differ at ~1e-5 can move a solution across one of its thresholds; a handful such cases is
# expected (1 per input on 2026-12-02), a systematic difference gives hundreds.
FLAGGED_OFF_EDGE_MAX = 5
# Solution TIME per spw (B and K tables) and the refant written to ANTENNA2 per spw must match.
TIME_TOL_S = 1e-3
# Image DATE-OBS (start of the imaged interval) must agree to this many seconds.
DATE_OBS_TOL_S = 0.5
# Median SNR_c/SNR_r - 1.
SNR_BIAS_MAX = 0.10
# Delays: (tau_c - tau_r) / sqrt(err_r^2 + err_c^2) after removing the per (spw, pol)
# median offset.  CASA leaves PARAMERR of K tables at zero; the error then is the
# robust scatter of each antenna's delay across spectral windows (floored).
DELAY_Z99_MAX = 2.0
DELAY_ERR_FLOOR_NS = 0.05
# QA fluxes (Cyg A / Cas A per image, QA spectrum CSVs): within FLUX_TOL_FRAC or
# FLUX_TOL_SIGMA combined sigma; image noise ratio within NOISE_RATIO_TOL.
FLUX_TOL_FRAC = 0.02
FLUX_TOL_SIGMA = 1.0
NOISE_RATIO_TOL = 0.05
# WCS reference values may differ by at most this fraction of a pixel.
WCS_PIX_TOL = 0.1
# CASA applycal on a simulated MS must reproduce 1/(g_i g_j*) to this precision.
APPLYCAL_REL_TOL = 1e-4
APPLYCAL_TIMEOUT_S = 900
APPLYCAL_CHANNEL_STEP = 24
# Flag versions (ms/*.flagversions): identical version list and bitwise identical FLAG/FLAG_ROW.
FLAGVERSION_ROWS_PER_READ = 200000
# QA PDFs: same page count and, per page, the same words once numbers (axis tick labels, values) and
# run-specific tokens (dates, times, paths) are removed.

Z_LEVELS = (3.0, 5.0)
# J2000 positions (deg) of the QA calibrators.
SOURCES: Dict[str, Tuple[float, float]] = {
    "CygA": (299.868153, 40.733916),
    "CasA": (350.850000, 58.811667),
}
SEARCH_RADIUS_BEAMS = 1.0
APERTURE_RADIUS_BEAMS = 1.5
MIN_RADIUS_PIX = 3.0

_MAD_TO_SIGMA = 1.4826


# --- Result directories -------------------------------------------------------
@dataclass(frozen=True)
class ResultDir:
    """One calibration result: ``<root>/tables`` and ``<root>/QA``."""

    root: Path
    date: str
    lst: str

    @property
    def bandpass(self) -> Path:
        return self.root / "tables" / f"calibration_{self.date}_{self.lst}.B"

    @property
    def bandpass_flagged(self) -> Path:
        return self.root / "tables" / f"calibration_{self.date}_{self.lst}.B.flagged"

    @property
    def delay(self) -> Path:
        return self.root / "tables" / f"diagnostic_{self.date}_{self.lst}.K"

    @property
    def qa(self) -> Path:
        return self.root / "QA"

    def normalise(self, name: str) -> str:
        """Replace this result's date and LST tokens so names compare across nights."""
        name = name.replace(self.date, "<DATE>").replace(self.date.replace("-", ""), "<DATE>")
        return re.sub(rf"(?<![0-9]){re.escape(self.lst)}(?![0-9A-Za-z])", "<LST>", name)


_TABLE_RE = re.compile(r"^calibration_(\d{4}-\d{2}-\d{2})_(\d{1,2}h)\.B$")


def resolve_result_dir(path: Path) -> ResultDir:
    """Locate the result directory (newest timestamp when given a parent)."""
    path = Path(path)
    if not (path / "tables").is_dir():
        found = sorted(path.glob("successful/*/tables")) or sorted(path.glob("*/tables"))
        if not found:
            raise FileNotFoundError(f"{path}: no tables/ directory found")
        if len(found) > 1:
            log.info("%s: %d results, using the newest %s", path, len(found), found[-1].parent.name)
        path = found[-1].parent
    for entry in sorted((path / "tables").iterdir()):
        m = _TABLE_RE.match(entry.name)
        if m:
            return ResultDir(path, m.group(1), m.group(2))
    raise FileNotFoundError(f"{path}/tables: no calibration_<date>_<LST>h.B table")


# --- Calibration tables -------------------------------------------------------
@dataclass
class CalSolutions:
    """A CASA caltable as dense arrays indexed [spw, antenna, channel, pol]."""

    path: str
    vis_cal: str
    param: np.ndarray
    err: np.ndarray
    snr: np.ndarray
    flag: np.ndarray       # flagged or missing
    present: np.ndarray    # [spw, antenna]: a row exists
    chan_freq: np.ndarray  # [spw, channel] Hz, NaN-padded
    antenna_names: List[str]
    refants: List[int]
    antenna2: List[List[int]]   # [spw]: ANTENNA2 values of the spw's rows
    time: np.ndarray            # [spw] TIME of the spw's rows (NaN if none)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.param.shape


def load_caltable(path: Path) -> CalSolutions:
    """Read a single-interval caltable with python-casacore."""
    from casacore.tables import table

    path = str(path)
    with table(path, ack=False) as t:
        pcol = "CPARAM" if "CPARAM" in t.colnames() else "FPARAM"
        param, err = t.getcol(pcol), t.getcol("PARAMERR")
        flag, snr = t.getcol("FLAG"), t.getcol("SNR")
        spw, ant, ant2 = t.getcol("SPECTRAL_WINDOW_ID"), t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
        times = t.getcol("TIME")
        vis_cal = str(t.getkeyword("VisCal")) if "VisCal" in t.keywordnames() else ""
    with table(path + "/SPECTRAL_WINDOW", ack=False) as s:
        freqs = [np.atleast_1d(s.getcell("CHAN_FREQ", i)) for i in range(s.nrows())]
    with table(path + "/ANTENNA", ack=False) as a:
        names = [str(n) for n in a.getcol("NAME")]
    nspw = max(len(freqs), int(spw.max()) + 1 if spw.size else 0)
    nant = max(len(names), int(ant.max()) + 1 if ant.size else 0)
    nchan, npol = param.shape[1], param.shape[2]
    shape = (nspw, nant, nchan, npol)
    dense = {k: np.zeros(shape, v.dtype) for k, v in (("param", param), ("err", err), ("snr", snr))}
    dflag = np.ones(shape, bool)
    present = np.zeros((nspw, nant), bool)
    for row, (s, a) in enumerate(zip(spw, ant)):
        if present[s, a]:
            raise ValueError(f"{path}: more than one solution for spw {s} antenna {a}")
        present[s, a] = True
        dense["param"][s, a], dense["err"][s, a], dense["snr"][s, a] = param[row], err[row], snr[row]
        dflag[s, a] = flag[row]
    chan_freq = np.full((nspw, max((len(f) for f in freqs), default=0)), np.nan)
    for i, f in enumerate(freqs):
        chan_freq[i, :len(f)] = f
    ant2_spw = [sorted({int(x) for x in ant2[spw == s]}) for s in range(nspw)]
    time_spw = np.array([float(np.mean(times[spw == s])) if (spw == s).any() else math.nan for s in range(nspw)])
    return CalSolutions(path, vis_cal, dense["param"], dense["err"], dense["snr"], dflag, present,
                        chan_freq, names, sorted({int(x) for x in ant2}), ant2_spw, time_spw)


def _subtables(tab: Any) -> List[str]:
    return sorted(k for k in tab.keywordnames() if str(tab.getkeyword(k)).startswith("Table:"))


def _readable_columns(tab: Any) -> Tuple[List[str], List[str]]:
    good, bad = [], []
    for col in tab.colnames():
        try:
            tab.getcol(col)
            good.append(col)
        except RuntimeError:
            bad.append(col)
    return good, bad


def check_schema(ref_path: Path, cand_path: Path) -> Dict[str, Any]:
    """Columns, cell shapes, keywords, subtables, SPW frequencies and antennas."""
    from casacore.tables import table

    issues: List[str] = []
    with table(str(ref_path), ack=False) as r, table(str(cand_path), ack=False) as c:
        rc, cc = r.colnames(), c.colnames()
        if set(rc) != set(cc):
            issues.append(f"columns differ: missing {sorted(set(rc) - set(cc))}, extra {sorted(set(cc) - set(rc))}")
        for col in sorted(set(rc) & set(cc)):
            rd, cd = r.getcoldesc(col), c.getcoldesc(col)
            if rd.get("valueType") != cd.get("valueType"):
                issues.append(f"{col}: type {cd.get('valueType')} != {rd.get('valueType')}")
            if r.nrows() and c.nrows() and r.isvarcol(col) == c.isvarcol(col) and not r.isvarcol(col):
                rs, cs = np.shape(r.getcell(col, 0)), np.shape(c.getcell(col, 0))
                if rs != cs:
                    issues.append(f"{col}: cell shape {cs} != {rs}")
        if r.nrows() != c.nrows():
            issues.append(f"rows {c.nrows()} != {r.nrows()}")
        if r.info().get("subType") != c.info().get("subType"):
            issues.append(f"subType {c.info().get('subType')!r} != {r.info().get('subType')!r}")
        for kw in ("ParType", "VisCal", "PolBasis"):
            rv = r.getkeyword(kw) if kw in r.keywordnames() else None
            cv = c.getkeyword(kw) if kw in c.keywordnames() else None
            if rv != cv:
                issues.append(f"keyword {kw}: {cv!r} != {rv!r}")
        if _subtables(r) != _subtables(c):
            issues.append(f"subtables {_subtables(c)} != {_subtables(r)}")
        _, ref_bad = _readable_columns(r)
        _, cand_bad = _readable_columns(c)
        newly_bad = sorted(set(cand_bad) - set(ref_bad))
        if newly_bad:
            issues.append(f"columns unreadable by casacore: {newly_bad}")
    issues += _compare_subtable(ref_path, cand_path, "SPECTRAL_WINDOW",
                                {"NUM_CHAN": 0.0, "CHAN_FREQ": 1e-12, "CHAN_WIDTH": 1e-9, "REF_FREQUENCY": 1e-12})
    issues += _compare_subtable(ref_path, cand_path, "ANTENNA", {"NAME": 0.0, "POSITION": 1e-9})
    return {"ok": not issues, "issues": issues, "unreadable_ref_columns": ref_bad}


def _compare_subtable(ref_path: Path, cand_path: Path, name: str, columns: Dict[str, float]) -> List[str]:
    from casacore.tables import table

    rp, cp = Path(ref_path) / name, Path(cand_path) / name
    if not cp.is_dir():
        return [f"{name}: subtable missing"] if rp.is_dir() else []
    out = []
    with table(str(rp), ack=False) as r, table(str(cp), ack=False) as c:
        if r.nrows() != c.nrows():
            return [f"{name}: {c.nrows()} rows != {r.nrows()}"]
        for col, rtol in columns.items():
            if col not in c.colnames():
                out.append(f"{name}.{col}: missing")
                continue
            rv = [r.getcell(col, i) for i in range(r.nrows())]
            cv = [c.getcell(col, i) for i in range(c.nrows())]
            for i, (a, b) in enumerate(zip(rv, cv)):
                a, b = np.asarray(a), np.asarray(b)
                same = a.shape == b.shape and (np.array_equal(a, b) if a.dtype.kind in "USbiu"
                                               else np.allclose(a, b, rtol=rtol, atol=0.0))
                if not same:
                    out.append(f"{name}.{col} row {i} differs")
                    break
    return out


# --- Statistics helpers -------------------------------------------------------
def robust_std(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(_MAD_TO_SIGMA * np.median(np.abs(x - np.median(x)))) if x.size else math.nan


def _median(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else math.nan


def _nanmedian(x: np.ndarray, axis: int) -> np.ndarray:
    """nanmedian along `axis` without all-NaN warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=axis)


def distribution(x: np.ndarray, levels: Sequence[float] = Z_LEVELS) -> Dict[str, float]:
    """n, median, 95th/99th percentile, max and fractions above `levels`."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0, "median": math.nan, "p95": math.nan, "p99": math.nan, "max": math.nan,
                **{f"frac_gt_{lv:g}": math.nan for lv in levels}}
    p50, p95, p99 = np.percentile(x, [50, 95, 99])
    out = {"n": int(x.size), "median": float(p50), "p95": float(p95), "p99": float(p99), "max": float(x.max())}
    out.update({f"frac_gt_{lv:g}": float(np.mean(x > lv)) for lv in levels})
    return out


# --- Bandpass comparison ------------------------------------------------------
@dataclass
class GainDiff:
    """Per-solution differences of two gain tables, NaN where not comparable."""

    valid: np.ndarray            # [spw, ant, chan, pol] both unflagged with errors
    z: np.ndarray                # after common-phase removal, combined errors
    z_ref: np.ndarray            # after common-phase removal, in reference PARAMERR units
    err_ratio: np.ndarray        # err_c / err_r
    chan_amp_z: np.ndarray       # [spw, chan, pol] array-wide amplitude offset / its error
    chan_phase_z: np.ndarray     # [spw, chan, pol] array-wide phase offset / its error
    chan_amp: np.ndarray         # [spw, chan, pol] median |g_c|/|g_r| - 1
    chan_phase_deg: np.ndarray   # [spw, chan, pol] median phase difference
    z_raw: np.ndarray            # before
    amp_ratio: np.ndarray
    dphase_deg: np.ndarray
    rel_sigma: np.ndarray        # sqrt(err_r^2 + err_c^2) / |g_r|
    common_phase_deg: np.ndarray  # [spw, chan, pol]
    block_z: np.ndarray          # [spw, ant, pol]
    block_amp: np.ndarray        # |1 + mean| - 1
    block_phase_deg: np.ndarray


def gain_differences(ref: CalSolutions, cand: CalSolutions) -> GainDiff:
    """Align the common phase and compute per-solution and per-block statistics."""
    gr, gc = ref.param.astype(complex), cand.param.astype(complex)
    sig2 = ref.err.astype(float) ** 2 + cand.err.astype(float) ** 2
    tiny = np.finfo(np.float32).tiny       # CASA leaves denormal gains in some flagged solutions
    valid = (~ref.flag & ~cand.flag & (ref.err > 0) & (cand.err > 0)
             & np.isfinite(gr) & np.isfinite(gc) & (np.abs(gr) > tiny) & (np.abs(gc) > tiny))
    safe_sig2 = np.where(valid, sig2, 1.0)
    q = np.where(valid, gc * np.conj(gr), 0.0)
    w = np.where(valid, np.abs(gr) ** 2 / safe_sig2, 0.0)       # 1 / rel_sigma^2
    phasor = np.sum(w * np.where(valid, q / np.where(valid, np.abs(q), 1.0), 0.0), axis=1)
    common = np.angle(phasor)                                  # [spw, chan, pol]
    gc_aligned = gc * np.exp(-1j * common)[:, None, :, :]

    def masked(x: np.ndarray) -> np.ndarray:
        return np.where(valid, x, np.nan)

    z = masked(np.abs(gc_aligned - gr) / np.sqrt(safe_sig2))
    err_r = np.where(valid, ref.err.astype(float), 1.0)
    z_ref = masked(np.abs(gc_aligned - gr) / err_r)
    # array-wide offsets per channel, in units of the reference relative error
    rel_err = err_r / np.abs(np.where(valid, gr, 1.0))
    n_ant = valid.sum(axis=1)
    scale = np.sqrt(np.maximum(n_ant, 1)) / 1.2533
    enough_ant = n_ant >= CHAN_OFFSET_MIN_ANTENNAS
    amp_dev = masked(np.abs(gc) / np.abs(np.where(valid, gr, 1.0)) - 1.0)
    ph_dev = masked(np.angle(gc * np.conj(np.where(valid, gr, 1.0))))
    chan_amp = _nanmedian(amp_dev, axis=1)
    chan_phase = _nanmedian(ph_dev, axis=1)
    chan_amp_z = np.where(enough_ant, _nanmedian(amp_dev / rel_err, axis=1) * scale, np.nan)
    chan_phase_z = np.where(enough_ant, _nanmedian(ph_dev / rel_err, axis=1) * scale, np.nan)
    z_raw = masked(np.abs(gc - gr) / np.sqrt(safe_sig2))
    safe_gr = np.where(valid, gr, 1.0)
    ratio = gc_aligned / safe_gr
    delta = np.where(valid, ratio - 1.0, 0.0)
    wsum = w.sum(axis=2)
    nchan = valid.sum(axis=2)
    mean = np.sum(w * delta, axis=2) / np.where(wsum > 0, wsum, 1.0)
    enough = nchan >= BLOCK_MIN_CHANNELS
    return GainDiff(
        valid=valid, z=z, z_ref=z_ref, err_ratio=masked(cand.err.astype(float) / err_r),
        chan_amp_z=chan_amp_z, chan_phase_z=chan_phase_z, chan_amp=np.where(enough_ant, chan_amp, np.nan),
        chan_phase_deg=np.where(enough_ant, np.degrees(chan_phase), np.nan), z_raw=z_raw,
        amp_ratio=masked(np.abs(ratio)), dphase_deg=masked(np.degrees(np.angle(ratio))),
        rel_sigma=masked(np.sqrt(safe_sig2) / np.abs(safe_gr)),
        common_phase_deg=np.where(valid.any(axis=1), np.degrees(common), np.nan),
        block_z=np.where(enough, np.abs(mean) * np.sqrt(wsum), np.nan),
        block_amp=np.where(enough, np.abs(1.0 + mean) - 1.0, np.nan),
        block_phase_deg=np.where(enough, np.degrees(np.angle(1.0 + mean)), np.nan),
    )


def summarize_gains(ref: CalSolutions, cand: CalSolutions, diff: GainDiff) -> Dict[str, Any]:
    """Distributions of z, amplitude ratio, phase difference, SNR; overall and per spw."""
    v = diff.valid
    per_spw = []
    for s in range(v.shape[0]):
        if not v[s].any():
            continue
        f = ref.chan_freq[s]
        per_spw.append({
            "spw": s, "freq_mhz": float(np.nanmean(f) / 1e6) if np.isfinite(f).any() else math.nan,
            "n": int(v[s].sum()),
            "amp_ratio_median": _median(diff.amp_ratio[s]), "amp_ratio_robust_std": robust_std(diff.amp_ratio[s]),
            "phase_median_deg": _median(diff.dphase_deg[s]), "phase_robust_std_deg": robust_std(diff.dphase_deg[s]),
            "z_p99": distribution(diff.z[s])["p99"], "block_z_max": float(np.nanmax(diff.block_z[s]))
            if np.isfinite(diff.block_z[s]).any() else math.nan,
            "z_ref_max": float(np.nanmax(diff.z_ref[s])), "paramerr_ratio_median": _median(diff.err_ratio[s]),
            "time_diff_s": float(cand.time[s] - ref.time[s]) if s < cand.time.size else math.nan,
            "antenna2": {"ref": ref.antenna2[s], "cand": cand.antenna2[s] if s < len(cand.antenna2) else None},
        })
    snr_ratio = np.where(v & (ref.snr > 0), cand.snr / np.where(ref.snr > 0, ref.snr, 1.0), np.nan)
    common = diff.common_phase_deg
    return {
        "n_compared": int(v.sum()),
        "z": distribution(diff.z),
        "z_before_phase_alignment": distribution(diff.z_raw),
        "worst": _worst_solutions(diff.z, ref, 10),
        "z_ref": {**distribution(diff.z_ref), "n_gt_3": int(np.sum(diff.z_ref > 3)),
                  "n_gt_5": int(np.sum(diff.z_ref > 5))},
        "worst_z_ref": _worst_solutions(diff.z_ref, ref, 10),
        "chan_offset": _channel_offsets(diff, ref),
        "paramerr_ratio": distribution(diff.err_ratio, ()),
        "time_diff_s_max": float(np.nanmax(np.abs(cand.time - ref.time))) if cand.time.size == ref.time.size
        else math.nan,
        "antenna2_mismatch_spws": [s for s in range(len(ref.antenna2))
                                   if s >= len(cand.antenna2) or cand.antenna2[s] != ref.antenna2[s]],
        "block_z": distribution(diff.block_z),
        "worst_blocks": _worst_blocks(diff, ref, 10),
        "amp_ratio_median": _median(diff.amp_ratio), "amp_ratio_robust_std": robust_std(diff.amp_ratio),
        "phase_median_deg": _median(diff.dphase_deg), "phase_robust_std_deg": robust_std(diff.dphase_deg),
        "expected_rel_sigma_median": _median(diff.rel_sigma),
        "common_phase_deg": {"median_abs": _median(np.abs(common)), "max_abs": float(np.nanmax(np.abs(common)))
                             if np.isfinite(common).any() else math.nan, "robust_std": robust_std(common)},
        "snr_ratio_median": _median(snr_ratio), "snr_ratio_robust_std": robust_std(snr_ratio),
        "refant": {"ref": ref.refants, "cand": cand.refants},
        "per_spw": per_spw,
    }


def _worst_solutions(z: np.ndarray, ref: CalSolutions, n: int) -> List[Dict[str, Any]]:
    flat = np.where(np.isfinite(z), z, -np.inf).ravel()
    out = []
    for idx in np.argsort(flat)[::-1][:n]:
        if not np.isfinite(flat[idx]):
            break
        s, a, c, p = np.unravel_index(idx, z.shape)
        out.append({"spw": int(s), "antenna": int(a), "name": _ant_name(ref, a), "chan": int(c),
                    "pol": int(p), "z": float(flat[idx])})
    return out


def _channel_offsets(diff: GainDiff, ref: CalSolutions, n: int = 10) -> Dict[str, Any]:
    """Largest array-wide amplitude and phase offsets per (spw, channel, pol)."""
    zz = np.fmax(np.abs(diff.chan_amp_z), np.abs(diff.chan_phase_z))
    flat = np.where(np.isfinite(zz), zz, -np.inf).ravel()
    worst = []
    for idx in np.argsort(flat)[::-1][:n]:
        if not np.isfinite(flat[idx]):
            break
        s, c, p = np.unravel_index(idx, zz.shape)
        f = ref.chan_freq[s, c] if c < ref.chan_freq.shape[1] else math.nan
        worst.append({"spw": int(s), "chan": int(c), "pol": int(p), "freq_mhz": float(f / 1e6),
                      "amp_offset": float(diff.chan_amp[s, c, p]), "amp_z": float(diff.chan_amp_z[s, c, p]),
                      "phase_offset_deg": float(diff.chan_phase_deg[s, c, p]),
                      "phase_z": float(diff.chan_phase_z[s, c, p])})
    finite = flat[np.isfinite(flat)]
    return {"max_z": float(finite.max()) if finite.size else math.nan,
            "n_gt_5": int(np.sum(finite > CHAN_OFFSET_Z_MAX)), "worst": worst}


def _worst_blocks(diff: GainDiff, ref: CalSolutions, n: int) -> List[Dict[str, Any]]:
    bz = np.where(np.isfinite(diff.block_z), diff.block_z, -np.inf)
    out = []
    for idx in np.argsort(bz.ravel())[::-1][:n]:
        s, a, p = np.unravel_index(idx, bz.shape)
        if not np.isfinite(bz[s, a, p]):
            break
        out.append({"spw": int(s), "antenna": int(a), "name": _ant_name(ref, a), "pol": int(p),
                    "block_z": float(bz[s, a, p]), "amp": float(diff.block_amp[s, a, p]),
                    "phase_deg": float(diff.block_phase_deg[s, a, p])})
    return out


def _ant_name(sol: CalSolutions, a: int) -> str:
    return sol.antenna_names[a] if a < len(sol.antenna_names) else str(a)


def compare_flags(ref: CalSolutions, cand: CalSolutions) -> Dict[str, Any]:
    """Flag agreement: totals, per spw, per antenna and fully flagged antenna-pols."""
    rf, cf = ref.flag, cand.flag
    rows = np.broadcast_to((ref.present | cand.present)[:, :, None, None], rf.shape)
    ref_only, cand_only = rf & ~cf, cf & ~rf
    total = int(rows.sum())
    per_ant = []
    ro_ant, co_ant = ref_only.sum(axis=(0, 2, 3)), cand_only.sum(axis=(0, 2, 3))
    for a in np.argsort(-(ro_ant + co_ant)):
        if ro_ant[a] + co_ant[a] == 0:
            break
        per_ant.append({"antenna": int(a), "name": _ant_name(ref, a),
                        "ref_only": int(ro_ant[a]), "cand_only": int(co_ant[a])})
    rdead, cdead = rf.all(axis=(0, 2)), cf.all(axis=(0, 2))   # [ant, pol]
    antpol = [{"antenna": int(a), "name": _ant_name(ref, a), "pol": int(p),
               "ref_fully_flagged": bool(rdead[a, p]), "cand_fully_flagged": bool(cdead[a, p])}
              for a, p in zip(*np.nonzero(rdead != cdead))]
    per_spw = [{"spw": s, "disagree_frac": float((ref_only[s] | cand_only[s]).sum() / rows[s].sum())}
               for s in range(rf.shape[0]) if rows[s].any()]
    dis = ref_only | cand_only
    edge = np.minimum(np.abs(ref.snr - BANDPASS_MINSNR), np.abs(cand.snr - BANDPASS_MINSNR)) \
        <= SNR_EDGE_FRAC * BANDPASS_MINSNR
    off = dis & ~edge
    off_list = [{"spw": int(s), "antenna": int(a), "chan": int(c), "pol": int(p), "ref_flag": bool(rf[s, a, c, p]),
                 "snr_ref": float(ref.snr[s, a, c, p]), "snr_cand": float(cand.snr[s, a, c, p])}
                for s, a, c, p in list(zip(*np.nonzero(off)))[:20]]
    return {
        "n_solutions": int(total),
        "ref_flagged": int((rf & rows).sum()), "cand_flagged": int((cf & rows).sum()),
        "ref_only": int(ref_only.sum()), "cand_only": int(cand_only.sum()),
        "disagree_frac": float((ref_only | cand_only).sum() / total) if total else math.nan,
        "missing_rows_cand": int((ref.present & ~cand.present).sum()),
        "extra_rows_cand": int((cand.present & ~ref.present).sum()),
        "antpol_full_flag_diff": antpol,
        "off_snr_edge": int(off.sum()), "off_snr_edge_examples": off_list,
        "per_antenna": per_ant[:40],
        "per_spw": per_spw,
    }


# --- Delay comparison ---------------------------------------------------------
def delay_errors(sol: CalSolutions) -> Tuple[np.ndarray, str]:
    """Per [spw, ant, pol] delay error: PARAMERR when filled, else scatter across spws."""
    ok = ~sol.flag[:, :, 0, :]
    err = sol.err[:, :, 0, :].astype(float)
    if ok.any() and np.all(err[ok] > 0):
        return err, "PARAMERR"
    tau = np.where(ok, sol.param[:, :, 0, :].real.astype(float), np.nan)
    sig = _MAD_TO_SIGMA * _nanmedian(np.abs(tau - _nanmedian(tau, 0)), 0)
    sig = np.where(ok.sum(axis=0) >= 3, np.maximum(sig, DELAY_ERR_FLOOR_NS), np.nan)
    return np.broadcast_to(sig, tau.shape), "scatter across spectral windows"


def compare_delays(ref: CalSolutions, cand: CalSolutions) -> Dict[str, Any]:
    """(tau_c - tau_r)/err per antenna/pol/spw after removing the common offset."""
    tr, tc = ref.param[:, :, 0, :].real.astype(float), cand.param[:, :, 0, :].real.astype(float)
    er, er_src = delay_errors(ref)
    ec, ec_src = delay_errors(cand)
    both = ~ref.flag[:, :, 0, :] & ~cand.flag[:, :, 0, :]
    d = np.where(both, tc - tr, np.nan)
    offset = _nanmedian(d, 1)                                  # [spw, pol]
    d = d - offset[:, None, :]
    z = np.abs(d) / np.sqrt(er ** 2 + ec ** 2)
    per_ant = np.nanmax(np.where(np.isfinite(z), z, -np.inf), axis=(0, 2))
    worst = [{"antenna": int(a), "name": _ant_name(ref, a), "z_max": float(per_ant[a]),
              "dtau_ns_median": _median(d[:, a, :])} for a in np.argsort(-per_ant)[:10] if np.isfinite(per_ant[a])]
    return {
        "n_compared": int(np.isfinite(z).sum()),
        "error_source": {"ref": er_src, "cand": ec_src},
        "common_offset_ns": {"median_abs": _median(np.abs(offset)), "max_abs": float(np.nanmax(np.abs(offset)))
                             if np.isfinite(offset).any() else math.nan},
        "abs_diff_ns": distribution(np.abs(d), levels=(1.0, 5.0)),
        "z": distribution(z),
        "worst": worst,
        "per_antenna_median_dtau_ns": [_median(d[:, a, :]) for a in range(d.shape[1])],
        "flags": compare_flags(ref, cand),
        "time_diff_s_max": float(np.nanmax(np.abs(cand.time - ref.time))) if cand.time.size == ref.time.size
        and np.isfinite(ref.time).any() else math.nan,
    }


# --- Loader checks ------------------------------------------------------------
def _applycal_child(spec_json: str) -> None:
    """Child process: simulate a tiny MS, applycal each table, report as JSON on stdout."""
    from casatasks import applycal
    from casatools import measures, simulator, table

    spec = json.loads(spec_json)
    ms, spw, step, tables = spec["ms"], spec["spw"], spec["step"], spec["tables"]
    tb, me = table(), measures()
    tb.open(tables[0] + "/ANTENNA")
    pos, names, diam = tb.getcol("POSITION"), list(tb.getcol("NAME")), tb.getcol("DISH_DIAMETER")
    tb.close()
    tb.open(tables[0] + "/SPECTRAL_WINDOW")
    cf = tb.getcell("CHAN_FREQ", spw)
    tb.close()
    nant = pos.shape[1]
    sm = simulator()
    sm.open(ms)
    sm.setconfig(telescopename="OVRO_LWA", x=pos[0], y=pos[1], z=pos[2], dishdiameter=diam,
                 mount=["alt-az"] * nant, antname=names, padname=names, coordsystem="global",
                 referencelocation=me.position("ITRF", *[f"{pos[i].mean()}m" for i in range(3)]))
    sm.setspwindow(spwname="probe", freq=f"{cf[0]}Hz", deltafreq=f"{cf[step] - cf[0]}Hz",
                   freqresolution=f"{cf[1] - cf[0]}Hz", nchannels=len(cf) // step, stokes="XX XY YX YY")
    sm.setfeed(mode="perfect X Y")
    sm.setfield(sourcename="probe", sourcedirection=me.direction("J2000", "0h0m0s", "37d0m0s"))
    sm.setlimits(shadowlimit=0.0, elevationlimit="-90deg")
    sm.setauto(autocorrwt=0.0)
    sm.settimes(integrationtime="10s", usehourangle=True, referencetime=me.epoch("UTC", "2026/01/01/00:00:00"))
    sm.observe("probe", "probe", starttime="0s", stoptime="10s")
    sm.close()
    chans = np.arange(0, (len(cf) // step) * step, step)
    results, first_flags = [], None
    for cal in tables:
        tb.open(ms, nomodify=False)
        shape = tb.getcol("DATA").shape
        tb.putcol("DATA", np.ones(shape, complex))
        tb.putcol("CORRECTED_DATA", np.zeros(shape, complex))
        tb.putcol("FLAG", np.zeros(shape, bool))
        tb.close()
        res: Dict[str, Any] = {"table": cal, "ok": False}
        try:
            applycal(vis=ms, gaintable=[cal], spwmap=[[spw]], calwt=[False], flagbackup=False)
            tb.open(ms)
            corr, flag = tb.getcol("CORRECTED_DATA"), tb.getcol("FLAG")
            a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
            tb.close()
            tb.open(cal)
            q = tb.query(f"SPECTRAL_WINDOW_ID=={spw}")
            g, gf, ant = q.getcol("CPARAM"), q.getcol("FLAG"), q.getcol("ANTENNA1")
            q.close()
            tb.close()
            gains = np.ones((nant, 2, g.shape[1]), complex)
            gflag = np.ones((nant, 2, g.shape[1]), bool)
            gains[ant], gflag[ant] = np.transpose(g, (2, 0, 1)), np.transpose(gf, (2, 0, 1))
            worst, n = 0.0, 0
            for k, (p, pq) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
                expect = 1.0 / (gains[a1, p][:, chans] * np.conj(gains[a2, pq][:, chans]))
                ok = ~gflag[a1, p][:, chans] & ~gflag[a2, pq][:, chans] & ~flag[k].T
                if ok.any():
                    worst = max(worst, float(np.max(np.abs(corr[k].T[ok] / expect[ok] - 1.0))))
                    n += int(ok.sum())
            res.update(ok=bool(np.any(corr != 0)), n_checked=n, max_rel_err=worst,
                       flagged_frac=float(flag.mean()))
            if first_flags is None:
                first_flags = flag
            res["flag_mismatch_frac_vs_first"] = float(np.mean(flag != first_flags))
            if not res["ok"]:
                res["error"] = "applycal wrote no corrected data"
        except Exception as exc:  # CASA raises assorted exception types
            res["error"] = f"{type(exc).__name__}: {exc}"
        results.append(res)
    print("APPLYCAL_PROBE " + json.dumps(results))


def applycal_probe(tables: Sequence[Path], spw: int) -> List[Dict[str, Any]]:
    """Run CASA applycal with each table on a simulated one-integration MS (subprocess)."""
    package_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([package_root] + [p for p in [env.get("PYTHONPATH")] if p])
    with tempfile.TemporaryDirectory(prefix="fastcal_validate_") as tmp:
        spec = json.dumps({"ms": str(Path(tmp) / "probe.ms"), "spw": int(spw), "step": APPLYCAL_CHANNEL_STEP,
                           "tables": [str(Path(t).resolve()) for t in tables]})
        cmd = [sys.executable, "-c", "import sys; from ovro_fastcal.validate import _applycal_child; "
               "_applycal_child(sys.argv[1])", spec]
        try:
            proc = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True, timeout=APPLYCAL_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return [{"table": str(t), "ok": False, "error": "applycal probe timed out"} for t in tables]
    for line in proc.stdout.splitlines():
        if line.startswith("APPLYCAL_PROBE "):
            return json.loads(line[len("APPLYCAL_PROBE "):])
    log.debug("applycal probe stderr:\n%s", proc.stderr)
    tail = (proc.stderr.strip().splitlines() or ["no output"])[-1]
    return [{"table": str(t), "ok": False, "error": f"probe failed (exit {proc.returncode}): {tail}"} for t in tables]


def _import_gsi_fastcal(gsi_src: Optional[Path]) -> Any:
    if gsi_src is not None and str(gsi_src) not in sys.path:
        sys.path.insert(0, str(gsi_src))
    try:
        from gpu_subband_imaging.stages import fastcal
    except ImportError as exc:
        log.info("gpu_subband_imaging not importable (%s); skipping its loader check", exc)
        return None
    return fastcal


def check_gsi_loader(fastcal: Any, sol: CalSolutions) -> Dict[str, Any]:
    """Load every spw with gpu-subband-imaging's ``_solutions`` and check it against the table."""
    nant = sol.param.shape[1]
    dead_mismatch, worst, nspw = 0, 0.0, 0
    try:
        for s in np.nonzero(sol.present.any(axis=1))[0]:
            freq = sol.chan_freq[s][np.isfinite(sol.chan_freq[s])]
            gains, dead = fastcal._solutions(sol.path, int(s), freq, nant)
            if gains.shape != (nant, len(freq), 2) or not np.all(np.isfinite(gains)):
                return {"ok": False, "error": f"spw {s}: gains shape {gains.shape} or non-finite values"}
            expect_dead = sol.present[s][:, None] & sol.flag[s].all(axis=1)
            dead_mismatch += int((dead != expect_dead).sum())
            ok = ~sol.flag[s] & (np.abs(sol.param[s]) > np.finfo(np.float32).tiny)
            if ok.any():
                ref = sol.param[s][ok]
                worst = max(worst, float(np.max(np.abs(gains[ok] - ref) / np.abs(ref))))
            nspw += 1
    except Exception as exc:  # report any loader failure as a check result
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": dead_mismatch == 0 and worst < APPLYCAL_REL_TOL, "n_spw": nspw,
            "dead_mismatch": dead_mismatch, "max_rel_err": worst}


# --- QA products --------------------------------------------------------------
def qa_inventory(ref: ResultDir, cand: ResultDir) -> Dict[str, Any]:
    """Files under QA/ present in only one result (date/LST tokens normalised)."""

    def files(res: ResultDir) -> Dict[str, Path]:
        if not res.qa.is_dir():
            return {}
        return {res.normalise(str(p.relative_to(res.qa))): p for p in res.qa.rglob("*")
                if p.is_file() and p.name != "table.lock"}

    rf, cf = files(ref), files(cand)
    return {"n_ref": len(rf), "n_cand": len(cf), "missing": sorted(set(rf) - set(cf)),
            "extra": sorted(set(cf) - set(rf)), "matched": {k: (rf[k], cf[k]) for k in sorted(set(rf) & set(cf))}}


def tree_inventory(ref: ResultDir, cand: ResultDir) -> Dict[str, Any]:
    """Every file of the result tree (tables/, QA/, ms/ ...), date/LST tokens normalised, present in only
    one result.  Includes casacore storage-manager files (table.f0i, table.f0_TSM1, ...), so a table
    written with a different layout than CASA's shows up here."""

    def files(res: ResultDir) -> List[str]:
        return [res.normalise(str(p.relative_to(res.root))) for p in res.root.rglob("*") if p.is_file()]

    rf, cf = set(files(ref)), set(files(cand))
    return {"n_ref": len(rf), "n_cand": len(cf), "missing": sorted(rf - cf), "extra": sorted(cf - rf)}


def compare_flagversions(ref: ResultDir, cand: ResultDir) -> Dict[str, Any]:
    """ms/*.flagversions: the version list and every flags.* table (FLAG, FLAG_ROW) bitwise."""
    from casacore.tables import table

    rdirs, cdirs = sorted((ref.root / "ms").glob("*.flagversions")), sorted((cand.root / "ms").glob("*.flagversions"))
    if not rdirs:
        return {"skipped": "reference has no flag versions", "ok": None}
    if not cdirs:
        return {"error": "candidate has no flag versions", "ok": False}
    fr, fc = rdirs[0], cdirs[0]

    def version_list(d: Path, res: ResultDir) -> List[str]:
        """Version names and comments; the autosave date and time are run-specific (runs across midnight)."""
        f = d / "FLAG_VERSION_LIST"
        return [re.sub(r"(\d{4}-\d{2}-\d{2}|<DATE>) \d{2}:\d{2}:\d{2}", "<DATETIME>", res.normalise(x))
                for x in f.read_text().splitlines()] if f.is_file() else []

    out: Dict[str, Any] = {"list_ref": version_list(fr, ref), "list_cand": version_list(fc, cand), "versions": {}}
    out["list_equal"] = out["list_ref"] == out["list_cand"]
    names = sorted(p.name for p in fr.iterdir() if p.name.startswith("flags."))
    for name in names:
        if not (fc / name).is_dir():
            out["versions"][name] = {"missing": True, "identical": False}
            continue
        with table(str(fr / name), ack=False) as a, table(str(fc / name), ack=False) as b:
            e: Dict[str, Any] = {"nrow": [a.nrows(), b.nrows()]}
            if a.nrows() == b.nrows():
                nd = ndr = 0
                for r0 in range(0, a.nrows(), FLAGVERSION_ROWS_PER_READ):
                    k = min(FLAGVERSION_ROWS_PER_READ, a.nrows() - r0)
                    nd += int(np.count_nonzero(a.getcol("FLAG", r0, k) != b.getcol("FLAG", r0, k)))
                    ndr += int(np.count_nonzero(a.getcol("FLAG_ROW", r0, k) != b.getcol("FLAG_ROW", r0, k)))
                e.update(flag_diff=nd, flag_row_diff=ndr)
            e["identical"] = a.nrows() == b.nrows() and e.get("flag_diff") == 0 and e.get("flag_row_diff") == 0
        out["versions"][name] = e
    out["extra_in_cand"] = sorted(p.name for p in fc.iterdir() if p.name.startswith("flags.") and p.name not in names)
    out["ok"] = bool(out["list_equal"] and names and all(v["identical"] for v in out["versions"].values())
                     and not out["extra_in_cand"])
    return out


_NUMERIC = re.compile(r"^[-+\u2212]?(\d+([.,:]\d+)*|\.\d+)([eE][-+\u2212]?\d+)?(%|s|ms|deg|Jy|MHz|h)?$")


def _pdf_pages(path: Path, res: ResultDir) -> Tuple[Optional[int], List[List[str]]]:
    """Page count (pdfinfo) and per page the sorted words of pdftotext, without numbers (tick labels,
    measured values) and run-specific tokens (dates, times, paths)."""
    info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    text = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True).stdout
    pages = []
    for page in text.split("\f"):
        words = []
        for w in res.normalise(page).split():
            core = w.strip(",;:()[]{}'\"")
            if not core or _NUMERIC.match(core) or "/" in core or re.match(r"^\d{4}-\d{2}-\d{2}", core):
                continue
            words.append(core)
        pages.append(sorted(words))
    while pages and not pages[-1]:
        pages.pop()
    return (int(m.group(1)) if m else None), pages


def compare_pdfs(ref: ResultDir, cand: ResultDir) -> Dict[str, Any]:
    """Every PDF under QA/: page count and per-page words apart from numbers (see _pdf_pages)."""
    out: Dict[str, Any] = {}
    for rp in sorted(ref.qa.rglob("*.pdf")):
        key = ref.normalise(str(rp.relative_to(ref.qa)))
        cands = [p for p in cand.qa.rglob("*.pdf") if cand.normalise(str(p.relative_to(cand.qa))) == key]
        if not cands:
            out[key] = {"missing": True, "ok": False}
            continue
        try:
            nr, pr = _pdf_pages(rp, ref)
            nc, pc = _pdf_pages(cands[0], cand)
        except OSError as exc:            # pdfinfo / pdftotext not installed
            out[key] = {"skipped": f"{type(exc).__name__}: {exc}", "ok": None}
            continue
        diff_pages = [i for i in range(max(len(pr), len(pc)))
                      if (pr[i] if i < len(pr) else []) != (pc[i] if i < len(pc) else [])]
        example = []
        if diff_pages:
            i = diff_pages[0]
            a, b = set(pr[i] if i < len(pr) else []), set(pc[i] if i < len(pc) else [])
            example = [f"-{w}" for w in sorted(a - b)][:8] + [f"+{w}" for w in sorted(b - a)][:8]
        out[key] = {"pages": [nr, nc], "pages_equal": nr == nc, "text_diff_pages": diff_pages[:20],
                    "n_text_diff_pages": len(diff_pages), "example": example,
                    "ok": nr == nc and not diff_pages}
    return out


def _read_image(path: Path) -> Tuple[np.ndarray, Any]:
    from astropy.io import fits

    with fits.open(path, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        header = hdul[0].header.copy()
    while data.ndim > 2:
        data = data[0]
    return data, header


def compare_wcs(rh: Any, ch: Any) -> List[str]:
    """Header geometry differences (axes, reference pixel/value, increments, units)."""
    issues = []
    naxis = int(rh.get("NAXIS", 0))
    if int(ch.get("NAXIS", 0)) != naxis:
        return [f"NAXIS {ch.get('NAXIS')} != {naxis}"]
    for i in range(1, naxis + 1):
        for key in (f"NAXIS{i}", f"CTYPE{i}", f"CUNIT{i}"):
            if str(rh.get(key, "")).strip() != str(ch.get(key, "")).strip():
                issues.append(f"{key} {ch.get(key)!r} != {rh.get(key)!r}")
        for key in (f"CRPIX{i}", f"CDELT{i}"):
            if not math.isclose(float(rh.get(key, 0.0)), float(ch.get(key, 0.0)), rel_tol=1e-9, abs_tol=1e-12):
                issues.append(f"{key} {ch.get(key)} != {rh.get(key)}")
        rv, cv = float(rh.get(f"CRVAL{i}", 0.0)), float(ch.get(f"CRVAL{i}", 0.0))
        ctype = str(rh.get(f"CTYPE{i}", ""))
        if ctype.startswith(("RA", "DEC")):
            delta = abs((cv - rv + 180.0) % 360.0 - 180.0)
            if ctype.startswith("RA"):
                delta *= math.cos(math.radians(float(rh.get("CRVAL2", 0.0))))
            tol = WCS_PIX_TOL * abs(float(rh.get(f"CDELT{i}", 0.0)))
        else:
            delta, tol = abs(cv - rv), 1e-9 * max(abs(rv), 1.0)
        if delta > tol:
            issues.append(f"CRVAL{i} {cv} != {rv}")
    if str(rh.get("BUNIT", "")).strip().upper() != str(ch.get("BUNIT", "")).strip().upper():
        issues.append(f"BUNIT {ch.get('BUNIT')!r} != {rh.get('BUNIT')!r}")
    rd, cd = rh.get("DATE-OBS"), ch.get("DATE-OBS")
    if rd is not None or cd is not None:
        try:
            from astropy.time import Time
            dt = abs((Time(str(cd), scale="utc") - Time(str(rd), scale="utc")).sec)
            if not dt <= DATE_OBS_TOL_S:
                issues.append(f"DATE-OBS {cd} != {rd} ({dt:.3g} s)")
        except (ValueError, TypeError):
            issues.append(f"DATE-OBS {cd!r} vs {rd!r} not comparable")
    return issues


def _celestial_wcs(header: Any) -> Any:
    """Celestial WCS of an image header, without astropy's header-fix chatter."""
    from astropy.wcs import WCS, FITSFixedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header).celestial


def _mask_for(image: Path) -> Optional[Path]:
    m = re.match(r"^(.*_\d{1,2}h)-", image.name)
    if not m:
        return None
    mask = image.with_name(f"{m.group(1)}-horizon-mask.fits")
    return mask if mask.is_file() and mask != image else None


def _beam_pixels(header: Any) -> Tuple[float, float, float]:
    """(BMAJ in pixels, beam area in pixels, pixel size in deg); NaN without a beam."""
    pix = abs(float(header.get("CDELT2", header.get("CDELT1", math.nan))))
    bmaj, bmin = float(header.get("BMAJ", math.nan)), float(header.get("BMIN", math.nan))
    area = math.pi * bmaj * bmin / (4.0 * math.log(2.0)) / pix ** 2
    return bmaj / pix, area, pix


def measure_source(data: np.ndarray, header: Any, valid: np.ndarray, ra: float, dec: float,
                   centre: Optional[Tuple[float, float]] = None) -> Optional[Dict[str, float]]:
    """Peak and background-subtracted integrated flux of a point-like source.

    The aperture is centred on `centre` (pixel x, y) when given, so the reference and
    candidate are integrated over the same pixels; otherwise on the peak near (ra, dec).
    """
    bmaj_pix, beam_area, _ = _beam_pixels(header)
    if not np.isfinite(bmaj_pix):
        return None
    x0, y0 = _celestial_wcs(header).all_world2pix([[ra, dec]], 0)[0]
    ny, nx = data.shape
    if not (np.isfinite(x0) and np.isfinite(y0) and 0 <= x0 < nx and 0 <= y0 < ny):
        return None
    if not valid[int(round(y0)), int(round(x0))]:
        return None
    r_search = max(SEARCH_RADIUS_BEAMS * bmaj_pix, MIN_RADIUS_PIX)
    r_ap = max(APERTURE_RADIUS_BEAMS * bmaj_pix, MIN_RADIUS_PIX)
    half = int(math.ceil(r_search + 2.0 * r_ap)) + 1
    ylo, yhi = max(int(y0) - half, 0), min(int(y0) + half + 1, ny)
    xlo, xhi = max(int(x0) - half, 0), min(int(x0) + half + 1, nx)
    cut, ok = data[ylo:yhi, xlo:xhi], valid[ylo:yhi, xlo:xhi]
    yy, xx = np.mgrid[ylo:yhi, xlo:xhi]
    search = ok & ((xx - x0) ** 2 + (yy - y0) ** 2 <= r_search ** 2)
    if not search.any():
        return None
    iy, ix = np.unravel_index(np.argmax(np.where(search, cut, -np.inf)), cut.shape)
    px, py = float(ix + xlo), float(iy + ylo)
    cx, cy = centre if centre is not None else (px, py)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    aperture = ok & (r2 <= r_ap ** 2)
    annulus = ok & (r2 > r_ap ** 2) & (r2 <= (2.0 * r_ap) ** 2)
    if annulus.sum() < 10:
        return None
    bkg = float(np.median(cut[annulus]))
    local_rms = robust_std(cut[annulus])
    n_ap = int(aperture.sum())
    return {"peak": float(cut[iy, ix]), "peak_err": local_rms,
            "integrated": float(np.sum(cut[aperture] - bkg) / beam_area),
            "integrated_err": local_rms * math.sqrt(n_ap / beam_area), "x": cx, "y": cy,
            "peak_x": px, "peak_y": py, "local_rms": local_rms}


def flux_agrees(ref: float, cand: float, ref_err: float, cand_err: float) -> bool:
    """Within FLUX_TOL_FRAC of the reference or FLUX_TOL_SIGMA combined sigma."""
    if not (math.isfinite(ref) and math.isfinite(cand)):
        return math.isnan(ref) and math.isnan(cand)
    sigma = math.hypot(np.nan_to_num(ref_err), np.nan_to_num(cand_err))
    return bool(abs(cand - ref) <= max(FLUX_TOL_FRAC * abs(ref), FLUX_TOL_SIGMA * sigma))


def _noise_region(data: np.ndarray, header: Any, valid: np.ndarray) -> np.ndarray:
    """Valid pixels away from the calibrators."""
    region = valid.copy()
    bmaj_pix, _, _ = _beam_pixels(header)
    radius = 2.0 * max(APERTURE_RADIUS_BEAMS * bmaj_pix, MIN_RADIUS_PIX) if np.isfinite(bmaj_pix) else 0.0
    if radius <= 0:
        return region
    wcs = _celestial_wcs(header)
    yy, xx = np.ogrid[0:data.shape[0], 0:data.shape[1]]
    for ra, dec in SOURCES.values():
        x0, y0 = wcs.all_world2pix([[ra, dec]], 0)[0]
        if np.isfinite(x0) and np.isfinite(y0):
            region &= (xx - x0) ** 2 + (yy - y0) ** 2 > radius ** 2
    return region


def compare_image(ref_path: Path, cand_path: Path) -> Dict[str, Any]:
    """WCS, noise, difference map and calibrator fluxes of one FITS image pair."""
    rd, rh = _read_image(ref_path)
    cd, ch = _read_image(cand_path)
    out: Dict[str, Any] = {"wcs_issues": compare_wcs(rh, ch)}
    if rd.shape != cd.shape:
        out["wcs_issues"].append(f"shape {cd.shape} != {rd.shape}")
        return out
    if "horizon-mask" in ref_path.name:
        out["mask_pixel_disagree_frac"] = float(np.mean((rd > 0.5) != (cd > 0.5)))
        return out
    valid = np.isfinite(rd) & np.isfinite(cd)
    mask_path = _mask_for(ref_path)
    if mask_path is not None:
        mask, _ = _read_image(mask_path)
        if mask.shape == rd.shape:
            valid &= mask > 0.5
    region = _noise_region(rd, rh, valid)
    rms_r, rms_c = robust_std(rd[region]), robust_std(cd[region])
    out.update(rms_ref=rms_r, rms_cand=rms_c, noise_ratio=rms_c / rms_r if rms_r > 0 else math.nan)
    norm = (cd - rd)[valid] / rms_r if rms_r > 0 else np.array([])
    out["diff_over_rms"] = {"mean": float(np.mean(norm)) if norm.size else math.nan,
                            "std": float(np.std(norm)) if norm.size else math.nan,
                            "p99_abs": float(np.percentile(np.abs(norm), 99)) if norm.size else math.nan,
                            "max_abs": float(np.max(np.abs(norm))) if norm.size else math.nan}
    sources = {}
    for name, (ra, dec) in SOURCES.items():
        mr = measure_source(rd, rh, valid, ra, dec)
        if mr is None:
            continue
        mc = measure_source(cd, ch, valid, ra, dec, centre=(mr["x"], mr["y"]))
        if mc is None:
            sources[name] = {"ok": False, "error": "not measurable in candidate"}
            continue
        ok = (flux_agrees(mr["peak"], mc["peak"], mr["peak_err"], mc["peak_err"])
              and flux_agrees(mr["integrated"], mc["integrated"], mr["integrated_err"], mc["integrated_err"]))
        sources[name] = {"ok": ok, "ref": mr, "cand": mc,
                         "peak_ratio": mc["peak"] / mr["peak"] if mr["peak"] else math.nan,
                         "integrated_ratio": mc["integrated"] / mr["integrated"] if mr["integrated"] else math.nan}
    out["sources"] = sources
    return out


@dataclass(frozen=True)
class CsvSpec:
    """How to compare one family of QA CSVs."""

    pattern: str
    keys: Tuple[str, ...]
    fluxes: Tuple[Tuple[str, str], ...]
    noise: Tuple[str, ...] = ()
    position: Optional[Tuple[str, str]] = None


CSV_SPECS = (
    CsvSpec(r"QA_plot_spectrum_.*\.csv$", ("channel_idx",),
            (("flux_imfit", "flux_err_imfit"), ("flux_imstat", "flux_err_imstat"),
             ("flux_corrected", "flux_err_corrected")), ("rms",), ("fit_ra_rad", "fit_dec_rad")),
    CsvSpec(r"QA_plot_scintillation_spectra_.*\.csv$", ("time_idx", "channel_idx"), (("flux_jy", "flux_err_jy"),)),
)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        lines = [ln for ln in fh if ln.strip()]
    if lines and lines[0].startswith("#"):
        lines[0] = lines[0].lstrip("# ")
    return list(csv.DictReader(lines))


def _num(row: Dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "nan"))
    except ValueError:
        return math.nan


def compare_qa_csv(ref_path: Path, cand_path: Path, spec: CsvSpec) -> Dict[str, Any]:
    """Flux agreement per row (matched on key columns), noise ratio and position shift."""
    ref_rows = {tuple(r.get(k) for k in spec.keys): r for r in _read_csv(ref_path)}
    cand_rows = {tuple(r.get(k) for k in spec.keys): r for r in _read_csv(cand_path)}
    failures, ratios, noise, shifts = [], [], [], []
    for key in sorted(set(ref_rows) & set(cand_rows)):
        r, c = ref_rows[key], cand_rows[key]
        for col, err in spec.fluxes:
            fr, fc = _num(r, col), _num(c, col)
            if not flux_agrees(fr, fc, _num(r, err), _num(c, err)):
                failures.append({"key": list(key), "column": col, "ref": fr, "cand": fc})
            if np.isfinite(fr) and np.isfinite(fc) and fr:
                ratios.append(fc / fr)
        for col in spec.noise:
            nr, nc = _num(r, col), _num(c, col)
            if np.isfinite(nr) and nr > 0 and np.isfinite(nc):
                noise.append(nc / nr)
        if spec.position:
            ra_r, de_r = _num(r, spec.position[0]), _num(r, spec.position[1])
            ra_c, de_c = _num(c, spec.position[0]), _num(c, spec.position[1])
            if all(np.isfinite([ra_r, de_r, ra_c, de_c])):
                shifts.append(math.degrees(math.hypot((ra_c - ra_r) * math.cos(de_r), de_c - de_r)) * 3600.0)
    noise_arr = np.asarray(noise)
    return {
        "rows_ref": len(ref_rows), "rows_cand": len(cand_rows),
        "rows_missing": len(set(ref_rows) - set(cand_rows)), "rows_compared": len(set(ref_rows) & set(cand_rows)),
        "flux_failures": failures, "flux_ratio_median": _median(np.asarray(ratios)),
        "flux_ratio_min": float(np.min(ratios)) if ratios else math.nan,
        "flux_ratio_max": float(np.max(ratios)) if ratios else math.nan,
        "noise_ratio_max_dev": float(np.max(np.abs(noise_arr - 1.0))) if noise_arr.size else math.nan,
        "position_shift_arcsec_max": float(np.max(shifts)) if shifts else math.nan,
    }


def compare_qa(ref: ResultDir, cand: ResultDir) -> Dict[str, Any]:
    """Inventory, FITS images and QA CSVs."""
    inv = qa_inventory(ref, cand)
    images, csvs = {}, {}
    for name, (rp, cp) in inv["matched"].items():
        if name.endswith(".fits"):
            log.info("Comparing image %s", name)
            try:
                images[name] = compare_image(rp, cp)
            except (OSError, ValueError) as exc:
                images[name] = {"error": f"{type(exc).__name__}: {exc}", "wcs_issues": ["unreadable"]}
        else:
            spec = next((s for s in CSV_SPECS if re.search(s.pattern, name)), None)
            if spec is not None:
                csvs[name] = compare_qa_csv(rp, cp, spec)
    return {"inventory": {k: inv[k] for k in ("n_ref", "n_cand", "missing", "extra")},
            "images": images, "csv": csvs}


# --- Verdict ------------------------------------------------------------------
def _criterion(name: str, passed: Optional[bool], value: Any, threshold: str, detail: str = "",
               required: bool = True) -> Dict[str, Any]:
    """passed None means "not evaluated": a FAIL for a required criterion, a SKIP for an optional one."""
    if passed is None and required:
        passed, detail = False, ("not evaluated (required); " + detail).rstrip("; ")
    return {"name": name, "passed": passed, "value": value, "threshold": threshold, "detail": detail,
            "required": required}


def bandpass_criteria(label: str, cmp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """PASS/FAIL criteria of one bandpass comparison."""
    if "error" in cmp:
        return [_criterion(f"{label}.compared", False, None, "comparable", cmp["error"])]
    g, f = cmp["gains"], cmp["flags"]
    spw_bias = max((abs(s["amp_ratio_median"] - 1.0) for s in g["per_spw"]), default=math.nan)
    err_bias = max((abs(s["paramerr_ratio_median"] - 1.0) for s in g["per_spw"]), default=math.nan)
    zr, co = g["z_ref"], g["chan_offset"]
    worst_co = co["worst"][0] if co["worst"] else {}
    out = [
        _criterion(f"{label}.gain_zref_p99", zr["p99"] < GAIN_ZREF_P99_MAX, zr["p99"], f"< {GAIN_ZREF_P99_MAX}",
                   "per solution, units of reference PARAMERR"),
        _criterion(f"{label}.gain_zref_max", zr["max"] < GAIN_ZREF_MAX, zr["max"], f"< {GAIN_ZREF_MAX}",
                   f"n > 3: {zr['n_gt_3']}; worst {g['worst_z_ref'][:1]}"),
        _criterion(f"{label}.gain_zref_n_gt_5", zr["n_gt_5"] <= GAIN_ZREF_N5_MAX, zr["n_gt_5"],
                   f"<= {GAIN_ZREF_N5_MAX}"),
        _criterion(f"{label}.chan_offset_z_max", co["max_z"] < CHAN_OFFSET_Z_MAX, co["max_z"],
                   f"< {CHAN_OFFSET_Z_MAX}", f"array-wide offset per channel; worst {worst_co}"),
        _criterion(f"{label}.paramerr_bias_worst_spw", err_bias < SPW_PARAMERR_BIAS_MAX, err_bias,
                   f"< {SPW_PARAMERR_BIAS_MAX}", "median err_c/err_r - 1"),
        _criterion(f"{label}.time", g["time_diff_s_max"] < TIME_TOL_S, g["time_diff_s_max"], f"< {TIME_TOL_S} s",
                   "solution TIME per spw"),
        _criterion(f"{label}.antenna2", not g["antenna2_mismatch_spws"], len(g["antenna2_mismatch_spws"]),
                   "same refant per spw", f"spws {g['antenna2_mismatch_spws'][:5]}"),
        _criterion(f"{label}.gain_z_p99", g["z"]["p99"] < GAIN_Z99_MAX, g["z"]["p99"], f"< {GAIN_Z99_MAX}"),
        _criterion(f"{label}.gain_z_frac_gt_3", g["z"]["frac_gt_3"] < GAIN_Z3_FRAC_MAX, g["z"]["frac_gt_3"],
                   f"< {GAIN_Z3_FRAC_MAX}"),
        _criterion(f"{label}.gain_block_z_p99", g["block_z"]["p99"] < GAIN_BLOCK_Z99_MAX, g["block_z"]["p99"],
                   f"< {GAIN_BLOCK_Z99_MAX}", "coherent per (spw, antenna, pol) difference"),
        _criterion(f"{label}.amp_bias", abs(g["amp_ratio_median"] - 1.0) < GAIN_AMP_BIAS_MAX,
                   g["amp_ratio_median"] - 1.0, f"|x| < {GAIN_AMP_BIAS_MAX}"),
        _criterion(f"{label}.amp_bias_worst_spw", spw_bias < SPW_AMP_BIAS_MAX, spw_bias, f"< {SPW_AMP_BIAS_MAX}"),
        _criterion(f"{label}.flag_disagree", f["disagree_frac"] < FLAG_DISAGREE_MAX, f["disagree_frac"],
                   f"< {FLAG_DISAGREE_MAX}", f"ref-only {f['ref_only']}, cand-only {f['cand_only']}"),
        _criterion(f"{label}.antpol_full_flag_diff", len(f["antpol_full_flag_diff"]) <= ANTPOL_FLAG_DIFF_MAX,
                   len(f["antpol_full_flag_diff"]), f"<= {ANTPOL_FLAG_DIFF_MAX}"),
        _criterion(f"{label}.snr_bias", abs(g["snr_ratio_median"] - 1.0) < SNR_BIAS_MAX,
                   g["snr_ratio_median"] - 1.0, f"|x| < {SNR_BIAS_MAX}"),
    ]
    limit = FLAG_OFF_EDGE_MAX if label == "B" else FLAGGED_OFF_EDGE_MAX
    out.append(_criterion(f"{label}.flag_off_snr_edge", f["off_snr_edge"] <= limit, f["off_snr_edge"],
                          f"<= {limit}", f"flag disagreements with SNR not within {SNR_EDGE_FRAC:.0%} of "
                          f"{BANDPASS_MINSNR:g}; e.g. {f['off_snr_edge_examples'][:2]}"))
    schema = cmp.get("schema")
    if schema is not None:
        out.insert(0, _criterion(f"{label}.schema", schema["ok"], len(schema["issues"]), "no issues",
                                 "; ".join(schema["issues"][:5])))
    for key, check in (("applycal", cmp.get("applycal")), ("gsi_loader", cmp.get("gsi_loader"))):
        if check is not None:
            passed = None if check.get("skipped") else bool(check.get("ok"))
            out.append(_criterion(f"{label}.{key}", passed, check.get("max_rel_err"),
                                  f"loads, rel err < {APPLYCAL_REL_TOL}", check.get("error", ""), required=False))
    return out


def delay_criteria(cmp: Dict[str, Any]) -> List[Dict[str, Any]]:
    if "error" in cmp:
        return [_criterion("K.compared", False, None, "comparable", cmp["error"])]
    f = cmp["flags"]
    out = [
        _criterion("K.delay_z_p99", cmp["z"]["p99"] < DELAY_Z99_MAX, cmp["z"]["p99"], f"< {DELAY_Z99_MAX}",
                   f"|dtau| p99 {cmp['abs_diff_ns']['p99']:.3g} ns; errors: {cmp['error_source']['ref']}"),
        _criterion("K.flag_disagree", f["disagree_frac"] < FLAG_DISAGREE_MAX, f["disagree_frac"],
                   f"< {FLAG_DISAGREE_MAX}"),
        _criterion("K.time", cmp["time_diff_s_max"] < TIME_TOL_S if np.isfinite(cmp["time_diff_s_max"]) else None,
                   cmp["time_diff_s_max"], f"< {TIME_TOL_S} s", "solution TIME per spw"),
        _criterion("K.antpol_full_flag_diff", len(f["antpol_full_flag_diff"]) <= ANTPOL_FLAG_DIFF_MAX,
                   len(f["antpol_full_flag_diff"]), f"<= {ANTPOL_FLAG_DIFF_MAX}"),
    ]
    if cmp.get("schema") is not None:
        out.insert(0, _criterion("K.schema", cmp["schema"]["ok"], len(cmp["schema"]["issues"]), "no issues",
                                 "; ".join(cmp["schema"]["issues"][:5])))
    return out


def qa_criteria(qa: Dict[str, Any]) -> List[Dict[str, Any]]:
    inv, images, csvs = qa["inventory"], qa["images"], qa["csv"]
    wcs_bad = [n for n, r in images.items() if r.get("wcs_issues")]
    noise_dev = [abs(r["noise_ratio"] - 1.0) for r in images.values() if np.isfinite(r.get("noise_ratio", math.nan))]
    src = [(n, s, r) for n, img in images.items() for s, r in img.get("sources", {}).items()]
    flux_bad = [f"{n}:{s}" for n, s, r in src if not r["ok"]]
    csv_fail = [f"{n}:{f['column']}@{f['key']}" for n, r in csvs.items() for f in r["flux_failures"]]
    csv_noise = [r["noise_ratio_max_dev"] for r in csvs.values() if np.isfinite(r["noise_ratio_max_dev"])]
    n_csv = sum(r["rows_compared"] for r in csvs.values())
    return [
        _criterion("QA.inventory", not inv["missing"], len(inv["missing"]), "no missing files",
                   f"{len(inv['extra'])} extra; missing e.g. {inv['missing'][:3]}"),
        _criterion("QA.image_wcs", not wcs_bad if images else None, len(wcs_bad), "identical geometry",
                   f"{len(images)} images; e.g. {wcs_bad[:3]}"),
        _criterion("QA.image_flux", not flux_bad if src else None, len(flux_bad),
                   f"within {FLUX_TOL_FRAC:.0%} or {FLUX_TOL_SIGMA:g} sigma",
                   f"{len(src)} source measurements; e.g. {flux_bad[:3]}"),
        _criterion("QA.image_noise", (max(noise_dev) <= NOISE_RATIO_TOL) if noise_dev else None,
                   max(noise_dev) if noise_dev else None, f"|ratio - 1| <= {NOISE_RATIO_TOL}"),
        _criterion("QA.csv_flux", not csv_fail if n_csv else None, len(csv_fail),
                   f"within {FLUX_TOL_FRAC:.0%} or {FLUX_TOL_SIGMA:g} sigma",
                   f"{n_csv} rows; e.g. {csv_fail[:3]}"),
        _criterion("QA.csv_noise", (max(csv_noise) <= NOISE_RATIO_TOL) if csv_noise else None,
                   max(csv_noise) if csv_noise else None, f"|ratio - 1| <= {NOISE_RATIO_TOL}"),
    ]


# --- Driver -------------------------------------------------------------------
def _compare_table_pair(label: str, ref_path: Path, cand_path: Path, delay: bool) -> Optional[Dict[str, Any]]:
    if not ref_path.is_dir():
        log.info("%s: no reference table, skipped", label)
        return None
    if not cand_path.is_dir():
        return {"error": f"candidate table missing: {cand_path}"}
    log.info("Comparing %s tables", label)
    try:
        schema = check_schema(ref_path, cand_path)
        ref, cand = load_caltable(ref_path), load_caltable(cand_path)
    except (RuntimeError, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    if ref.shape != cand.shape:
        return {"error": f"shape {cand.shape} != {ref.shape}", "schema": schema}
    if delay:
        out = compare_delays(ref, cand)
    else:
        diff = gain_differences(ref, cand)
        out = {"gains": summarize_gains(ref, cand, diff), "flags": compare_flags(ref, cand), "_diff": diff}
    out.update(schema=schema, _ref=ref, _cand=cand)
    return out


SECTIONS = ("B", "B.flagged", "K", "QA", "inventory", "flagversions", "pdf")


def validate(ref_dir: Path, cand_dir: Path, run_casa: bool = True,
             gsi_src: Optional[Path] = None, plots: Optional[Path] = None,
             only: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Run the comparisons (all, or the SECTIONS in `only`) and return the report (JSON-serialisable
    after `to_jsonable`)."""
    wanted = set(SECTIONS if not only else only)
    unknown = wanted - set(SECTIONS)
    if unknown:
        raise ValueError(f"unknown sections {sorted(unknown)}; choose from {SECTIONS}")
    ref, cand = resolve_result_dir(ref_dir), resolve_result_dir(cand_dir)
    log.info("Reference %s, candidate %s", ref.root, cand.root)
    report: Dict[str, Any] = {"reference": str(ref.root), "candidate": str(cand.root), "criteria": []}
    fastcal = _import_gsi_fastcal(gsi_src)
    for label, rp, cp in (("B", ref.bandpass, cand.bandpass), ("B.flagged", ref.bandpass_flagged,
                                                                   cand.bandpass_flagged)):
        if label not in wanted:
            continue
        cmp = _compare_table_pair(label, rp, cp, delay=False)
        if cmp is None:
            continue
        if "error" not in cmp:
            if run_casa:
                spw = int(cmp["_ref"].shape[0] // 2)
                log.info("%s: CASA applycal probe on spw %d", label, spw)
                probe = applycal_probe([rp, cp], spw)
                cmp["applycal"] = _probe_summary(probe)
            if fastcal is not None:
                cmp["gsi_loader"] = check_gsi_loader(fastcal, cmp["_cand"])
        report[label] = cmp
        report["criteria"] += bandpass_criteria(label, cmp)
    kcmp = _compare_table_pair("K", ref.delay, cand.delay, delay=True) if "K" in wanted else None
    if kcmp is not None:
        report["K"] = kcmp
        report["criteria"] += delay_criteria(kcmp)
    if "QA" in wanted:
        report["QA"] = compare_qa(ref, cand)
        report["criteria"] += qa_criteria(report["QA"])
    if "inventory" in wanted:
        inv = tree_inventory(ref, cand)
        report["inventory"] = inv
        report["criteria"].append(_criterion("inventory.tree", not inv["missing"] and not inv["extra"],
                                             len(inv["missing"]) + len(inv["extra"]), "identical file list",
                                             f"{inv['n_ref']} ref / {inv['n_cand']} cand files; missing e.g. "
                                             f"{inv['missing'][:3]}; extra e.g. {inv['extra'][:3]}"))
    if "flagversions" in wanted:
        fv = compare_flagversions(ref, cand)
        report["flagversions"] = fv
        bad = [n for n, v in fv.get("versions", {}).items() if not v["identical"]]
        report["criteria"].append(_criterion("flagversions.identical", fv.get("ok"), len(bad), "bitwise identical",
                                             fv.get("error") or fv.get("skipped") or
                                             f"list equal {fv.get('list_equal')}; differing {bad[:3]}",
                                             required="skipped" not in fv))
    if "pdf" in wanted:
        pdfs = compare_pdfs(ref, cand)
        report["pdf"] = pdfs
        checked = {k: v for k, v in pdfs.items() if v.get("ok") is not None}
        pages_bad = [k for k, v in checked.items() if v.get("missing") or not v.get("pages_equal")]
        text_bad = [k for k, v in checked.items() if v.get("missing") or v.get("n_text_diff_pages")]
        tools = any(v.get("ok") is not None for v in pdfs.values()) or not pdfs
        report["criteria"].append(_criterion("pdf.page_count", not pages_bad if checked or not pdfs else None, len(pages_bad),
                                             "same page count", f"{len(pdfs)} PDFs; e.g. {pages_bad[:2]}",
                                             required=tools))
        report["criteria"].append(_criterion(
            "pdf.text", not text_bad if checked or not pdfs else None, len(text_bad), "same words apart from numbers",
            "; ".join(f"{k}: {pdfs[k].get('n_text_diff_pages')} pages, e.g. {pdfs[k].get('example', [])[:6]}"
                      for k in text_bad[:2]), required=tools))
    failed = [c["name"] for c in report["criteria"] if c["passed"] is False]
    skipped = [c["name"] for c in report["criteria"] if c["passed"] is None]
    report["verdict"] = "FAIL" if failed else "PASS"
    report["failed"] = failed
    report["skipped"] = skipped
    if plots is not None:
        make_plots(report, plots)
    return report


def _probe_summary(probe: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Candidate applycal result plus its agreement with the reference."""
    ref, cand = probe[0], probe[-1]
    out = dict(cand)
    out["reference"] = ref
    out["ok"] = bool(cand.get("ok")) and cand.get("max_rel_err", math.inf) < APPLYCAL_REL_TOL
    if not ref.get("ok"):
        out["skipped"] = True
        out["error"] = f"probe failed on the reference too: {ref.get('error', '')}"
    return out


def to_jsonable(obj: Any) -> Any:
    """Plain JSON types; NaN/inf become null; private (underscore) keys are dropped."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _fmt(x: Any) -> str:
    if isinstance(x, float):
        return "nan" if not math.isfinite(x) else f"{x:.4g}"
    return str(x)


def format_report(report: Dict[str, Any]) -> str:
    """Short human-readable summary."""
    lines = [f"Reference: {report['reference']}", f"Candidate: {report['candidate']}",
             f"Verdict:   {report['verdict']} ({len(report['criteria'])} criteria, "
             f"{len(report.get('skipped', []))} optional skipped: {report.get('skipped', [])})", ""]
    for c in report["criteria"]:
        state = {True: "PASS", False: "FAIL", None: "SKIP"}[c["passed"]]
        detail = f"  [{c['detail']}]" if c["detail"] else ""
        lines.append(f"  {state}  {c['name']:<32} {_fmt(c['value']):>12}  ({c['threshold']}){detail}")
    for label in ("B", "B.flagged"):
        g = report.get(label, {}).get("gains")
        if g:
            lines += ["", f"{label}: {g['n_compared']} solutions; z median {_fmt(g['z']['median'])}, "
                      f"p95 {_fmt(g['z']['p95'])}, p99 {_fmt(g['z']['p99'])}, max {_fmt(g['z']['max'])}; "
                      f"amp ratio {_fmt(g['amp_ratio_median'])} +- {_fmt(g['amp_ratio_robust_std'])}; "
                      f"phase {_fmt(g['phase_median_deg'])} +- {_fmt(g['phase_robust_std_deg'])} deg; "
                      f"common phase removed: median |.| {_fmt(g['common_phase_deg']['median_abs'])} deg, "
                      f"max {_fmt(g['common_phase_deg']['max_abs'])} deg; expected relative sigma "
                      f"{_fmt(g['expected_rel_sigma_median'])}",
                      f"{label}: z in reference PARAMERR units: p99 {_fmt(g['z_ref']['p99'])}, max "
                      f"{_fmt(g['z_ref']['max'])}, n > 3: {g['z_ref']['n_gt_3']}, n > 5: {g['z_ref']['n_gt_5']}; "
                      f"largest array-wide channel offset {_fmt(g['chan_offset']['max_z'])} sigma "
                      f"{g['chan_offset']['worst'][:1]}; PARAMERR ratio per spw "
                      f"{[round(x['paramerr_ratio_median'] - 1, 5) for x in g['per_spw']]}; "
                      f"|dTIME| max {_fmt(g['time_diff_s_max'])} s"]
    k = report.get("K")
    if k and "error" not in k:
        lines += ["", f"K: {k['n_compared']} delays; |dtau| median {_fmt(k['abs_diff_ns']['median'])} ns, "
                  f"p99 {_fmt(k['abs_diff_ns']['p99'])} ns; z p99 {_fmt(k['z']['p99'])}; common offset max "
                  f"{_fmt(k['common_offset_ns']['max_abs'])} ns"]
    if "QA" in report:
        inv = report["QA"]["inventory"]
        lines += ["", f"QA: {inv['n_ref']} reference files, {inv['n_cand']} candidate files, "
                  f"{len(inv['missing'])} missing, {len(inv['extra'])} extra"]
    return "\n".join(lines)


# --- Plots --------------------------------------------------------------------
def make_plots(report: Dict[str, Any], outdir: Path) -> None:
    """Diagnostic PNGs: z histograms, ratio/phase vs frequency, flags, delays, fluxes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for label in ("B", "B.flagged"):
        cmp = report.get(label)
        if not cmp or "_diff" not in cmp:
            continue
        diff, ref = cmp["_diff"], cmp["_ref"]
        tag = label.replace(".", "_")
        z = diff.z[np.isfinite(diff.z)]
        fig, ax = plt.subplots(figsize=(6, 4))
        bins = np.linspace(0, max(5.0, float(np.percentile(z, 99.9)) if z.size else 5.0), 80)
        ax.hist(z, bins=bins, histtype="step", label="candidate vs reference")
        x = 0.5 * (bins[1:] + bins[:-1])
        ax.plot(x, z.size * np.diff(bins) * 4 * x * np.exp(-2 * x ** 2), "--", label="noise at PARAMERR")
        ax.set(yscale="log", xlabel="|g_c - g_r| / sqrt(err_r^2 + err_c^2)", ylabel="solutions", title=label)
        ax.legend()
        fig.savefig(outdir / f"{tag}_z_hist.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        freq = ref.chan_freq / 1e6
        amp, ph = _nanmedian(diff.amp_ratio, 1), _nanmedian(diff.dphase_deg, 1)
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        for p, name in enumerate(("X", "Y")):
            axes[0].plot(freq.ravel(), amp[..., p].ravel(), ".", ms=2, label=name)
            axes[1].plot(freq.ravel(), ph[..., p].ravel(), ".", ms=2, label=name)
            axes[2].plot(freq.ravel(), diff.common_phase_deg[..., p].ravel(), ".", ms=2, label=name)
        axes[0].set_ylabel("median |g_c|/|g_r|")
        axes[1].set_ylabel("median phase diff (deg)")
        axes[2].set_ylabel("common phase removed (deg)")
        axes[2].set_xlabel("frequency (MHz)")
        axes[0].legend()
        fig.savefig(outdir / f"{tag}_vs_freq.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        rf, cf = cmp["_ref"].flag, cmp["_cand"].flag
        fig, ax = plt.subplots(figsize=(9, 3))
        ant = np.arange(rf.shape[1])
        ax.bar(ant, (rf & ~cf).sum(axis=(0, 2, 3)), width=1.0, label="reference only")
        ax.bar(ant, -(cf & ~rf).sum(axis=(0, 2, 3)), width=1.0, label="candidate only")
        ax.set(xlabel="antenna index", ylabel="flag differences", title=f"{label} flags")
        ax.legend()
        fig.savefig(outdir / f"{tag}_flags_per_antenna.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    k = report.get("K")
    if k and "per_antenna_median_dtau_ns" in k:
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(np.asarray(k["per_antenna_median_dtau_ns"], float), ".")
        ax.set(xlabel="antenna index", ylabel="median dtau (ns)", title="K: candidate - reference")
        fig.savefig(outdir / "K_delay_diff.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    rows = [(n, s, r) for n, img in report.get("QA", {}).get("images", {}).items()
            for s, r in img.get("sources", {}).items()
            if "peak_ratio" in r]
    if rows:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot([r["peak_ratio"] for _, _, r in rows], "o", label="peak")
        ax.plot([r["integrated_ratio"] for _, _, r in rows], "s", mfc="none", label="integrated")
        ax.axhspan(1 - FLUX_TOL_FRAC, 1 + FLUX_TOL_FRAC, alpha=0.2)
        ax.set_xticks(range(len(rows)))
        ax.set_xticklabels([f"{s} {Path(n).name[:40]}" for n, s, _ in rows], rotation=90, fontsize=6)
        ax.set(ylabel="candidate / reference")
        ax.legend()
        fig.savefig(outdir / "QA_flux_ratios.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    log.info("Plots written to %s", outdir)


def _default_gsi_src() -> Optional[Path]:
    path = Path(__file__).resolve().parents[3] / "gpu-subband-imaging" / "src"
    return path if path.is_dir() else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ovro_fastcal.validate", description=__doc__.split("\n")[0])
    parser.add_argument("reference", type=Path, help="reference (CASA) result directory")
    parser.add_argument("candidate", type=Path, help="candidate result directory")
    parser.add_argument("--json", type=Path, help="write the full report as JSON")
    parser.add_argument("--plots", type=Path, help="write diagnostic PNGs to this directory")
    parser.add_argument("--no-casa", action="store_true", help="skip the CASA applycal probe")
    parser.add_argument("--only", default=None,
                        help=f"comma-separated sections to compare (default all): {','.join(SECTIONS)}")
    parser.add_argument("--gsi-src", type=Path, default=_default_gsi_src(),
                        help="gpu-subband-imaging src/ directory for the fastcal loader check")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = validate(args.reference, args.candidate, run_casa=not args.no_casa,
                      gsi_src=args.gsi_src, plots=args.plots,
                      only=[x.strip() for x in args.only.split(",") if x.strip()] if args.only else None)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(to_jsonable(report), indent=1))
        log.info("JSON report written to %s", args.json)
    print(format_report(report))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
