"""Delay (K) diagnostic: replica of the production CASA ``gaincal(gaintype='K')`` step.

Production (delay_calibration.run_delay_calibration) runs, after bandpass + applycal,
``gaincal(vis=<concat MS>, gaintype='K', scan='1', solint='inf', refant=CAL_REFANT,
uvrange=<determine_calibration_uv_range>, spw=<subbands >= DELAY_CAL_MIN_FREQ_MHZ>,
minsnr=DELAY_CAL_MIN_SNR, gaintable=[])`` and then qa.analyze_and_plot_delays (comparison with
the reference table, SNAP2 board diagnostics, delay plot and CSV).

What CASA 6.5 computes there (casatools/src/code/synthesis, msvis):
  * Input: the DATA column (gaintable=[] -> nothing pre-applied, i.e. NOT bandpass corrected) of
    scan 1, which in the concatenated MS is the first integration only. FLAG already holds the
    applycal (calflag) flags of the bandpass step.
  * uvrange (MSSelection): comma-separated ranges are a union; lambda units use the SPW
    REF_FREQUENCY and sqrt(u^2 + v^2). The production ranges ('>5lambda,<350lambda') select all rows.
  * CalSolvingVi2::corrIndepFlags: a (row, channel) flagged in any correlation is flagged in all.
  * CalSolvingVi2: weights from SIGMA (resetWeightsUsingSigma).
  * VisEquation::divideCorrByModel (K Jones is normalizable): unflagged samples with |M| > 0
    become DATA/MODEL (in double precision) with weight * |M|^2; flagged samples get weight 0.
  * AveragingTvi2 (solint='inf', one integration): value = (V * w) / w, 0 where w = 0; a row is
    flagged when all its samples are flagged.
  * Calibrater::genericGatherAndSolve: an SPW is solved only if SolveDataBuffer::Ok() (some
    unflagged sample with positive weight); otherwise it gets no rows in the table.
  * KJones::solveOneSDB, for every unflagged row with the refant and each parallel hand: zero-pad
    the channels to 8x, centred FFT (LatticeFFT::cfft), peak of |FFT| over bins 1..N-2 (first
    maximum), parabolic refinement fpk = ipk + 0.5 - (a[ipk+1] - a[ipk]) / (a[ipk-1] - 2 a[ipk]
    + a[ipk+1]) (single precision as in CASA), delay = (fpk - N/2) / N / df in ns, negated when
    the antenna is ANTENNA2 of the refant baseline. A solution needs amax > 0 and a non-zero
    denominator. There is no least-squares refinement and no SNR: PARAMERR and SNR stay 0 and
    minsnr is not applied. Unsolved antennas are 0 and flagged; the refant is 0 and unflagged.
  * TIME (SDBList::aggregateTimeCentroid): average of the rows' averaged TIME_CENTROID weighted
    by their summed weight spectrum. AveragingTvi2 gives a row whose channel-median weight is 0
    (more than half of its channels flagged) TIME instead of TIME_CENTROID.
  * Table: one row per antenna for each solved SPW (INTERVAL 0, ANTENNA2 -1); SPECTRAL_WINDOW
    collapsed to one channel per SPW (SolvableVisCal::createMemCalTable2,
    FreqMetaData::calcFreqMeta, setCTFrequencies).
"""
from __future__ import annotations

import logging
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

PAD_FACTOR = 8                  # KJones::solveOneSDB: nPadChan = nChan * 8
C_LIGHT = 299792458.0

ModelFn = Callable[[int, np.ndarray, np.ndarray, np.ndarray], np.ndarray]
"""model(spw_id, uvw (nrow, 3), freqs (nchan,), time (nrow,)) -> Stokes-I model (nrow, nchan)."""


@dataclass
class SpwVisibilities:
    """Visibilities of one SPW of the delay solve (the rows of one or more integrations).

    data/flag: (nrow, nchan, ncorr) with ncorr 4 (XX, XY, YX, YY), 2 (XX, YY) or 1.
    model: (nrow, nchan) Stokes-I model (XX = YY) or (nrow, nchan, ncorr).
    sigma: (nrow, ncorr) SIGMA (weights 1/sigma^2 as CASA); None means unit weights.
    time_centroid: TIME_CENTROID (None: equal to time).
    Only the earliest integration is used (production solves scan='1').
    has_unflagged_data, solution_time: integration_summary() over all selected rows of the
    integration, for callers that pass only the refant rows; None computes them from the rows.
    """
    spw_id: int
    freqs: np.ndarray
    data: np.ndarray
    model: np.ndarray
    flag: np.ndarray
    antenna1: np.ndarray
    antenna2: np.ndarray
    uvw: np.ndarray
    time: np.ndarray
    sigma: Optional[np.ndarray] = None
    flag_row: Optional[np.ndarray] = None
    ref_freq: Optional[float] = None
    time_centroid: Optional[np.ndarray] = None
    has_unflagged_data: Optional[bool] = None
    solution_time: Optional[float] = None


@dataclass
class DelaySolution:
    """Antenna delays [ns] relative to the refant for the solved SPWs (CASA FPARAM / FLAG)."""
    spw_ids: np.ndarray        # (nspw,)
    times: np.ndarray          # (nspw,) TIME of the solution
    delay_ns: np.ndarray       # (nspw, nant, npol) float32
    flag: np.ndarray           # (nspw, nant, npol) bool
    refant: int


# ----------------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------------

_UNITS = {"": (1.0, False), "m": (1.0, False), "km": (1.0e3, False),
          "lambda": (1.0, True), "klambda": (1.0e3, True), "mlambda": (1.0e6, True)}
_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_RANGE = re.compile(rf"^{_NUM}\s*~\s*{_NUM}\s*([a-zA-Z]*)$")
_BOUND = re.compile(rf"^([<>])\s*{_NUM}\s*([a-zA-Z]*)$")


def parse_uvrange(uvrange: str) -> List[Tuple[float, float, bool]]:
    """CASA uvrange string -> list of (lo, hi, in_lambda) ranges whose union is selected.

    Supports 'a~b<unit>', '<a<unit>' and '>a<unit>' terms separated by commas (MSSelection treats
    the list as a union), units m, km, lambda, klambda, Mlambda (default m). '' selects all rows.
    """
    ranges: List[Tuple[float, float, bool]] = []
    for term in (t.strip() for t in uvrange.split(",")):
        if not term:
            continue
        m = _RANGE.match(term)
        if m:
            lo, hi, unit = float(m.group(1)), float(m.group(2)), m.group(3)
        else:
            m = _BOUND.match(term)
            if not m:
                raise ValueError(f"Unsupported uvrange term: {term!r}")
            value, unit = float(m.group(2)), m.group(3)
            lo, hi = (value, np.inf) if m.group(1) == ">" else (-np.inf, value)
        if unit.lower() not in _UNITS:
            raise ValueError(f"Unsupported uvrange unit: {unit!r}")
        scale, in_lambda = _UNITS[unit.lower()]
        ranges.append((lo * scale, hi * scale, in_lambda))
    return ranges


def uvrange_mask(uvw: np.ndarray, ref_freq: float, uvrange: str) -> np.ndarray:
    """Rows selected by `uvrange` (MSSelection: sqrt(u^2 + v^2), lambda at the SPW REF_FREQUENCY)."""
    ranges = parse_uvrange(uvrange)
    if not ranges:
        return np.ones(uvw.shape[0], bool)
    uvdist = np.hypot(uvw[:, 0], uvw[:, 1])
    sel = np.zeros(uvw.shape[0], bool)
    for lo, hi, in_lambda in ranges:
        d = uvdist * (ref_freq / C_LIGHT) if in_lambda else uvdist
        if np.isfinite(lo) and np.isfinite(hi):
            sel |= (d >= lo) & (d <= hi)
        else:
            sel |= (d > lo) & (d < hi)
    return sel


def _parallel_hands(ncorr: int) -> List[int]:
    """KJones::solveOneSDB: nC = 2 parallel hands stepping by 3 for full-pol data."""
    return [0, 3] if ncorr > 2 else list(range(ncorr))


# ----------------------------------------------------------------------------------------------
# Solver
# ----------------------------------------------------------------------------------------------

def _sample_flags(flag: np.ndarray, flag_row: Optional[np.ndarray]) -> np.ndarray:
    """(nrow, nchan) flags after FLAG_ROW and CalSolvingVi2::corrIndepFlags."""
    out = flag.any(axis=2)
    if flag_row is not None:
        out |= flag_row[:, None]
    return out


def _weights(sigma: Optional[np.ndarray], nrow: int, ncorr: int) -> np.ndarray:
    """(nrow, ncorr) solve weights 1/SIGMA^2 (resetWeightsUsingSigma), 0 where SIGMA <= 0."""
    if sigma is None:
        return np.ones((nrow, ncorr), np.float32)
    s = sigma.astype(np.float32)
    with np.errstate(divide="ignore"):
        return np.where(s > 0, np.float32(1.0) / (s * s), np.float32(0.0)).astype(np.float32)


def integration_summary(time: np.ndarray, time_centroid: Optional[np.ndarray], flag: np.ndarray,
                        flag_row: Optional[np.ndarray], sigma: Optional[np.ndarray],
                        model: np.ndarray) -> Tuple[bool, float]:
    """SolveDataBuffer::Ok() and the solution TIME for the selected rows of one integration.

    Weight spectrum after divideCorrByModel: 0 where flagged, else 1/SIGMA^2 times |M|^2 where
    |M| > 0 (cross hands of a Stokes-I model are 0, so not scaled). AveragingTvi2 uses the row's
    channel-median weight (even-length mean): if it is 0 for an unflagged row, the averaged
    TIME_CENTROID becomes TIME. SDBList::aggregateTimeCentroid weights rows by their summed
    weight spectrum.
    """
    nrow, nchan, ncorr = flag.shape
    hands = _parallel_hands(ncorr)
    unflagged = ~_sample_flags(flag, flag_row)
    w0 = _weights(sigma, nrow, ncorr)
    n_unflagged = unflagged.sum(axis=1)
    has_data = bool(np.any((n_unflagged > 0) & (w0 > 0).any(axis=1)))
    median_positive = 2 * n_unflagged >= nchan if nchan % 2 == 0 else 2 * n_unflagged > nchan
    row_weighted = median_positive & (w0 > 0).any(axis=1)
    tc = time if time_centroid is None else time_centroid
    row_time = np.where(unflagged.any(axis=1) & ~row_weighted, time, tc)
    wsum = np.zeros(nrow, np.float64)
    for c in range(ncorr):
        if model.ndim == 3:
            m = model[:, :, c]
        elif c in hands:
            m = model
        else:
            wsum += w0[:, c].astype(np.float64) * n_unflagged
            continue
        a2 = np.abs(m.astype(np.complex64)) ** 2
        scale = np.where(unflagged, np.where(a2 > 0, a2, np.float32(1.0)), np.float32(0.0))
        wsum += w0[:, c].astype(np.float64) * scale.sum(axis=1, dtype=np.float32)
    total = wsum.sum()
    solution_time = float((wsum * row_time).sum() / total) if total > 0 else float(np.mean(time))
    return has_data, solution_time


def _solve_inputs(spw: SpwVisibilities, refant: int, uvrange: str
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """Refant baselines of the selected first integration, divided by the model and averaged.

    Returns (a1, a2, vis (nrow, npol, nchan) complex64, row_flagged (nrow,), solvable, time).
    """
    t0 = spw.time.min()
    ref_freq = spw.ref_freq if spw.ref_freq is not None else float(spw.freqs[0])
    selected = np.flatnonzero((spw.time == t0) & uvrange_mask(spw.uvw, ref_freq, uvrange))
    solvable, time = spw.has_unflagged_data, spw.solution_time
    if solvable is None or time is None:
        tc = None if spw.time_centroid is None else spw.time_centroid[selected]
        flag_row = None if spw.flag_row is None else spw.flag_row[selected]
        sigma = None if spw.sigma is None else spw.sigma[selected]
        summary = integration_summary(spw.time[selected], tc, spw.flag[selected], flag_row,
                                      sigma, spw.model[selected])
        solvable = summary[0] if solvable is None else solvable
        time = summary[1] if time is None else time
    a1, a2 = spw.antenna1[selected], spw.antenna2[selected]
    rows = selected[(a1 != a2) & ((a1 == refant) | (a2 == refant))]

    flag = _sample_flags(spw.flag[rows], None if spw.flag_row is None else spw.flag_row[rows])
    hands = _parallel_hands(spw.flag.shape[2])
    sigma = None if spw.sigma is None else spw.sigma[rows]
    w = np.where(flag[:, :, None], np.float32(0.0),
                 _weights(sigma, rows.size, spw.flag.shape[2])[:, None, hands])
    data = spw.data[rows][:, :, hands].astype(np.complex64)
    model = spw.model[rows]
    model = (model[:, :, None] if model.ndim == 2 else model[:, :, hands]).astype(np.complex64)
    model = np.broadcast_to(model, data.shape)
    amp = np.abs(model)
    divide = (w > 0) & (amp > 0)                                           # divideCorrByModel
    with np.errstate(divide="ignore", invalid="ignore"):
        vis = np.where(divide, (data.astype(np.complex128) / model).astype(np.complex64), data)
        w = np.where(divide, w * (amp * amp), w).astype(np.float32)
        acc = vis * w                                                      # AveragingTvi2
        vis = np.where(w != 0, acc / w, acc).astype(np.complex64)
    return (spw.antenna1[rows], spw.antenna2[rows], np.ascontiguousarray(vis.transpose(0, 2, 1)),
            flag.all(axis=1), solvable, time)


def fft_delays(vis: np.ndarray, df_hz: float) -> Tuple[np.ndarray, np.ndarray]:
    """KJones::solveOneSDB peak search on (..., nchan) complex64 spectra.

    Returns delay [ns] float32 (...) and ok (...) = a peak was found (amax > 0, denom != 0).
    """
    from scipy import fft as sfft

    nchan = vis.shape[-1]
    npad = nchan * PAD_FACTOR
    pad = np.zeros(vis.shape[:-1] + (npad,), np.complex64)
    off = nchan * (PAD_FACTOR - 1) // 2
    pad[..., off:off + nchan] = vis
    spec = sfft.fftshift(sfft.fft(pad, axis=-1, workers=-1), axes=-1)
    amp = np.abs(spec).astype(np.float32)
    search = np.where(np.isnan(amp[..., 1:npad - 1]), -np.inf, amp[..., 1:npad - 1])
    ipk = np.argmax(search, axis=-1) + 1

    def at(i: np.ndarray) -> np.ndarray:
        return np.take_along_axis(amp, i[..., None], axis=-1)[..., 0]

    alo, amax, ahi = at(ipk - 1), at(ipk), at(ipk + 1)
    f32, f64 = np.float32, np.float64
    denom = (alo.astype(f64) - 2.0 * amax.astype(f64) + ahi.astype(f64)).astype(f32)
    ok = (amax > 0) & (np.abs(denom) > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = ((ahi - amax) / denom).astype(f32)
        fpk = (ipk.astype(f32).astype(f64) + 0.5 - frac.astype(f64)).astype(f32)
        delay = ((fpk - f32(npad // 2)) / f32(npad)).astype(f32)
        delay = (delay.astype(f64) / df_hz).astype(f32)
        delay = (delay.astype(f64) / 1.0e-9).astype(f32)
    return np.where(ok, delay, f32(0.0)), ok


def solve_spw(spw: SpwVisibilities, nant: int, refant: int, uvrange: str
              ) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Solve one SPW. Returns (time, delay_ns (nant, npol), ok (nant, npol)) or None if CASA
    would find no unflagged data (no rows for this SPW)."""
    a1, a2, vis, row_flagged, solvable, time = _solve_inputs(spw, refant, uvrange)
    if not solvable:
        return None
    npol = vis.shape[1]
    use = ~row_flagged
    df = float(spw.freqs[1] - spw.freqs[0])
    delay, ok = fft_delays(vis[use], df)
    ant = np.where(a2[use] == refant, a1[use], a2[use])
    sign = np.where(a2[use] == refant, np.float32(1.0), np.float32(-1.0))
    par = np.zeros((nant, npol), np.float32)
    par_ok = np.zeros((nant, npol), bool)
    for p in range(npol):
        good = ok[:, p]
        par[ant[good], p] = sign[good] * delay[good, p]
        par_ok[ant[good], p] = True
    par[refant] = 0.0
    par_ok[refant] = True
    return time, par, par_ok


def solve_delays(spws: Sequence[SpwVisibilities], nant: int, refant: int, uvrange: str
                 ) -> DelaySolution:
    """Solve all SPWs (gaincal gaintype='K', solint='inf', one solution per SPW)."""
    spw_ids, times, delays, oks = [], [], [], []
    for spw in sorted(spws, key=lambda s: s.spw_id):
        res = solve_spw(spw, nant, refant, uvrange)
        if res is None:
            log.warning("SPW %d: no unflagged data; no delay solutions (as CASA).", spw.spw_id)
            continue
        spw_ids.append(spw.spw_id)
        times.append(res[0])
        delays.append(res[1])
        oks.append(res[2])
    if not spw_ids:
        raise RuntimeError("No SPW has unflagged data for the delay solve.")
    return DelaySolution(spw_ids=np.asarray(spw_ids, np.int32), times=np.asarray(times),
                         delay_ns=np.stack(delays), flag=~np.stack(oks), refant=refant)


# ----------------------------------------------------------------------------------------------
# Table
# ----------------------------------------------------------------------------------------------

def _seq_sum(x: np.ndarray) -> float:
    """Sequential sum (casacore sum() accumulates in order)."""
    return float(np.cumsum(np.asarray(x, np.float64))[-1])


def _collapse_spw_subtable(path: str, solved: Sequence[int]) -> None:
    """One-channel SPECTRAL_WINDOW of a K table, as CASA writes it.

    createMemCalTable2 (all rows, flagged): CHAN_FREQ = mean, CHAN_WIDTH/RESOLUTION/EFFECTIVE_BW =
    sums, NUM_CHAN 1. setCTFrequencies (solved SPWs, unflagged): FreqMetaData width-weighted
    centroid freq, CHAN_WIDTH = EFFECTIVE_BW = summed width, RESOLUTION = TOTAL_BANDWIDTH = freq.
    """
    from casacore.tables import table
    t = table(path, readonly=False, ack=False)
    solved_set = set(int(s) for s in solved)
    for row in range(t.nrows()):
        chfr = np.asarray(t.getcell("CHAN_FREQ", row), np.float64)
        chwid = np.asarray(t.getcell("CHAN_WIDTH", row), np.float64)
        chres = np.asarray(t.getcell("RESOLUTION", row), np.float64)
        cheff = np.asarray(t.getcell("EFFECTIVE_BW", row), np.float64)
        if row in solved_set:
            w = chwid / chwid[0]
            wsum = _seq_sum(w)
            freq = _seq_sum((chfr - chfr[0]) * w) / wsum + chfr[0]
            width = wsum * chwid[0]
            cells = {"CHAN_FREQ": [freq], "CHAN_WIDTH": [width], "RESOLUTION": [freq],
                     "EFFECTIVE_BW": [width], "TOTAL_BANDWIDTH": freq, "FLAG_ROW": False}
        else:
            cells = {"CHAN_FREQ": [_seq_sum(chfr) / chfr.size], "CHAN_WIDTH": [_seq_sum(chwid)],
                     "RESOLUTION": [_seq_sum(chres)], "EFFECTIVE_BW": [_seq_sum(cheff)],
                     "FLAG_ROW": True}
        for col, value in cells.items():
            t.putcell(col, row, np.asarray(value) if isinstance(value, list) else value)
        t.putcell("NUM_CHAN", row, 1)
    t.close()


def write_delay_table(path: str, sol: DelaySolution, ms_template: str, spw_tables: Sequence[str],
                      ms_name: str) -> str:
    """Write `sol` as a CASA K Jones table (schema of production's diagnostic_<date>_<lst>.K).

    ms_template: MS whose ANTENNA/FIELD/OBSERVATION subtables are copied; spw_tables: the
    SPECTRAL_WINDOW subtables of all SPWs 0..n-1 in order; ms_name: MSName keyword.
    """
    from .caltable import Solutions, write_caltable

    nspw, nant, npol = sol.delay_ns.shape
    sols = Solutions(spw_ids=sol.spw_ids, times=sol.times,
                     param=sol.delay_ns.reshape(nspw, nant, 1, npol).astype(np.float32),
                     paramerr=np.zeros((nspw, nant, 1, npol), np.float32),
                     snr=np.zeros((nspw, nant, 1, npol), np.float32),
                     flag=sol.flag.reshape(nspw, nant, 1, npol))
    write_caltable(path, sols, ms_template, spw_tables, "K Jones", ms_name)
    _collapse_spw_subtable(os.path.join(path, "SPECTRAL_WINDOW"), sol.spw_ids)
    return path


# ----------------------------------------------------------------------------------------------
# Measurement-set input
# ----------------------------------------------------------------------------------------------

def read_spw_from_ms(ms: str, spw_id: int, refant: int, uvrange: str,
                     model_fn: Optional[ModelFn] = None) -> SpwVisibilities:
    """Read the first integration of a single-SPW MS for the delay solve.

    DATA is read for the refant baselines only. FLAG, SIGMA, TIME_CENTROID and the model of all
    selected rows of the integration give has_unflagged_data and solution_time
    (integration_summary). The model comes from `model_fn` or, if None, from MODEL_DATA.
    """
    from casacore.tables import table

    s = table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False)
    freqs = s.getcol("CHAN_FREQ")[0]
    ref_freq = float(s.getcol("REF_FREQUENCY")[0])
    s.close()

    t = table(ms, ack=False)
    try:
        time = t.getcol("TIME")
        first_rows = np.flatnonzero(time == time.min())
        first = t.selectrows(first_rows)
        cols = {c: first.getcol(c) for c in ("ANTENNA1", "ANTENNA2", "UVW", "FLAG", "FLAG_ROW",
                                             "SIGMA", "TIME", "TIME_CENTROID")}
        sel = np.flatnonzero(uvrange_mask(cols["UVW"], ref_freq, uvrange))
        if model_fn is None:
            model = first.getcol("MODEL_DATA")
        else:
            model = model_fn(spw_id, cols["UVW"], freqs, cols["TIME"])
        first.close()
        a1, a2 = cols["ANTENNA1"], cols["ANTENNA2"]
        ref_idx = np.flatnonzero((a1 != a2) & ((a1 == refant) | (a2 == refant)))
        ref = t.selectrows(first_rows[ref_idx])
        data = ref.getcol("DATA")
        ref.close()
    finally:
        t.close()
    has_data, solution_time = integration_summary(
        cols["TIME"][sel], cols["TIME_CENTROID"][sel], cols["FLAG"][sel], cols["FLAG_ROW"][sel],
        cols["SIGMA"][sel], model[sel])
    sub = {c: v[ref_idx] for c, v in cols.items()}
    return SpwVisibilities(spw_id=spw_id, freqs=freqs, data=data, model=model[ref_idx],
                           flag=sub["FLAG"], antenna1=sub["ANTENNA1"], antenna2=sub["ANTENNA2"],
                           uvw=sub["UVW"], time=sub["TIME"], sigma=sub["SIGMA"],
                           flag_row=sub["FLAG_ROW"], ref_freq=ref_freq,
                           time_centroid=sub["TIME_CENTROID"], has_unflagged_data=has_data,
                           solution_time=solution_time)


def read_spws_from_ms(ms_by_spw: Mapping[int, str], refant: int, uvrange: str,
                      model_fn: Optional[ModelFn] = None, n_threads: int = 8
                      ) -> List[SpwVisibilities]:
    """read_spw_from_ms for several SPWs (one single-SPW MS each), in threads."""
    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as ex:
        futures = [ex.submit(read_spw_from_ms, ms, spw, refant, uvrange, model_fn)
                   for spw, ms in sorted(ms_by_spw.items())]
        return [f.result() for f in futures]


# ----------------------------------------------------------------------------------------------
# Pipeline step
# ----------------------------------------------------------------------------------------------

@dataclass
class DelaySettings:
    """Production gaincal K parameters for a run."""
    refant: int
    uvrange: str
    spw_ids: List[int]


def parse_spw_selection(selection: str, n_spw: int) -> List[int]:
    """CASA spw string as produced by determine_spw_selection ('5~14', '5,6,8' or '' = all)."""
    if not selection.strip():
        return list(range(n_spw))
    ids: List[int] = []
    for term in selection.split(","):
        lo, _, hi = term.strip().partition("~")
        ids.extend(range(int(lo), int(hi or lo) + 1))
    return ids


def production_settings(context: Dict) -> DelaySettings:
    """refant, uvrange and SPW selection exactly as delay_calibration.run_delay_calibration."""
    from . import production

    config = production.module("pipeline_config")
    utils = production.module("pipeline_utils")
    delaycal = production.module("delay_calibration")
    n_spw = len(context.get("obs_info", {}).get("unique_freqs_detected") or [])
    selection = delaycal.determine_spw_selection(context.get("concat_ms"), context)
    return DelaySettings(refant=int(config.CAL_REFANT),
                         uvrange=utils.determine_calibration_uv_range(context),
                         spw_ids=parse_spw_selection(selection, n_spw))


def run_delay_diagnostic(spws: Sequence[SpwVisibilities], refant: int, uvrange: str,
                         out_table: str, *, nant: int, ms_template: str,
                         spw_tables: Sequence[str], ms_name: str,
                         context: Optional[Dict] = None,
                         reference_table: Optional[str] = None) -> DelaySolution:
    """Solve, write `out_table` and, with a pipeline context, run production's delay QA.

    The QA (qa.analyze_and_plot_delays) writes QA_plot_delays_<time_identifier>.png/.csv to
    context['qa_dir'] and logs the per-antenna and SNAP2 board verdicts.
    """
    sol = solve_delays(spws, nant, refant, uvrange)
    n_flag = int(sol.flag.sum())
    log.info("Delay solve: %d SPWs %s, refant %d, %d/%d antenna-pol solutions flagged.",
             sol.spw_ids.size, sol.spw_ids.tolist(), refant, n_flag, sol.flag.size)
    if os.path.exists(out_table):
        shutil.rmtree(out_table)
    write_delay_table(out_table, sol, ms_template, spw_tables, ms_name)
    if context is not None:
        from . import production

        qa = production.module("qa")
        if not qa.analyze_and_plot_delays(context, out_table, reference_table):
            log.warning("Delay QA analysis reported issues or failed to complete.")
    return sol


def run_delay_step(context: Dict, spws: Sequence[SpwVisibilities], *, nant: int,
                   ms_template: str, spw_tables: Sequence[str], ms_name: str
                   ) -> Optional[DelaySolution]:
    """Pipeline step 4 (delay_calibration.run_delay_calibration): non-critical, never raises.

    `spws` must hold the SPWs of production_settings(context).spw_ids. Writes
    <tables_dir>/diagnostic_<obs_date>_<lst_hour>.K and records it in
    context['calibration_tables']['delay'].
    """
    from . import production

    config = production.module("pipeline_config")
    obs = context["obs_info"]
    out_table = os.path.join(context["tables_dir"],
                             f"diagnostic_{obs['obs_date']}_{obs['lst_hour']}.K")
    try:
        settings = production_settings(context)
        wanted = set(settings.spw_ids)
        use = [s for s in spws if s.spw_id in wanted]
        missing = sorted(wanted - {s.spw_id for s in use})
        if missing:
            log.warning("Delay solve: SPWs %s selected but not provided.", missing)
        log.info("Delay solve (gaintype=K): refant %d, uvrange %s, SPWs %s, first integration.",
                 settings.refant, settings.uvrange, sorted(wanted))
        reference = config.get_reference_table_path("delay", obs["lst_hour"])
        sol = run_delay_diagnostic(use, settings.refant, settings.uvrange, out_table, nant=nant,
                                   ms_template=ms_template, spw_tables=spw_tables,
                                   ms_name=ms_name, context=context, reference_table=reference)
        context.setdefault("calibration_tables", {})["delay"] = out_table
        return sol
    except Exception:
        log.exception("Delay calibration step failed but is non-critical. Continuing pipeline.")
        if os.path.exists(out_table):
            shutil.rmtree(out_table, ignore_errors=True)
        return None
