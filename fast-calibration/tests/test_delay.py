"""Tests of the gaincal K replica (ovro_fastcal.delay) on synthetic visibilities."""
from __future__ import annotations

import os

import numpy as np
import pytest

from ovro_fastcal import delay, selection

NANT = 12
REFANT = 5
NCHAN = 192
FREQS = 59.3e6 + 23925.78125 * np.arange(NCHAN)


def _baselines(nant: int = NANT):
    a1, a2 = np.triu_indices(nant)
    return a1.astype(np.int32), a2.astype(np.int32)


def _spw(tau_ns: np.ndarray, spw_id: int = 0, times=(100.0,), noise: float = 0.0, seed: int = 1
         ) -> delay.SpwVisibilities:
    """Rows (all baselines incl. autos) of `times`; gains exp(2 pi i f tau), random-phase model."""
    rng = np.random.default_rng(seed)
    a1, a2 = _baselines()
    nbl = a1.size
    a1 = np.tile(a1, len(times))
    a2 = np.tile(a2, len(times))
    time = np.repeat(np.asarray(times, float), nbl)
    nrow = a1.size
    g = np.exp(2j * np.pi * FREQS[None, :] * tau_ns[:, None] * 1e-9)                  # (nant, nchan)
    model = 50.0 * np.exp(2j * np.pi * rng.uniform(size=(nrow, NCHAN)))
    vis = g[a1] * np.conj(g[a2]) * model
    vis = vis + noise * (rng.normal(size=vis.shape) + 1j * rng.normal(size=vis.shape))
    data = np.zeros((nrow, NCHAN, 4), np.complex64)
    data[:, :, 0] = vis
    data[:, :, 3] = vis
    data[:, :, 1] = data[:, :, 2] = 1e-3
    uvw = rng.normal(scale=200.0, size=(nrow, 3))
    return delay.SpwVisibilities(spw_id=spw_id, freqs=FREQS, data=data,
                                 model=model.astype(np.complex64),
                                 flag=np.zeros(data.shape, bool), antenna1=a1, antenna2=a2,
                                 uvw=uvw, time=time, sigma=np.ones((nrow, 4), np.float32))


def _taus(seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-400.0, 400.0, NANT)


def test_parse_uvrange_union_and_units():
    assert selection.parse_uvrange(">5lambda,<350lambda") == [(5.0, np.inf, True), (-np.inf, 350.0, True)]
    assert selection.parse_uvrange("0.1~2km") == [(100.0, 2000.0, False)]
    assert selection.parse_uvrange("") == []
    with pytest.raises(ValueError):
        selection.parse_uvrange("<5parsec")


def test_uvrange_mask_production_range_selects_all_rows():
    uvw = np.random.default_rng(0).normal(scale=1500.0, size=(500, 3))
    assert delay.uvrange_mask(uvw, 60e6, ">5lambda,<350lambda").all()
    sel = delay.uvrange_mask(uvw, 60e6, "5~350lambda")
    lam = np.hypot(uvw[:, 0], uvw[:, 1]) * 60e6 / delay.C_LIGHT
    np.testing.assert_array_equal(sel, (lam >= 5) & (lam <= 350))


def test_delays_relative_to_refant():
    taus = _taus()
    sol = delay.solve_delays([_spw(taus)], NANT, REFANT, ">5lambda,<350lambda")
    expect = taus - taus[REFANT]
    assert sol.delay_ns.shape == (1, NANT, 2)
    assert not sol.flag.any()
    np.testing.assert_allclose(sol.delay_ns[0, :, 0], expect, atol=2.0)
    np.testing.assert_allclose(sol.delay_ns[0, :, 1], expect, atol=2.0)
    assert sol.delay_ns[0, REFANT].tolist() == [0.0, 0.0]


def test_fft_peak_matches_casa_formula():
    df = FREQS[1] - FREQS[0]
    x = np.exp(2j * np.pi * np.arange(NCHAN) * df * 123.4e-9).astype(np.complex64)
    d, ok = delay.fft_delays(x[None, :], df)
    npad = NCHAN * delay.PAD_FACTOR
    pad = np.zeros(npad, np.complex64)
    pad[NCHAN * 7 // 2:NCHAN * 7 // 2 + NCHAN] = x
    amp = np.abs(np.fft.fftshift(np.fft.fft(pad))).astype(np.float32)
    ipk = int(np.argmax(amp[1:-1])) + 1
    fpk = ipk + 0.5 - (amp[ipk + 1] - amp[ipk]) / (amp[ipk - 1] - 2 * amp[ipk] + amp[ipk + 1])
    assert ok[0]
    assert d[0] == pytest.approx((fpk - npad // 2) / npad / df * 1e9, abs=1e-3)


def test_flags_zero_and_flag_unsolved_antennas():
    taus = _taus()
    spw = _spw(taus)
    dead = 2
    rows = (spw.antenna1 == dead) | (spw.antenna2 == dead)
    spw.flag[rows] = True
    sol = delay.solve_delays([spw], NANT, REFANT, "")
    assert sol.flag[0, dead].all()
    assert (sol.delay_ns[0, dead] == 0).all()
    assert not sol.flag[0, REFANT].any()
    others = [a for a in range(NANT) if a != dead]
    assert not sol.flag[0, others].any()


def test_cross_hand_flags_flag_parallel_hands():
    """corrIndepFlags: channels flagged only in XY are excluded from XX/YY as well."""
    taus = _taus()
    ant = 7
    clean = delay.solve_delays([_spw(taus)], NANT, REFANT, "")
    spw = _spw(taus)
    row = np.flatnonzero((spw.antenna1 == ant) & (spw.antenna2 == REFANT)
                         | (spw.antenna1 == REFANT) & (spw.antenna2 == ant))
    spw.data[row, :NCHAN // 2, 0] = 1e6
    spw.flag[row, :NCHAN // 2, 1] = True
    sol = delay.solve_delays([spw], NANT, REFANT, "")
    assert not sol.flag[0, ant].any()
    assert abs(sol.delay_ns[0, ant, 0] - clean.delay_ns[0, ant, 0]) < 5.0


def test_only_first_integration_is_used():
    taus = _taus()
    two = _spw(taus, times=(100.0, 110.0))
    later = two.time == 110.0
    two.data[later] = 0
    sol = delay.solve_delays([two], NANT, REFANT, "")
    assert sol.times[0] == 100.0
    assert not sol.flag.any()


def test_solution_time_follows_casa_time_centroid_rule():
    """aggregateTimeCentroid: TIME_CENTROID, but TIME for rows with > half the channels flagged."""
    taus = _taus()
    spw = _spw(taus)
    spw.time_centroid = spw.time + 5.0
    assert delay.solve_delays([spw], NANT, REFANT, "").times[0] == pytest.approx(105.0)
    spw.flag[:, :NCHAN // 2 + 1, :] = True
    assert delay.solve_delays([spw], NANT, REFANT, "").times[0] == pytest.approx(100.0)


def test_fully_flagged_spw_has_no_rows():
    taus = _taus()
    good, bad = _spw(taus, spw_id=5), _spw(taus, spw_id=6)
    bad.flag[:] = True
    sol = delay.solve_delays([bad, good], NANT, REFANT, "")
    assert sol.spw_ids.tolist() == [5]


def test_noisy_delays_within_resolution():
    taus = _taus()
    sol = delay.solve_delays([_spw(taus, noise=25.0)], NANT, REFANT, "")
    resolution_ns = 1e9 / (NCHAN * (FREQS[1] - FREQS[0]))
    err = sol.delay_ns[0, :, 0] - (taus - taus[REFANT])
    assert np.abs(err).max() < 0.2 * resolution_ns


def test_parse_spw_selection():
    assert delay.parse_spw_selection("5~9", 16) == [5, 6, 7, 8, 9]
    assert delay.parse_spw_selection("5,6,8", 16) == [5, 6, 8]
    assert delay.parse_spw_selection("", 3) == [0, 1, 2]


def _make_ms(path: str, nspw: int) -> None:
    from casacore.tables import default_ms, default_ms_subtable, table

    default_ms(path).close()
    spw = table(os.path.join(path, "SPECTRAL_WINDOW"), readonly=False, ack=False)
    spw.addrows(nspw)
    for i in range(nspw):
        f = FREQS + 4.59375e6 * i
        spw.putcell("CHAN_FREQ", i, f)
        for col in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
            spw.putcell(col, i, np.full(NCHAN, 23925.78125))
        spw.putcell("NUM_CHAN", i, NCHAN)
        spw.putcell("REF_FREQUENCY", i, f[0])
        spw.putcell("TOTAL_BANDWIDTH", i, 4.59375e6)
    spw.close()
    for sub, n in (("ANTENNA", NANT), ("FIELD", 1), ("OBSERVATION", 1)):
        t = table(os.path.join(path, sub), readonly=False, ack=False)
        t.addrows(n)
        t.close()
    default_ms_subtable("HISTORY", os.path.join(path, "HISTORY")).close()


def test_write_delay_table_schema(tmp_path):
    tables = pytest.importorskip("casacore.tables")
    ms = str(tmp_path / "t.ms")
    _make_ms(ms, 3)
    taus = _taus()
    sol = delay.solve_delays([_spw(taus, spw_id=1), _spw(taus, spw_id=2)], NANT, REFANT, "")
    out = str(tmp_path / "d.K")
    spw_tables = []
    for i in range(3):
        sub = str(tmp_path / f"spw{i}")
        t = tables.table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False)
        t.selectrows([i]).copy(sub, deep=True).close()
        t.close()
        spw_tables.append(sub)
    delay.write_delay_table(out, sol, ms, spw_tables, "t.ms")
    t = tables.table(out, ack=False)
    assert t.nrows() == 2 * NANT
    assert t.getkeyword("VisCal") == "K Jones"
    assert t.getcol("FPARAM").shape == (2 * NANT, 1, 2)
    np.testing.assert_array_equal(t.getcol("ANTENNA2"), -1)
    assert not t.getcol("PARAMERR").any() and not t.getcol("SNR").any()
    t.close()
    s = tables.table(os.path.join(out, "SPECTRAL_WINDOW"), ack=False)
    assert s.getcol("NUM_CHAN").tolist() == [1, 1, 1]
    assert s.getcol("FLAG_ROW").tolist() == [True, False, False]
    f1 = FREQS + 4.59375e6
    assert s.getcell("CHAN_FREQ", 1)[0] == pytest.approx(f1.mean(), abs=1e-6)
    assert s.getcell("RESOLUTION", 1)[0] == pytest.approx(f1.mean(), abs=1e-6)
    assert s.getcell("CHAN_WIDTH", 0)[0] == pytest.approx(4.59375e6)
    s.close()
