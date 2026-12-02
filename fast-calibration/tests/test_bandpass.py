import numpy as np
import pytest

from ovro_fastcal import bandpass


def _synthetic(nant=24, nchan=6, noise=0.01, seed=1, flagged_ant=None):
    rng = np.random.default_rng(seed)
    a1, a2 = np.triu_indices(nant, 1)
    g = (rng.uniform(0.5, 1.5, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (nant, nchan, 2))))
    M = (rng.normal(size=(a1.size, nchan, 1)) + 1j * rng.normal(size=(a1.size, nchan, 1))) * np.ones((1, 1, 2))
    V = g[a1] * M * np.conj(g[a2])
    V += noise * (rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape))
    W = np.full(V.shape, 6.0, np.float32)
    if flagged_ant is not None:
        W[(a1 == flagged_ant) | (a2 == flagged_ant)] = 0
    return g.astype(np.complex64), V.astype(np.complex64), M.astype(np.complex64), W, a1, a2


def test_recovers_gains_up_to_refant_phase():
    g, V, M, W, a1, a2 = _synthetic()
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=g.shape[0], refant=3)
    assert not sol["flag"].any()
    xyz = np.random.default_rng(0).normal(size=(g.shape[0], 3))
    (cp,), _, (used,) = bandpass.apply_refant([sol["cparam"]], [sol["flag"]], xyz, refant=3)
    assert used == 3
    ref = g[3] / np.abs(g[3])
    # CASA stops after ~6 small chi2 decrements, so high-SNR solutions agree to ~1e-2, not to the noise
    np.testing.assert_allclose(cp, g / ref[None], atol=2e-2)
    np.testing.assert_allclose(np.angle(cp[3]), 0.0, atol=1e-6)


def test_errors_and_snr_consistent():
    g, V, M, W, a1, a2 = _synthetic(noise=0.05)
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=g.shape[0], refant=0)
    ok = ~sol["flag"]
    np.testing.assert_allclose(sol["snr"][ok], np.abs(sol["cparam"][ok]) / sol["paramerr"][ok], rtol=1e-5)
    assert (sol["paramerr"][ok] > 0).all()


def test_flagged_antenna_gets_unit_gain_and_flag():
    g, V, M, W, a1, a2 = _synthetic(flagged_ant=5)
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=g.shape[0], refant=0)
    assert sol["flag"][5].all()
    np.testing.assert_allclose(sol["cparam"][5], 1.0)
    assert not sol["flag"][np.arange(g.shape[0]) != 5].any()


def test_snr_threshold_flags_noisy_solutions():
    g, V, M, W, a1, a2 = _synthetic(noise=50.0)
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=g.shape[0], refant=0, minsnr=3.0)
    assert np.all(sol["snr"][~sol["flag"]] > 3.0)
    assert sol["flag"].any()


def test_refant_fallback_when_refant_flagged():
    g, V, M, W, a1, a2 = _synthetic(flagged_ant=2)
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=g.shape[0], refant=2)
    xyz = np.zeros((g.shape[0], 3))
    xyz[:, 0] = np.arange(g.shape[0])
    _, _, (used,) = bandpass.apply_refant([sol["cparam"]], [sol["flag"]], xyz, refant=2)
    assert used in (1, 3)


@pytest.mark.parametrize("nbl_keep", [3])
def test_minblperant(nbl_keep):
    g, V, M, W, a1, a2 = _synthetic(nant=8)
    # antenna 7 keeps only nbl_keep baselines (< minblperant=4)
    sel = (a1 == 7) | (a2 == 7)
    drop = np.where(sel)[0][nbl_keep:]
    W[drop] = 0
    sol = bandpass.solve_spw(V, M, W, a1, a2, nant=8, refant=0, minblperant=4)
    assert sol["flag"][7].all()


def _refant_case(nant=6, nchan=4):
    rng = np.random.default_rng(2)
    g = (rng.uniform(0.5, 1.5, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-3, 3, (nant, nchan, 2)))).astype(np.complex64)
    xyz = np.zeros((nant, 3))
    xyz[:, 0] = np.arange(nant)          # antenna k at distance |k - refant|
    return g, xyz


def test_refant_flagged_in_some_channels_is_still_used():
    g, xyz = _refant_case()
    flag = np.zeros(g.shape, bool)
    flag[2, 1] = True                    # refant 2 flagged in channel 1 only
    (cp,), (fl,), (used,) = bandpass.apply_refant([g], [flag], xyz, refant=2)
    assert used == 2
    ph = np.angle(cp[2])
    np.testing.assert_allclose(np.delete(ph, 1, axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(cp[:, 1], g[:, 1], rtol=1e-6)     # flagged refant channel: divisor 1
    np.testing.assert_array_equal(fl, flag)


def test_refant_flagged_in_whole_spw_uses_nearest_and_keeps_it_next():
    g, xyz = _refant_case()
    f0 = np.zeros(g.shape, bool)
    f0[2] = True                         # refant flagged in SPW 0: nearest is 1 (distance 1, before 3)
    f1 = np.zeros(g.shape, bool)         # SPW 1: refant available again -> used (first priority)
    f2 = np.zeros(g.shape, bool)
    f2[2] = True
    f2[1, :, 0] = True                   # SPW 2: refant and antenna 1 (pol 0) unusable -> 3
    cps, fls, used = bandpass.apply_refant([g, g, g], [f0, f1, f2], xyz, refant=2)
    assert used == [1, 2, 3]
    np.testing.assert_allclose(np.angle(cps[0][1]), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.angle(cps[2][3]), 0.0, atol=1e-6)


def test_last_used_alternate_is_second_priority():
    g, xyz = _refant_case()
    f0 = np.zeros(g.shape, bool)
    f0[2] = True
    f0[1] = True                         # SPW 0: 2 and 1 flagged -> 3 (next nearest)
    f1 = np.zeros(g.shape, bool)
    f1[2] = True                         # SPW 1: 1 is nearer, but the last used alternate (3) comes first
    _, _, used = bandpass.apply_refant([g, g], [f0, f1], xyz, refant=2)
    assert used == [3, 3]


def test_no_refant_candidate_flags_whole_spw():
    g, xyz = _refant_case()
    f0 = np.ones(g.shape, bool)
    f1 = np.zeros(g.shape, bool)
    cps, fls, used = bandpass.apply_refant([g, g], [f0, f1], xyz, refant=2)
    assert used == [None, 2]
    assert fls[0].all() and not fls[1].any()
    np.testing.assert_array_equal(cps[0], g)


def test_second_pol_without_solutions_is_ignored_for_the_choice():
    g, xyz = _refant_case()
    flag = np.zeros(g.shape, bool)
    flag[:, :, 1] = True                 # no pol-1 solutions at all in this SPW
    _, _, (used,) = bandpass.apply_refant([g], [flag], xyz, refant=2)
    assert used == 2
