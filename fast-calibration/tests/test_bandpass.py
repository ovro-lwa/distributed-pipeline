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
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=3)
    assert not sol["flag"].any()
    xyz = np.random.default_rng(0).normal(size=(g.shape[0], 3))
    cp, used = bandpass.apply_refant(sol["cparam"], sol["flag"], xyz, refant=3)
    assert used == 3
    ref = g[3] / np.abs(g[3])
    # CASA stops after ~6 small chi2 decrements, so high-SNR solutions agree to ~1e-2, not to the noise
    np.testing.assert_allclose(cp, g / ref[None], atol=2e-2)
    np.testing.assert_allclose(np.angle(cp[3]), 0.0, atol=1e-6)


def test_errors_and_snr_consistent():
    g, V, M, W, a1, a2 = _synthetic(noise=0.05)
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=0)
    ok = ~sol["flag"]
    np.testing.assert_allclose(sol["snr"][ok], np.abs(sol["cparam"][ok]) / sol["paramerr"][ok], rtol=1e-5)
    assert (sol["paramerr"][ok] > 0).all()


def test_flagged_antenna_gets_unit_gain_and_flag():
    g, V, M, W, a1, a2 = _synthetic(flagged_ant=5)
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=0)
    assert sol["flag"][5].all()
    np.testing.assert_allclose(sol["cparam"][5], 1.0)
    assert not sol["flag"][np.arange(g.shape[0]) != 5].any()


def test_snr_threshold_flags_noisy_solutions():
    g, V, M, W, a1, a2 = _synthetic(noise=50.0)
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=0, minsnr=3.0)
    assert np.all(sol["snr"][~sol["flag"]] > 3.0)
    assert sol["flag"].any()


def test_refant_fallback_when_refant_flagged():
    g, V, M, W, a1, a2 = _synthetic(flagged_ant=2)
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=2)
    xyz = np.zeros((g.shape[0], 3))
    xyz[:, 0] = np.arange(g.shape[0])
    _, used = bandpass.apply_refant(sol["cparam"], sol["flag"], xyz, refant=2)
    assert used in (1, 3)


@pytest.mark.parametrize("nbl_keep", [3])
def test_minblperant(nbl_keep):
    g, V, M, W, a1, a2 = _synthetic(nant=8)
    # antenna 7 keeps only nbl_keep baselines (< minblperant=4)
    sel = (a1 == 7) | (a2 == 7)
    drop = np.where(sel)[0][nbl_keep:]
    W[drop] = 0
    sol = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=8, refant=0, minblperant=4)
    assert sol["flag"][7].all()


def test_integrations_are_summed_not_averaged():
    """Two integrations with different model phases: solving them jointly recovers the gains."""
    g, V1, M1, W, a1, a2 = _synthetic(seed=4, noise=0.001)
    rng = np.random.default_rng(9)
    M2 = (M1 * np.exp(1j * rng.uniform(-3, 3, M1.shape[:2]))[:, :, None]).astype(np.complex64)
    V2 = (g[a1] * M2 * np.conj(g[a2])).astype(np.complex64)
    V = np.concatenate([V1, V2])
    M = np.concatenate([M1, M2])
    sol = bandpass.solve_spw(V, M, np.concatenate([W, W]), np.r_[a1, a1], np.r_[a2, a2],
                             chunk=np.r_[np.zeros(a1.size, int), np.ones(a1.size, int)], nant=g.shape[0], refant=0)
    cp, _ = bandpass.apply_refant(sol["cparam"], sol["flag"], np.zeros((g.shape[0], 3)), 0)
    ref = g[0] / np.abs(g[0])
    np.testing.assert_allclose(cp, g / ref[None], atol=2e-2)


def test_errors_do_not_average_down_for_identical_integrations():
    """CASA behaviour: duplicating an integration leaves PARAMERR unchanged (coherent chi2)."""
    g, V, M, W, a1, a2 = _synthetic(noise=0.05)
    one = bandpass.solve_spw(V, M, W, a1, a2, chunk=np.zeros(a1.size, int), nant=g.shape[0], refant=0)
    two = bandpass.solve_spw(np.concatenate([V, V]), np.concatenate([M, M]), np.concatenate([W, W]),
                             np.r_[a1, a1], np.r_[a2, a2], chunk=np.r_[np.zeros(a1.size, int), np.ones(a1.size, int)],
                             nant=g.shape[0], refant=0)
    ok = ~one["flag"] & ~two["flag"]
    # equal up to the nDOF term 2(n - npar) vs 2(2n - npar), 2 % for this small array
    np.testing.assert_allclose(two["paramerr"][ok], one["paramerr"][ok], rtol=3e-2)
