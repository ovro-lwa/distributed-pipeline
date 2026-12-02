import numpy as np
import pytest

from ovro_fastcal import solvedata


def _two_integrations(nant=12, nchan=5, noise=0.0, seed=4):
    """MS-like columns of two integrations (cross + auto rows) with different model phases."""
    rng = np.random.default_rng(seed)
    i1, i2 = np.triu_indices(nant)
    g = (rng.uniform(0.5, 1.5, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-3, 3, (nant, nchan, 2))))
    data, mdl, a1, a2, t = [], [], [], [], []
    for k in range(2):
        M = rng.uniform(1, 3, (i1.size, nchan)) * np.exp(1j * rng.uniform(-3, 3, (i1.size, nchan)))
        V = np.zeros((i1.size, nchan, 4), np.complex128)
        V[:, :, 0] = g[i1, :, 0] * M * np.conj(g[i2, :, 0])
        V[:, :, 3] = g[i1, :, 1] * M * np.conj(g[i2, :, 1])
        V += noise * (rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape))
        data.append(V)
        mdl.append(M)
        a1.append(i1)
        a2.append(i2)
        t.append(np.full(i1.size, 100.0 + 10 * k))
    cols = {"data": np.concatenate(data).astype(np.complex64), "model": np.concatenate(mdl).astype(np.complex64),
            "a1": np.concatenate(a1), "a2": np.concatenate(a2), "time": np.concatenate(t)}
    n = cols["a1"].size
    cols["flag"] = np.zeros((n, nchan, 4), bool)
    cols["weight"] = np.ones((n, 4), np.float32)
    cols["time_centroid"] = cols["time"] + 5.0
    return g, cols


def _average(cols, nant):
    return solvedata.average_spw(cols["data"], cols["model"], cols["flag"], cols["weight"], cols["a1"], cols["a2"],
                                 cols["time"], cols["time_centroid"], nant)


def test_model_divided_average_is_the_gain_product():
    g, cols = _two_integrations()
    nant = g.shape[0]
    sd = _average(cols, nant)
    assert sd["a1"].size == nant * (nant - 1) // 2 and (sd["a1"] != sd["a2"]).all()
    expect = g[sd["a1"]] * np.conj(g[sd["a2"]])
    np.testing.assert_allclose(sd["vis"], expect, rtol=2e-5)
    # summed weights: sum over the integrations of |M|^2
    rows = cols["a1"] != cols["a2"]
    m2 = (np.abs(cols["model"][rows]) ** 2).reshape(2, -1, cols["model"].shape[1]).sum(axis=0)
    np.testing.assert_allclose(sd["w"][:, :, 0], m2, rtol=1e-5)
    np.testing.assert_array_equal(sd["model"], 1)


def test_averaged_solve_recovers_gains_and_duplicate_integration_keeps_errors():
    from ovro_fastcal import bandpass
    g, cols = _two_integrations(noise=0.05)
    nant = g.shape[0]
    sd = _average(cols, nant)
    sol = bandpass.solve_spw(sd["vis"], sd["model"], sd["w"], sd["a1"], sd["a2"], nant, refant=0)
    (cp,), _, _ = bandpass.apply_refant([sol["cparam"]], [sol["flag"]], np.zeros((nant, 3)), 0)
    ref = g[0] / np.abs(g[0])
    np.testing.assert_allclose(cp, g / ref[None], atol=5e-2)
    # CASA: an integration counted twice doubles the averaged weights and chi2, not the number of weights,
    # so PARAMERR is unchanged
    dup = {k: np.concatenate([v, v]) for k, v in cols.items()}
    dup["time"] = np.concatenate([cols["time"], cols["time"] + 1.0])
    dup["time_centroid"] = dup["time"] + 5.0
    sd2 = _average(dup, nant)
    sol2 = bandpass.solve_spw(sd2["vis"], sd2["model"], sd2["w"], sd2["a1"], sd2["a2"], nant, refant=0)
    ok = ~sol["flag"] & ~sol2["flag"]
    np.testing.assert_allclose(sol2["paramerr"][ok], sol["paramerr"][ok], rtol=1e-3)


def test_flagged_samples_and_selection_drop_out_of_the_average():
    g, cols = _two_integrations()
    nant = g.shape[0]
    first = cols["time"] == cols["time"].min()
    cols["flag"][first, 2] = True                 # channel 2 of the first integration flagged everywhere
    cols["data"][first, 2] = 1e6                  # flagged data must not leak into the average
    sd = _average(cols, nant)
    expect = g[sd["a1"], 2] * np.conj(g[sd["a2"], 2])
    np.testing.assert_allclose(sd["vis"][:, 2], expect, rtol=2e-5)
    second = ~first & (cols["a1"] != cols["a2"])
    np.testing.assert_allclose(sd["w"][:, 2, 0], np.abs(cols["model"][second, 2]) ** 2, rtol=1e-5)


def test_constant_median_matches_channel_median():
    rng = np.random.default_rng(1)
    for nchan in (191, 192):
        flags = rng.random((50, nchan)) < rng.random((50, 1))
        w = rng.uniform(0.5, 2, 50).astype(np.float32)
        full = np.where(flags, np.float32(0), w[:, None]).astype(np.float32)
        np.testing.assert_array_equal(solvedata.constant_median(w, (~flags).sum(axis=1), nchan),
                                      solvedata.channel_median(np, full, axis=1))


def test_time_centroid_follows_the_averaging_rules():
    # two baselines, three integrations; times 0, 10, 20; centroids +5
    time = np.array([0.0, 0.0, 10.0, 10.0, 20.0, 20.0])
    tc = time + 5.0
    slot = np.array([[0, 1], [2, 3], [4, 5]])
    w = np.array([1.0, 0.0, 3.0, 0.0, 0.0, 0.0])
    flagged = np.array([False, False, False, False, True, False])
    out = solvedata.averaged_time_centroid(time, tc, flagged, w, slot)
    # baseline 0: rows 0 (w 1) and 1 (w 3); row 2 fully flagged after unflagged data: skipped
    assert out[0] == pytest.approx((5.0 * 1 + 15.0 * 3) / 4)
    # baseline 1: all row weights 0 -> the first row's TIME
    assert out[1] == pytest.approx(0.0)
    # fully flagged rows only: arithmetic mean of the centroids
    out = solvedata.averaged_time_centroid(time, tc, np.ones(6, bool), w, slot)
    assert out[0] == pytest.approx(15.0)


def test_solution_time_weights_rows_by_their_summed_weights():
    g, cols = _two_integrations()
    sd = _average(cols, g.shape[0])
    # equal |M|^2 statistics in both integrations would give the mean centroid; here: between the two
    assert 105.0 < sd["time"] < 115.0
