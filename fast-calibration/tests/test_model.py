import numpy as np

from ovro_fastcal import model


def _src(ra, dec, flux=100.0):
    f = np.linspace(40e6, 50e6, 11)
    return model.PointSource("S", ra, dec, f, np.full(f.size, flux), frame="TOPO")


def test_source_at_phase_centre_is_real_flux():
    uvw = np.random.default_rng(0).normal(scale=300, size=(50, 3))
    freqs = np.array([45e6, 46e6])
    vis = model.predict([_src(1.0, 0.5)], uvw, freqs, 1.0, 0.5)
    np.testing.assert_allclose(vis, 100.0, rtol=1e-6)


def test_phase_follows_geometric_delay():
    uvw = np.array([[100.0, 0.0, 0.0]])
    freqs = np.array([45e6])
    ra0, dec0 = 0.0, 0.0
    vis = model.predict([_src(0.01, 0.0)], uvw, freqs, ra0, dec0)
    l, m, n = model.lmn(0.01, 0.0, ra0, dec0)
    expect = 100.0 * np.exp(2j * np.pi * (100.0 * l) * 45e6 / model.C_LIGHT)
    np.testing.assert_allclose(vis[0, 0], expect, rtol=1e-5)


def test_spectrum_linear_interpolation_and_clamping():
    s = model.PointSource("S", 0, 0, np.array([1.0, 3.0]), np.array([10.0, 30.0]), frame="TOPO")
    np.testing.assert_allclose(model.sample_spectrum(s, np.array([0.0, 2.0, 5.0])), [10.0, 20.0, 30.0])


def test_prediction_in_row_blocks_equals_whole():
    rng = np.random.default_rng(1)
    uvw = rng.normal(scale=500, size=(1000, 3))
    freqs = np.linspace(40e6, 50e6, 7)
    srcs = [_src(0.05, 0.1), _src(-0.2, 0.3, flux=50.0)]
    whole = model.predict(srcs, uvw, freqs, 0.0, 0.2)
    blocks = np.concatenate([model.predict(srcs, uvw[i:i + 137], freqs, 0.0, 0.2) for i in range(0, 1000, 137)])
    np.testing.assert_array_equal(blocks, whole)
