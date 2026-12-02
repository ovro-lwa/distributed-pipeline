import numpy as np

from ovro_fastcal import applycal


def test_calibrate_divides_by_gain_products_and_flags():
    rng = np.random.default_rng(0)
    nant, nchan = 3, 4
    J = (rng.uniform(0.5, 2, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-3, 3, (nant, nchan, 2)))).astype(np.complex64)
    bad = np.zeros((nant, nchan, 2), bool)
    bad[2, 1, 0] = True
    a1, a2 = np.array([0, 0, 1]), np.array([1, 2, 2])
    true = (rng.normal(size=(3, nchan, 4)) + 1j * rng.normal(size=(3, nchan, 4))).astype(np.complex64)
    data = true.copy()
    for k, (p, q) in enumerate(applycal.CORRELATIONS):
        data[:, :, k] *= J[a1, :, p] * np.conj(J[a2, :, q])
    flag = np.zeros(data.shape, bool)
    applycal.calibrate(data, flag, a1, a2, J, bad)
    np.testing.assert_allclose(data, true, rtol=1e-5, atol=1e-6)
    # antenna 2, pol X, channel 1: XX and XY of baselines (0,2),(1,2) need J[2,X] only as second antenna for XX/YX
    assert flag[1, 1, 0] and flag[1, 1, 2] and not flag[1, 1, 1] and not flag[1, 1, 3]
    assert flag.sum() == 4


def test_linear_interpolation_fills_flagged_channels():
    cp = np.ones((1, 3, 2), np.complex64) * np.array([1, 5, 3])[None, :, None]
    fl = np.zeros((1, 3, 2), bool)
    fl[0, 1, :] = True
    f = np.array([1.0, 2.0, 3.0])
    J, bad = applycal.jones_at(cp, fl, f, f)
    np.testing.assert_allclose(np.abs(J[0, :, 0]), [1, 2, 3], rtol=1e-6)
    assert not bad.any()


def test_fully_flagged_antenna_pol_flags_data():
    cp = np.ones((2, 3, 2), np.complex64)
    fl = np.zeros((2, 3, 2), bool)
    fl[1, :, 1] = True
    f = np.array([1.0, 2.0, 3.0])
    _, bad = applycal.jones_at(cp, fl, f, f)
    assert bad[1, :, 1].all() and bad.sum() == 3


def _subband(rng, nant=4, nchan=5, nint=2):
    from ovro_fastcal.data import SubbandData
    a1, a2 = np.triu_indices(nant)
    a1, a2 = np.tile(a1, nint).astype(np.int32), np.tile(a2, nint).astype(np.int32)
    nrow = a1.size
    vis = (rng.normal(size=(nrow, nchan, 4)) + 1j * rng.normal(size=(nrow, nchan, 4))).astype(np.complex64)
    return SubbandData(vis=vis, flag=np.zeros(vis.shape, bool), weight=np.ones((nrow, 4), np.float32),
                       uvw=rng.normal(size=(nrow, 3)), antenna1=a1, antenna2=a2,
                       time=np.repeat(np.arange(nint, dtype=float), nrow // nint),
                       freqs=np.linspace(50e6, 51e6, nchan), phase_centre=(0.1, 0.2), spw_id=3, name="sb.ms")


def _flag_table(path, shape):
    from casacore.tables import makearrcoldesc, maketabdesc, table
    t = table(str(path), maketabdesc([makearrcoldesc("FLAG", False, ndim=2)]), nrow=shape[0], ack=False)
    t.putcol("FLAG", np.zeros(shape, bool))
    t.close()


def test_apply_to_subband_data_in_place_matches_calibrate(tmp_path):
    from ovro_fastcal.data import SubbandData
    pytest = __import__("pytest")
    pytest.importorskip("casacore")
    pytest.importorskip("numba")
    rng = np.random.default_rng(1)
    sb = _subband(rng)
    nant, nchan = 4, sb.freqs.size
    J = (rng.uniform(0.5, 2, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-3, 3, (nant, nchan, 2)))).astype(np.complex64)
    bad = np.zeros((nant, nchan, 2), bool)
    bad[1, :, 1] = True
    d = sb.save(str(tmp_path / "sb_data"))
    ms = tmp_path / "sb.ms"
    _flag_table(ms, sb.flag.shape)
    want_v, want_f = sb.vis.copy(), sb.flag.copy()
    applycal.calibrate(want_v, want_f, sb.antenna1, sb.antenna2, J, bad)
    n = applycal.apply_to_subband_data(d, str(ms), J, bad)
    got = SubbandData.load(d)
    np.testing.assert_allclose(got.vis, want_v, rtol=2e-6)
    np.testing.assert_array_equal(got.flag, want_f)
    assert got.calibrated and got.extra["ms"] == str(ms)
    assert n == int(want_f.sum()) > 0
    from casacore.tables import table
    t = table(str(ms), ack=False)
    np.testing.assert_array_equal(t.getcol("FLAG"), want_f)
    t.close()
    with pytest.raises(RuntimeError):
        applycal.apply_to_subband_data(d, str(ms), J, bad)
