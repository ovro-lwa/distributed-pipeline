import numpy as np

from ovro_fastcal import selection


def test_production_uvrange_is_a_union_selecting_everything():
    uvw = np.array([[0.1, 0.0, 0.0], [50.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])
    assert selection.select_rows(uvw, 50e6, ">5lambda,<350lambda").all()


def test_tilde_range_in_wavelengths_uses_ref_freq():
    lam = selection.C_LIGHT / 50e6
    uvw = np.array([[2 * lam, 0, 0], [100 * lam, 0, 0], [400 * lam, 0, 0]])
    np.testing.assert_array_equal(selection.select_rows(uvw, 50e6, "5~350lambda"), [False, True, False])


def test_units():
    assert selection.parse_uvrange("1~2klambda") == [(1e3, 2e3, True)]
    assert selection.parse_uvrange(">0.5km") == [(500.0, np.inf, False)]
    assert selection.parse_uvrange("<5lambda") == [(-np.inf, 5.0, True)]

