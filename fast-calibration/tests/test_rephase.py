"""Unit tests of the chgcentre replica (rephase.py) and the direct preparation readers (synthetic data)."""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("numba")
from ovro_fastcal import data, rephase  # noqa: E402
from ovro_fastcal.cpu_kernels import rotate_visibilities, rotate_visibilities_parallel  # noqa: E402


def test_parse_ra_dec_match_sexagesimal_values():
    ra = rephase.parse_ra("22h58m57.136s")
    assert ra == pytest.approx((22 + 58 / 60 + 57.136 / 3600) * np.pi / 12, abs=1e-15)
    dec = rephase.parse_dec("37d05m26.374s")
    assert dec == pytest.approx((37 + 5 / 60 + 26.374 / 3600) * np.pi / 180, abs=1e-15)
    # aocommon: a leading '-' makes every field negative, also for '-00d..'
    assert rephase.parse_dec("-00d30m00.000s") == pytest.approx(-0.5 * np.pi / 180, abs=1e-16)
    assert rephase.parse_dec("-12d05m44.000s") == pytest.approx(-(12 + 5 / 60 + 44 / 3600) * np.pi / 180, abs=1e-15)
    with pytest.raises(ValueError):
        rephase.parse_ra("22:58:57.1")


def test_field_direction_wraps_ra_like_casacore():
    ra, dec = rephase.field_direction(6.0168143, 0.6473541)
    assert ra == pytest.approx(6.0168143 - 2 * np.pi, abs=1e-12)
    assert dec == pytest.approx(0.6473541, abs=1e-12)


def test_channel_wavelengths_long_double():
    f = np.array([18e6, 54742187.5, 82e6])
    lam = rephase.channel_wavelengths(f)
    np.testing.assert_allclose(lam, rephase.C_LIGHT / f, rtol=2e-16)


def _reference_rotation(vis, shift, lam):
    """chgcentre's rotateVisibilities written out in numpy (double products, single-precision result)."""
    phi = shift[:, None] / lam[None, :]
    s, c = np.sin(phi)[:, :, None], np.cos(phi)[:, :, None]
    re, im = vis.real.astype(np.float64), vis.imag.astype(np.float64)
    return (re * c - im * s).astype(np.float32) + 1j * (re * s + im * c).astype(np.float32)


def test_rotation_kernel_matches_reference_and_parallel():
    rng = np.random.default_rng(1)
    vis = (rng.normal(size=(50, 16, 4)) + 1j * rng.normal(size=(50, 16, 4))).astype(np.complex64)
    shift = rng.normal(scale=300.0, size=50)
    lam = rephase.channel_wavelengths(np.linspace(40e6, 45e6, 16))
    ref = _reference_rotation(vis, shift, lam)
    a, b = vis.copy(), vis.copy()
    rotate_visibilities(a, shift, lam)
    rotate_visibilities_parallel(b, shift, lam)
    np.testing.assert_allclose(a, ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(a, b)
    z = vis.copy()
    rotate_visibilities(z, np.zeros(50), lam)            # no shift: unchanged, bit for bit
    np.testing.assert_array_equal(z, vis)


def test_rotate_applies_w_difference():
    vis = np.ones((2, 3, 4), np.complex64)
    freqs = np.array([30e6, 40e6, 50e6])
    old = np.zeros((2, 3))
    new = np.array([[0, 0, 1.0], [0, 0, -2.5]])
    rephase.rotate(vis, new, old, freqs)
    expect = np.exp(-2j * np.pi * new[:, 2:3] * freqs[None] / rephase.C_LIGHT)
    np.testing.assert_allclose(vis[:, :, 0], expect, atol=1e-6)
    np.testing.assert_array_equal(vis[:, :, 0], vis[:, :, 3])


def test_uvw_with_measures_is_a_rotation_of_the_baselines():
    pytest.importorskip("casacore.measures")
    rng = np.random.default_rng(2)
    centre = np.array([-2409247.2, -4477889.6, 3839327.8])
    ants = centre + rng.normal(scale=500.0, size=(5, 3))
    a1, a2 = np.triu_indices(5)
    t = np.full(a1.size, 5.3e9)
    uvw = rephase.uvw_with_measures(ants, "OVRO-LWA", a1, a2, t, 6.0, 0.65, check_data=False)
    bl = ants[a1] - ants[a2]
    np.testing.assert_allclose(np.linalg.norm(uvw, axis=1), np.linalg.norm(bl, axis=1), rtol=1e-9, atol=1e-9)
    assert np.all(uvw[a1 == a2] == 0)
    rev = rephase.uvw_with_measures(ants, "OVRO-LWA", a2, a1, t, 6.0, 0.65, check_data=False)
    np.testing.assert_allclose(rev, -uvw, atol=1e-9)


def test_unknown_uvw_engine_rejected():
    with pytest.raises(ValueError):
        rephase.rephase_columns({}, "00h00m00.0s", "00d00m00.0s", "x", engine="nope")


# ---------------------------------------------------------------- readers on synthetic MSs

def _synthetic_ms(path, t0, rng, nchan=5):
    from casacore.tables import default_ms, makearrcoldesc, maketabdesc, table
    desc = maketabdesc([makearrcoldesc("DATA", 0j, ndim=2, valuetype="complex")])
    default_ms(str(path), desc).close()
    a1 = np.array([0, 0, 0, 1, 1, 2], np.int32)
    a2 = np.array([0, 1, 2, 1, 2, 2], np.int32)
    with table(str(path), readonly=False, ack=False) as t:
        t.addrows(6)
        t.putcol("TIME", np.full(6, t0))
        t.putcol("TIME_CENTROID", np.full(6, t0 + 5.0))
        t.putcol("ANTENNA1", a1)
        t.putcol("ANTENNA2", a2)
        t.putcol("FIELD_ID", np.zeros(6, np.int32))
        t.putcol("UVW", rng.normal(size=(6, 3)))
        t.putcol("WEIGHT", np.ones((6, 4), np.float32))
        t.putcol("SIGMA", np.full((6, 4), 9999.0, np.float32))
        t.putcol("DATA", (rng.normal(size=(6, nchan, 4)) + 1j * rng.normal(size=(6, nchan, 4))).astype(np.complex64))
        t.putcol("FLAG", rng.random((6, nchan, 4)) < 0.1)
        t.putcol("FLAG_ROW", np.zeros(6, bool))
    with table(str(path / "SPECTRAL_WINDOW"), readonly=False, ack=False) as s:
        s.addrows(1)
        s.putcell("CHAN_FREQ", 0, np.linspace(50e6, 51e6, nchan))
        s.putcell("CHAN_WIDTH", 0, np.full(nchan, 0.25e6))
        s.putcell("NUM_CHAN", 0, nchan)
        s.putcell("REF_FREQUENCY", 0, 50e6)
    with table(str(path / "FIELD"), readonly=False, ack=False) as f:
        f.addrows(1)
        for c in ("PHASE_DIR", "DELAY_DIR", "REFERENCE_DIR"):
            f.putcell(c, 0, np.array([[0.1, 0.6]]))


@pytest.fixture
def three_files(tmp_path):
    pytest.importorskip("casacore.tables")
    rng = np.random.default_rng(7)
    files = []
    for k in range(3):
        files.append(str(tmp_path / f"f{k}.ms"))
        _synthetic_ms(tmp_path / f"f{k}.ms", 5e9 + 10 * k, rng)
    return files


@pytest.mark.parametrize("threads", [1, 3])
def test_read_raw_subband_equals_built_ms(tmp_path, three_files, threads):
    from ovro_fastcal import prepare
    built = str(tmp_path / "built.ms")
    prepare.build_subband_ms(three_files, built)
    ref = prepare.read_subband(built)
    out = prepare.read_raw_subband(three_files, str(tmp_path / "data"), threads=threads)
    for k in ("data", "flag", "flag_row", "weight", "sigma", "uvw", "antenna1", "antenna2", "time",
              "time_centroid", "freqs", "times", "phase_dir"):
        np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(ref[k]), err_msg=k)
    assert out["ref_freq"] == ref["ref_freq"]
    assert isinstance(out["data"], np.memmap)          # read straight into the data directory
    np.testing.assert_array_equal(np.load(str(tmp_path / "data" / "vis.npy")), ref["data"])


def test_subband_data_save_keeps_mapped_arrays(tmp_path, three_files):
    from ovro_fastcal import prepare
    d = str(tmp_path / "data")
    cols = prepare.read_raw_subband(three_files, d)
    cols["flag"][0] = True
    data.SubbandData.from_columns(cols, 0, "x").save(d)
    back = data.SubbandData.load(d, mmap=False)
    np.testing.assert_array_equal(back.vis, np.asarray(cols["data"]))
    assert back.flag[0].all()
    np.testing.assert_array_equal(back.uvw, cols["uvw"])
    other = data.SubbandData.from_columns(dict(cols, data=np.zeros_like(cols["data"])), 0, "y")
    other.save(str(tmp_path / "copy"))                  # an in-memory array is written as before
    np.testing.assert_array_equal(np.load(str(tmp_path / "copy" / "vis.npy")), 0)


def test_first_integration_ms_and_partial_flags(tmp_path, three_files):
    from casacore.tables import table
    from ovro_fastcal import prepare
    cols = prepare.read_raw_subband(three_files)
    cols["data"] = cols["data"] * np.complex64(2)
    cols["uvw"] = cols["uvw"] + 1.0
    cols["phase_dir"] = np.array([-0.2, 0.7])
    ms = str(tmp_path / "sb.ms")
    assert prepare.write_first_integration_ms(three_files[0], ms, cols) == 6
    with table(ms, ack=False) as t:
        np.testing.assert_array_equal(t.getcol("DATA"), cols["data"][:6])
        np.testing.assert_array_equal(t.getcol("UVW"), cols["uvw"][:6])
        assert (t.getcol("FIELD_ID") == 0).all()
    with table(ms + "/FIELD", ack=False) as f:
        np.testing.assert_array_equal(f.getcol("PHASE_DIR")[0, 0], [-0.2, 0.7])
        np.testing.assert_array_equal(f.getcol("DELAY_DIR")[0, 0], [0.1, 0.6])
    flag = np.ones_like(cols["flag"])
    assert prepare.write_ms_flags(ms, flag, np.ones(18, bool)) == 6
    with table(ms, ack=False) as t:
        assert t.getcol("FLAG").all() and t.getcol("FLAG_ROW").all()
    with pytest.raises(ValueError):
        prepare.write_ms_flags(ms, flag[:3])


def test_write_full_ms_matches_columns(tmp_path, three_files):
    from ovro_fastcal import prepare
    cols = prepare.read_raw_subband(three_files)
    cols["data"] = np.asarray(cols["data"]) * np.complex64(1j)
    cols["phase_dir"] = np.array([0.3, 0.4])
    ms = str(tmp_path / "full.ms")
    assert prepare.write_full_ms(three_files, ms, cols) == 18
    back = prepare.read_subband(ms)
    np.testing.assert_array_equal(back["data"], cols["data"])
    np.testing.assert_array_equal(back["phase_dir"], [0.3, 0.4])


def test_read_visibilities_from_direct_data_dir(tmp_path, three_files):
    from ovro_fastcal import prepare
    d = str(tmp_path / "data")
    cols = prepare.read_raw_subband(three_files, d)
    data.SubbandData.from_columns(cols, 0, "x").save(d)
    for k in prepare.DIRECT_EXTRA_ARRAYS:
        np.save(os.path.join(d, f"{k}.npy"), cols[k])
    ms = str(tmp_path / "sb.ms")
    prepare.write_first_integration_ms(three_files[0], ms, cols)
    v = prepare.read_visibilities(ms, d)
    built = str(tmp_path / "built.ms")
    prepare.build_subband_ms(three_files, built)
    ref = prepare.read_visibilities(built)
    for k in ("data", "flag", "sigma", "time_centroid", "antenna1", "uvw", "freqs", "ant_xyz"):
        np.testing.assert_array_equal(v[k], ref[k], err_msg=k)


def test_fused_multiply_add_single_rounding():
    from fractions import Fraction

    import numba

    from ovro_fastcal.cpu_kernels import _fma

    @numba.njit
    def call(a, b, c):
        return _fma(a, b, c)

    rng = np.random.default_rng(4)
    for _ in range(200):
        a, b = rng.normal(), rng.normal()
        c = -float(np.float64(a) * np.float64(b))          # cancels the rounded product: fma keeps its error
        exact = float(Fraction(a) * Fraction(b) + Fraction(c))
        assert call(a, b, c) == exact


def test_read_raw_subband_with_small_columns_given(tmp_path, three_files):
    from ovro_fastcal import prepare
    small = prepare.read_raw_small(three_files)
    a = prepare.read_raw_subband(three_files, small=small)
    b = prepare.read_raw_subband(three_files)
    for k in ("data", "flag", "uvw", "time", "sigma"):
        np.testing.assert_array_equal(np.asarray(a[k]), np.asarray(b[k]))
    with pytest.raises(ValueError):
        prepare.read_raw_subband(three_files, small={k: v[:5] for k, v in small.items()})


def test_measures_engine_refuses_other_measures_data(tmp_path, monkeypatch):
    from ovro_fastcal import site_config
    monkeypatch.setenv("HOME", str(tmp_path))                # no ~/.casarc
    monkeypatch.delenv("CASARCFILES", raising=False)
    assert rephase.configured_measures_directory() is None
    with pytest.raises(RuntimeError, match="measures data"):
        rephase.check_measures_directory()
    with pytest.raises(RuntimeError):
        rephase.uvw_with_measures(np.zeros((2, 3)), "OVRO-LWA", np.array([0]), np.array([1]), np.array([5e9]), 0.0, 0.5)
    other = tmp_path / "other.casarc"
    other.write_text("measures.directory: /somewhere/else\n")
    monkeypatch.setenv("CASARCFILES", str(other))
    with pytest.raises(RuntimeError, match="/somewhere/else"):
        rephase.check_measures_directory()
    good = tmp_path / "casarc"
    good.write_text(f"# chgcentre's data\nmeasures.directory: {site_config.MEASURES_DIRECTORY}\n")
    monkeypatch.setenv("CASARCFILES", str(good))
    assert rephase.configured_measures_directory() == site_config.MEASURES_DIRECTORY
    rephase.check_measures_directory()


def test_read_raw_subband_with_different_row_counts(tmp_path):
    """Input files with different numbers of rows (e.g. an integration with fewer antennas) are concatenated
    like build_subband_ms does."""
    from casacore.tables import table
    from ovro_fastcal import prepare
    rng = np.random.default_rng(9)
    files = []
    for k in range(3):
        files.append(str(tmp_path / f"f{k}.ms"))
        _synthetic_ms(tmp_path / f"f{k}.ms", 5e9 + 10 * k, rng)
    with table(files[1], readonly=False, ack=False) as t:   # drop the baselines of antenna 2 in one integration
        t.removerows([2, 4, 5])
    built = str(tmp_path / "built.ms")
    prepare.build_subband_ms(files, built)
    ref = prepare.read_subband(built)
    out = prepare.read_raw_subband(files, str(tmp_path / "data"))
    assert out["time"].size == 15
    for k in ("data", "flag", "uvw", "antenna1", "antenna2", "time", "sigma"):
        np.testing.assert_array_equal(np.asarray(out[k]), np.asarray(ref[k]), err_msg=k)
