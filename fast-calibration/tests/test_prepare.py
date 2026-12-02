import numpy as np
import pytest

pytest.importorskip("numba")
from ovro_fastcal import prepare  # noqa: E402


def _columns(rng, nant=5, nchan=7, nint=3):
    a1, a2 = np.triu_indices(nant)
    a1, a2 = np.tile(a1, nint).astype(np.int32), np.tile(a2, nint).astype(np.int32)
    n = a1.size
    data = (rng.normal(size=(n, nchan, 4)) + 1j * rng.normal(size=(n, nchan, 4))).astype(np.complex64)
    flag = rng.random((n, nchan, 4)) < 0.2
    weight = rng.uniform(0, 2, (n, 4)).astype(np.float32)
    sigma = rng.uniform(0.5, 2, (n, 4)).astype(np.float32)
    sigma[0, 3] = 0.0
    t = np.repeat(np.arange(nint, dtype=float), n // nint) + 5e9
    return {"data": data, "flag": flag, "weight": weight, "sigma": sigma, "uvw": rng.normal(size=(n, 3)), "antenna1": a1,
            "antenna2": a2, "time": t, "time_centroid": t + 5.0, "freqs": np.linspace(5e7, 5.1e7, nchan),
            "ref_freq": 5e7, "phase_dir": np.array([0.1, 0.2])}


def test_write_solve_inputs_matches_numpy_definition(tmp_path):
    cols = _columns(np.random.default_rng(3))
    x = prepare.load_solve_inputs(prepare.write_solve_inputs(cols, str(tmp_path / "solve")))
    rows = np.nonzero(cols["antenna1"] != cols["antenna2"])[0]
    flag = cols["flag"][rows][:, :, [0, 3]].transpose(1, 0, 2)
    from ovro_fastcal import solvedata
    weight = solvedata.weights_from_sigma(cols["sigma"])     # CASA: 1/SIGMA^2, not WEIGHT
    w = np.where(flag, np.float32(0), weight[rows][:, [0, 3]][None]).astype(np.float32)
    vis = np.where(w > 0, cols["data"][rows][:, :, [0, 3]].transpose(1, 0, 2), 0).astype(np.complex64)
    np.testing.assert_array_equal(x["w"], w)
    np.testing.assert_array_equal(x["vis"], vis)
    np.testing.assert_array_equal(x["antenna1"], cols["antenna1"][rows])
    assert x["vis"].shape == (7, rows.size, 2)
    fl = cols["flag"][rows]
    np.testing.assert_array_equal(x["row_flagged"], fl.all(axis=(1, 2)))
    cross = np.where(fl[:, :, 1:3], np.float32(0), weight[rows][:, None, 1:3]).astype(np.float32)
    np.testing.assert_array_equal(x["wmed_cross"], solvedata.channel_median(np, cross, axis=1))


def _small_ms(path, t0, rng):
    from casacore.tables import default_ms, table
    default_ms(str(path)).close()
    t = table(str(path), readonly=False, ack=False)
    t.addrows(6)
    t.putcol("TIME", np.full(6, t0))
    t.putcol("ANTENNA1", np.array([0, 0, 0, 1, 1, 2], np.int32))
    t.putcol("ANTENNA2", np.array([0, 1, 2, 1, 2, 2], np.int32))
    t.putcol("FIELD_ID", np.full(6, 3, np.int32))
    t.putcol("UVW", rng.normal(size=(6, 3)))
    t.close()


def test_build_subband_ms_matches_taql_concatenation(tmp_path):
    pytest.importorskip("casacore")
    from casacore.tables import table
    rng = np.random.default_rng(5)
    files = []
    for k in range(3):
        files.append(str(tmp_path / f"f{k}.ms"))
        _small_ms(files[-1], 5e9 + 10 * k, rng)
    n = prepare.build_subband_ms(files, str(tmp_path / "new.ms"))
    prepare.build_subband_ms_taql(files, str(tmp_path / "taql.ms"))
    a, b = table(str(tmp_path / "new.ms"), ack=False), table(str(tmp_path / "taql.ms"), ack=False)
    assert n == a.nrows() == b.nrows() == 18
    for col in ("TIME", "ANTENNA1", "ANTENNA2", "UVW", "FIELD_ID", "FLAG_ROW"):
        np.testing.assert_array_equal(a.getcol(col), b.getcol(col))
    assert (a.getcol("FIELD_ID") == 0).all()
    a.close()
    b.close()


def test_solve_input_writer_two_passes_equal_write_solve_inputs(tmp_path):
    cols = _columns(np.random.default_rng(11))
    cols["flag"][2] = True                               # a fully flagged row
    cols["flag"][4, :, 1:3] = True                       # cross hands only
    ref = prepare.load_solve_inputs(prepare.write_solve_inputs(cols, str(tmp_path / "ref")))
    writer = prepare.SolveInputWriter(cols, str(tmp_path / "two"))
    writer.write_data()                                  # before the flags are final ...
    final = cols["flag"].copy()
    final[1, 3] = True                                   # ... AOFlagger adds some
    cols_final = dict(cols, flag=final)
    ref = prepare.load_solve_inputs(prepare.write_solve_inputs(cols_final, str(tmp_path / "ref")))
    two = prepare.load_solve_inputs(writer.finish(final))
    for k in prepare.SOLVE_INPUT_ARRAYS:
        np.testing.assert_array_equal(np.asarray(two[k]), np.asarray(ref[k]), err_msg=k)
    np.testing.assert_array_equal(two["freqs"], ref["freqs"])
