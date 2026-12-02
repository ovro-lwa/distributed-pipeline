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
    weight[0, 3] = 0.0
    t = np.repeat(np.arange(nint, dtype=float), n // nint) + 5e9
    return {"data": data, "flag": flag, "weight": weight, "uvw": rng.normal(size=(n, 3)), "antenna1": a1,
            "antenna2": a2, "time": t, "time_centroid": t + 5.0, "freqs": np.linspace(5e7, 5.1e7, nchan),
            "ref_freq": 5e7, "phase_dir": np.array([0.1, 0.2])}


def test_write_solve_inputs_matches_numpy_definition(tmp_path):
    cols = _columns(np.random.default_rng(3))
    x = prepare.load_solve_inputs(prepare.write_solve_inputs(cols, str(tmp_path / "solve")))
    rows = np.nonzero(cols["antenna1"] != cols["antenna2"])[0]
    flag = cols["flag"][rows][:, :, [0, 3]].transpose(1, 0, 2)
    w = np.where(flag, np.float32(0), cols["weight"][rows][:, [0, 3]][None]).astype(np.float32)
    vis = np.where(w > 0, cols["data"][rows][:, :, [0, 3]].transpose(1, 0, 2), 0).astype(np.complex64)
    np.testing.assert_array_equal(x["w"], w)
    np.testing.assert_array_equal(x["vis"], vis)
    np.testing.assert_array_equal(x["antenna1"], cols["antenna1"][rows])
    assert x["vis"].shape == (7, rows.size, 2)
    from ovro_fastcal import solvedata
    assert x["solution_time"] == solvedata.solution_time(w, cols["time"][rows], cols["time_centroid"][rows])
