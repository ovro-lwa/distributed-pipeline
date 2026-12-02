import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from ovro_fastcal import bandpass, gpu_bandpass, model, solvedata  # noqa: E402


def _columns(seed, nant=16, nchan=6, nint=3, noise=0.3):
    """MS-like columns (cross + auto rows, nint integrations) of a two-source sky with antenna gains."""
    rng = np.random.default_rng(seed)
    i1, i2 = np.triu_indices(nant)
    freqs = np.linspace(50e6, 50.2e6, nchan)
    sources = [model.PointSource("A", 0.02, 0.01, freqs, np.full(nchan, 900.0), frame="TOPO"),
               model.PointSource("B", -0.3, 0.2, freqs, np.linspace(400.0, 300.0, nchan), frame="TOPO")]
    g = rng.uniform(0.5, 1.5, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-3, 3, (nant, nchan, 2)))
    xyz = rng.normal(scale=200.0, size=(nant, 3))
    rows = []
    for k in range(nint):
        uvw = (xyz[i2] - xyz[i1]) @ np.array([[1, 0.01 * k, 0], [-0.01 * k, 1, 0], [0, 0, 1]])
        M = model.predict(sources, uvw, freqs, 0.0, 0.0)
        V = np.zeros((i1.size, nchan, 4), np.complex128)
        for p, c in ((0, 0), (1, 3)):
            V[:, :, c] = g[i1, :, p] * M * np.conj(g[i2, :, p])
        V += noise * (rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape))
        rows.append((uvw, V, np.full(i1.size, 1e9 + 10.0 * k)))
    n = i1.size * nint
    flag = rng.random((n, nchan, 1)) < 0.05
    cols = {"data": np.concatenate([r[1] for r in rows]).astype(np.complex64),
            "flag": np.repeat(flag, 4, axis=2), "weight": np.ones((n, 4), np.float32),
            "uvw": np.concatenate([r[0] for r in rows]), "antenna1": np.tile(i1, nint).astype(np.int32),
            "antenna2": np.tile(i2, nint).astype(np.int32), "time": np.concatenate([r[2] for r in rows]),
            "freqs": freqs, "ref_freq": freqs[0], "phase_dir": np.array([0.0, 0.0])}
    cols["time_centroid"] = cols["time"] + 5.0
    return cols, sources, nant


def _solve_inputs(cols):
    """prepare.write_solve_inputs + load_solve_inputs in numpy (the GPU environment has no numba)."""
    rows = np.nonzero(cols["antenna1"] != cols["antenna2"])[0]
    fl = cols["flag"][rows]
    nchan = fl.shape[1]
    w = np.where(fl[:, :, [0, 3]], np.float32(0), cols["weight"][rows][:, None, [0, 3]]).astype(np.float32)
    vis = np.where(w > 0, cols["data"][rows][:, :, [0, 3]], 0).astype(np.complex64)
    wmed = np.stack([solvedata.constant_median(cols["weight"][rows, k], (~fl[:, :, k]).sum(axis=1), nchan)
                     for k in (1, 2)], axis=1)
    return {"vis": vis.transpose(1, 0, 2).copy(), "W": w.transpose(1, 0, 2).copy(), "uvw": cols["uvw"][rows],
            "antenna1": cols["antenna1"][rows].astype(np.int64), "antenna2": cols["antenna2"][rows].astype(np.int64),
            "time": cols["time"][rows], "time_centroid": cols["time_centroid"][rows], "wmed_cross": wmed,
            "row_flagged": fl.all(axis=(1, 2)), "freqs": cols["freqs"], "phase_dir": cols["phase_dir"]}


class _NumpyChannel:
    """cpu_kernels.CpuChannel in numpy (single-precision residuals, double sums)."""

    def __init__(self, V, W, a1, a2, nant):
        self.V, self.W, self.a1, self.a2, self.nant = V, W, a1, a2, nant

    def chisq(self, par):
        R = (par[self.a1] * np.conj(par[self.a2]) - self.V).astype(np.complex64)
        m = self.W > 0
        return float(np.sum((self.W * (R.real * R.real + R.imag * R.imag))[m], dtype=np.float64)), int(m.sum())

    def gradhess(self, par):
        g1, g2c = par[self.a1], np.conj(par[self.a2])
        R = (g1 * g2c - self.V).astype(np.complex64)
        grad = np.zeros((self.nant, 2), np.complex128)
        hess = np.zeros((self.nant, 2))
        for p in range(2):
            w = self.W[:, p].astype(np.float64)
            for idx, x, d in ((self.a1, R[:, p] * np.conj(g2c[:, p]), g2c[:, p]), (self.a2, g1[:, p] * np.conj(R[:, p]), g1[:, p])):
                grad[:, p] += np.bincount(idx, w * x.real, self.nant) + 1j * np.bincount(idx, w * x.imag, self.nant)
                hess[:, p] += np.bincount(idx, w * np.abs(d) ** 2, self.nant)
        return grad, hess


class _NumpyBackend:
    def __init__(self, V, W, a1, a2, nant):
        self.V, self.W, self.a1, self.a2, self.nant = V, W, a1, a2, nant

    def channel(self, ich, row_ok):
        return _NumpyChannel(self.V[:, ich], self.W[:, ich] * row_ok[:, None], self.a1, self.a2, self.nant)


def test_batched_gpu_solve_matches_cpu_replica():
    subbands, cpu = [], []
    for seed in (5, 6):
        cols, sources, nant = _columns(seed)
        mdl = model.predict(sources, cols["uvw"], cols["freqs"], 0.0, 0.0)
        sd = solvedata.average_spw(cols["data"], mdl, cols["flag"], cols["weight"], cols["antenna1"],
                                   cols["antenna2"], cols["time"], cols["time_centroid"], nant)
        V = np.where(sd["w"] > 0, sd["vis"], 0).astype(np.complex64)
        sol = bandpass.solve_spw_backend(_NumpyBackend(V, sd["w"], sd["a1"], sd["a2"], nant), sd["w"], V[:, -1],
                                         sd["a1"], sd["a2"], nant, refant=0)
        sol["time"] = sd["time"]
        cpu.append(sol)
        subbands.append(_solve_inputs(cols))
    gpu = gpu_bandpass.solve_spws_casa(subbands, sources, nant, refant=0)
    for c, gsol in zip(cpu, gpu):
        np.testing.assert_array_equal(gsol["flag"], c["flag"])
        np.testing.assert_allclose(gsol["cparam"], c["cparam"], rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(gsol["paramerr"], c["paramerr"], rtol=1e-3)
        assert gsol["time"] == pytest.approx(c["time"], abs=1e-6)
