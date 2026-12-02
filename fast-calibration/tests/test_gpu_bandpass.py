import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from ovro_fastcal import bandpass, gpu_bandpass  # noqa: E402


def _synthetic(nant=20, nchan=5, ntime=2, noise=0.02, seed=3):
    rng = np.random.default_rng(seed)
    a1, a2 = np.triu_indices(nant, 1)
    g = (rng.uniform(0.5, 1.5, (nant, nchan, 2)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (nant, nchan, 2))))
    rows_a1, rows_a2, chunk, Ms, Vs = [], [], [], [], []
    for t in range(ntime):
        M = rng.normal(size=(a1.size, nchan)) + 1j * rng.normal(size=(a1.size, nchan))
        V = g[a1] * M[:, :, None] * np.conj(g[a2])
        V += noise * (rng.normal(size=V.shape) + 1j * rng.normal(size=V.shape))
        rows_a1.append(a1); rows_a2.append(a2); chunk.append(np.full(a1.size, t)); Ms.append(M); Vs.append(V)
    M = np.concatenate(Ms).astype(np.complex64)
    V = np.concatenate(Vs).astype(np.complex64)
    W = np.ones(V.shape, np.float32)
    return g, V, M, W, np.concatenate(rows_a1), np.concatenate(rows_a2), np.concatenate(chunk)


def _device(V, M, W):
    return (cp.asarray(np.ascontiguousarray(V.transpose(1, 0, 2))), cp.asarray(np.ascontiguousarray(M.T)),
            cp.asarray(np.ascontiguousarray(W.transpose(1, 0, 2))))


def test_gpu_casa_scheme_matches_cpu_replica():
    g, V, M, W, a1, a2, chunk = _synthetic()
    nant = g.shape[0]
    cpu = bandpass.solve_spw(V, np.repeat(M[:, :, None], 2, axis=2), W, a1, a2, chunk, nant, refant=0)
    Vd, Md, Wd = _device(V, M, W)
    backend = gpu_bandpass.GpuBackend(Vd, Md, Wd, cp.asarray(a1, dtype=cp.int64), cp.asarray(a2, dtype=cp.int64), nant)
    first = chunk == 0
    gpu = bandpass.solve_spw_backend(backend, W, V[first, -1], a1.astype(np.int64), a2.astype(np.int64), first, nant, 0)
    np.testing.assert_allclose(gpu["cparam"], cpu["cparam"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(gpu["paramerr"], cpu["paramerr"], rtol=1e-3)
    np.testing.assert_array_equal(gpu["flag"], cpu["flag"])


def test_converged_solver_recovers_gains():
    g, V, M, W, a1, a2, chunk = _synthetic(noise=1e-3)
    nant = g.shape[0]
    Vd, Md, Wd = _device(V, M, W)
    sol = gpu_bandpass.solve_spw_converged(Vd, Md, Wd, cp.asarray(a1, dtype=cp.int64), cp.asarray(a2, dtype=cp.int64),
                                           cp.asarray(chunk == 0), nant, refant=0)
    cpar, _ = bandpass.apply_refant(sol["cparam"], sol["flag"], np.zeros((nant, 3)), 0)
    ref = g[0] / np.abs(g[0])
    np.testing.assert_allclose(cpar, g / ref[None], atol=2e-3)
    assert not sol["flag"].any()


def test_batched_spws_match_cpu_replica():
    from ovro_fastcal import model
    subbands, cpu = [], []
    for seed in (5, 6):
        g, V, M, W, a1, a2, chunk = _synthetic(seed=seed)
        nant = g.shape[0]
        nrow, nchan, _ = V.shape
        uvw = np.zeros((nrow, 3))
        freqs = np.linspace(50e6, 51e6, nchan)
        # a source at the phase centre whose tabulated flux reproduces M's channel-independent part is not
        # possible for random M, so use a real flat-spectrum point source and its exact model instead
        src = model.PointSource("S", 0.0, 0.0, freqs, np.full(nchan, 10.0), frame="TOPO")
        Mm = np.repeat(model.predict([src], uvw, freqs, 0.0, 0.0)[:, :, None], 2, axis=2)
        Vm = (g[a1] * Mm * np.conj(g[a2])).astype(np.complex64) + (0.05 * np.random.default_rng(seed).normal(size=Mm.shape)).astype(np.complex64)
        cpu.append(bandpass.solve_spw(Vm, Mm, W, a1, a2, chunk, nant, refant=0))
        subbands.append({"vis": np.ascontiguousarray(Vm.transpose(1, 0, 2)), "W": np.ascontiguousarray(W.transpose(1, 0, 2)),
                         "uvw": uvw, "antenna1": a1, "antenna2": a2, "time": chunk.astype(float), "freqs": freqs,
                         "phase_dir": (0.0, 0.0)})
    gpu = gpu_bandpass.solve_spws_casa(subbands, [src], nant, refant=0)
    for c, gsol in zip(cpu, gpu):
        np.testing.assert_allclose(gsol["cparam"], c["cparam"], rtol=1e-4, atol=1e-5)
        np.testing.assert_array_equal(gsol["flag"], c["flag"])
