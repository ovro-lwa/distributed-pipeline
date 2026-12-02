"""GPU flagging of a subband data directory (gpu_aoflag.flag_data_dir) against the CPU AOFlagger references
stored with TTCalX (python/ttcalx_imager/tests/data/aoflag_ref_*.npz): aoflag_worker's per-correlation result,
flags OR-ed into all 4 correlations, fully flagged baselines kept as they are.

Needs CuPy, a CUDA device and the TTCalX kernels with their tests: OVRO_FASTCAL_AOFLAG_GPU_PATH (or
site_config.AOFLAG_GPU_PATH) = TTCalX python/ttcalx_imager/src; skipped otherwise."""
import os
import sys

import numpy as np
import pytest

from ovro_fastcal import gpu_aoflag, site_config

SRC = os.environ.get("OVRO_FASTCAL_AOFLAG_GPU_PATH", site_config.AOFLAG_GPU_PATH)
TESTS = os.path.join(os.path.dirname(SRC), "tests") if SRC else ""
STRATEGY = "/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua"


def _available() -> bool:
    if not (SRC and os.path.isdir(os.path.join(TESTS, "data"))):
        return False
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _available(), reason="needs CuPy, a GPU and OVRO_FASTCAL_AOFLAG_GPU_PATH "
                                                         "(TTCalX python/ttcalx_imager/src with its tests)")


def _expected(name):
    z = np.load(os.path.join(TESTS, "data", f"aoflag_ref_{name}.npz"))
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].astype(bool).reshape(shape)


@pytest.mark.parametrize("name,blocks", [("rfi40", 1), ("rfi40", 3), ("short7_f192", 2), ("long600", 2)])
def test_flag_data_dir_matches_the_cpu_aoflagger(tmp_path, name, blocks):
    sys.path.insert(0, TESTS)
    try:
        from aoflag_fixture import make_inputs
    finally:
        sys.path.remove(TESTS)
    d, f = make_inputs(name)
    nt, nb, nf, _ = d.shape
    a1 = np.arange(nb, dtype=np.int32)
    a2 = a1 + 1000                                                      # all cross-correlations
    np.save(tmp_path / "antenna1.npy", np.tile(a1, nt))
    np.save(tmp_path / "antenna2.npy", np.tile(a2, nt))
    np.save(tmp_path / "time.npy", np.repeat(np.arange(nt, dtype=np.float64) * 10.0, nb))
    np.save(tmp_path / "vis.npy", d.reshape(nt * nb, nf, 4))
    np.save(tmp_path / "flag.npy", f.reshape(nt * nb, nf, 4))
    ag = gpu_aoflag.load_kernels(SRC, STRATEGY) if os.path.exists(STRATEGY) else _kernels_unchecked()
    stats = gpu_aoflag.flag_data_dir(ag, str(tmp_path), blocks=blocks)
    got = np.load(tmp_path / "flag.npy").reshape(nt, nb, nf, 4)
    ref = _expected(name)
    full = f.any(axis=3).all(axis=(0, 2))                                  # skipped: flags kept as they are
    want = f | ref[..., None]
    want[:, full] = f[:, full]
    assert np.array_equal(got, want)
    assert stats["skipped_fully_flagged"] == int(full.sum())


def _kernels_unchecked():
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    from ttcalx_imager import aoflag_gpu as ag
    return ag
