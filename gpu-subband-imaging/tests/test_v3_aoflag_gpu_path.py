"""v3.aoflag_engine gpu: the flag buffer (amplitudes + OR-ed flags), the pass-2 mask, the ring detach, the stale
buffer cleanup, the RAM reservation, loading / pinning the TTCalX kernels and the CPU fallback (no GPU needed);
the GPU flagging of a filled buffer against TTCalX's flag_hour (skipped without CuPy, a device and the kernels)."""
import errno
import json
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
from gpu_subband_imaging.v3 import memory, slots
from gpu_subband_imaging.v3.worker_v3 import V3Batch
from test_v3_slots import make_snap


def _write(tmp_path, k, seed, nant=6, nchan=5):
    p = tmp_path / f"s{k}.slot"
    s = make_snap(nant=nant, nchan=nchan, seed=seed)
    s.data[3, 2, 1] = np.complex64(np.nan)
    slots.write_slot(p, s)
    return p, s


def _amp(d):
    re, im = d.real.astype(np.float32), d.imag.astype(np.float32)
    return np.sqrt(np.add(np.multiply(re, re), np.multiply(im, im)))


def test_buffer_holds_amplitude_and_flag_or(tmp_path, monkeypatch):
    monkeypatch.setattr(agp, "ROW_BLOCK", 4)                     # several row blocks, a partial last one
    paths, snaps = zip(*[_write(tmp_path, k, k) for k in range(3)])
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 3, paths[0])
    for t, p in enumerate(paths):
        buf.add(t, p)
    s0 = snaps[0]
    assert buf.n_rows == s0.antenna1.size
    assert np.array_equal(buf.cross, np.flatnonzero(s0.antenna1 != s0.antenna2))
    assert np.array_equal(buf.auto, np.flatnonzero(s0.antenna1 == s0.antenna2))
    for t, s in enumerate(snaps):
        ref = _amp(s.data)
        fin = np.isfinite(ref)
        np.testing.assert_array_equal(buf.amp[t].view(np.uint32)[fin], ref.view(np.uint32)[fin])      # bitwise
        assert np.array_equal(np.isnan(buf.amp[t]), np.isnan(ref))
        assert np.array_equal(buf.mask[t].astype(bool), s.flag.any(axis=2))
    req = buf.request()
    assert (req["n_time"], req["n_rows"], req["nchan"]) == (3, s0.antenna1.size, 5)
    assert req["auto_rows"] == buf.auto.tolist()
    assert buf.nbytes() == agp.buffer_bytes(3, s0.antenna1.size, 5)
    buf.close()
    assert not (tmp_path / "buf" / "amp.f32").exists() and buf.amp is None


def test_apply_ors_mask_into_all_correlations_of_cross_rows(tmp_path):
    p, s = _write(tmp_path, 0, 1)
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 1, p)
    buf.add(0, p)
    rng = np.random.default_rng(3)
    buf.mask[0] |= (rng.random(buf.mask[0].shape) < 0.3).astype(np.uint8)
    before = slots.view_slot(p, writable=False).flag.copy()
    buf.apply(0, p)
    after = slots.view_slot(p, writable=False).flag
    expect = before.copy()
    expect[buf.cross] |= buf.mask[0].astype(bool)[buf.cross][:, :, None]
    assert np.array_equal(after, expect)
    assert np.array_equal(after[buf.auto], before[buf.auto])                   # autocorrelations untouched
    buf.close()


def test_add_refuses_other_rows(tmp_path):
    p, _ = _write(tmp_path, 0, 0)
    q = tmp_path / "other.slot"
    slots.write_slot(q, make_snap(nant=7, nchan=5, seed=0))
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 2, p)
    with pytest.raises(ValueError):
        buf.add(1, q)
    buf.close()


def test_ring_detach_moves_without_copy(tmp_path):
    ring = slots.SlotRing(2, slot_bytes=1 << 16, root=tmp_path)
    try:
        path = ring.acquire()
        slots.write_slot(path, make_snap(seed=5))
        (tmp_path / (path.name + ".peelsol")).mkdir()
        ino = path.stat().st_ino
        dest = tmp_path / "kept.slot"
        ring.detach(path, dest)
        assert dest.stat().st_ino == ino                      # the same file, moved
        assert (tmp_path / "kept.slot.peelsol").is_dir()
        assert path.exists() and path.stat().st_ino != ino    # a fresh ring file
        assert not list(tmp_path.glob("*.fresh"))
        ring.release(path)
        assert ring.n_free == 2
        np.testing.assert_array_equal(slots.view_slot(dest, writable=False).data, make_snap(seed=5).data)
    finally:
        ring.close()


def test_ring_detach_without_space_leaves_the_ring_unchanged(tmp_path, monkeypatch):
    ring = slots.SlotRing(2, slot_bytes=1 << 16, root=tmp_path)
    try:
        path = ring.acquire()
        slots.write_slot(path, make_snap(seed=6))
        ino = path.stat().st_ino

        def full(fd, size):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(slots, "_allocate", full)
        dest = tmp_path / "kept.slot"
        with pytest.raises(OSError):
            ring.detach(path, dest)
        assert not dest.exists() and not list(tmp_path.glob("*.fresh"))
        assert path.stat().st_ino == ino                      # the slot is where it was, with its data
        np.testing.assert_array_equal(slots.view_slot(path, writable=False).data, make_snap(seed=6).data)
        ring.release(path)
        assert ring.n_free == 2
    finally:
        ring.close()


def test_cleanup_stale_removes_flag_buffers_of_dead_workers(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()                                              # a pid that does not run any more
    dead = tmp_path / f"gsi_aof_{p.pid}_55_b0"
    live = tmp_path / f"gsi_aof_{os.getpid()}_55_b1"
    other = tmp_path / f"gsi_aof_{p.pid}_x"               # not our name pattern
    for d in (dead, live, other):
        (d / "slots").mkdir(parents=True)
        (d / "amp.f32").write_bytes(b"x")
    removed = slots.cleanup_stale(tmp_path)
    assert str(dead) in removed and not dead.exists()
    assert live.exists() and other.exists()


def test_cleanup_stale_removes_camera_flag_buffers_of_dead_workers(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    dead = tmp_path / f"gsi_cam_{p.pid}_82_06h"
    live = tmp_path / f"gsi_cam_{os.getpid()}_82_07h"
    for d in (dead, live):
        d.mkdir()
        (d / "mask.u8").write_bytes(b"x")
    removed = slots.cleanup_stale(tmp_path)
    assert removed == [str(dead)] and not dead.exists() and live.exists()


def test_cleanup_stale_removes_fresh_files_of_an_interrupted_detach(tmp_path):
    """A worker killed inside SlotRing.detach leaves <slot>.fresh; the next ring's cleanup removes it (dead pid
    only, regular files only)."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    dead = tmp_path / f"gsi3_{p.pid}_0_1.fresh"
    dead.write_bytes(b"x")
    live = tmp_path / f"gsi3_{os.getppid()}_0_1.fresh"        # a live worker's detach in progress
    live.write_bytes(b"x")
    odd = tmp_path / f"gsi3_{p.pid}_0_2.fresh"                 # not a file: left alone
    odd.mkdir()
    near = tmp_path / f"gsi3_{p.pid}_0_1.fresh.bak"            # not our name
    near.write_bytes(b"x")
    removed = slots.cleanup_stale(tmp_path)
    assert removed == [str(dead)] and not dead.exists()
    assert live.exists() and odd.exists() and near.exists()


def test_reserve_extra_adds_to_the_reservation(tmp_path):
    root = str(tmp_path)
    memory.reserve(10e9, root=root, band=55)
    memory.reserve_extra("aoflag_gpu", 30e9, root=root)
    rec = json.loads(memory.reservation_path(root).read_text())
    assert (rec["bytes"], rec["base"], rec["extra"], rec["band"]) == (40e9, 10e9, {"aoflag_gpu": 30e9}, 55)
    memory.reserve(12e9, root=root)                       # a new base keeps the extras
    assert json.loads(memory.reservation_path(root).read_text())["bytes"] == 42e9
    memory.reserve_extra("aoflag_gpu", 0.0, root=root)
    rec = json.loads(memory.reservation_path(root).read_text())
    assert (rec["bytes"], rec["extra"]) == (12e9, {})
    memory.unreserve(root)


def _fake_module(tmp_path, name, body):
    f = tmp_path / f"{name}.py"
    f.write_text(body)
    return str(f)


FAKE = """
STRATEGY_MD5 = "x"
def flag_hour_amp(amp, orig, rows=None, mask=None):
    return mask
def check_strategy(path):
    if path != "good.lua":
        raise RuntimeError("strategy " + path)
def source_sha256():
    return "abcdef0123456789" * 4
def matches_pin(pin):
    return source_sha256().startswith(pin)
def provenance():
    return dict(module=__file__, source_sha256=source_sha256(), git_commit=None)
"""


def test_load_flagger_checks_entry_strategy_and_pin(tmp_path):
    good = _fake_module(tmp_path, "good", FAKE)
    ag = agp.load_flagger(good, "good.lua", "abcdef0")
    assert agp.kernel_provenance(ag)["source_sha256"].startswith("abcdef0")
    with pytest.raises(agp.FlaggerUnavailable, match="v3.aoflag_gpu_pin"):
        agp.load_flagger(good, "good.lua", "1234567")
    with pytest.raises(agp.FlaggerUnavailable, match="strategy"):
        agp.load_flagger(good, "other.lua")
    old = _fake_module(tmp_path, "old", "def flag_hour(d, f):\n    return f\n")
    with pytest.raises(agp.FlaggerUnavailable, match="flag_hour_amp"):
        agp.load_flagger(old)
    nopin = _fake_module(tmp_path, "nopin", "def flag_hour_amp(a, o, rows=None, mask=None):\n    return mask\n")
    agp.load_flagger(nopin)
    with pytest.raises(agp.FlaggerUnavailable, match="no provenance"):
        agp.load_flagger(nopin, pin="abcdef0")
    with pytest.raises(agp.FlaggerUnavailable):
        agp.load_flagger(str(tmp_path / "missing.py"))


def _fake_batch(engine_request):
    buf = SimpleNamespace(request=lambda n: dict(n_time=n))
    return SimpleNamespace(
        band=55, batch=0, _aof_fallback=None, _aofbuf=buf, _aofgpu_wait_fills=lambda: None,
        v3=SimpleNamespace(aoflag_gpu_module="", aoflag_gpu_pin="", aoflag_gpu_mem_gb=6.0, aoflag_timeout_s=10.0,
                           aoflag_min_snaps=60),
        pl=SimpleNamespace(cal=SimpleNamespace(aoflagger_strategy="s.lua")),
        engine=SimpleNamespace(request=engine_request))


def test_gpu_failure_falls_back_with_a_logged_reason(caplog):
    def fail(op, timeout, **req):
        raise RuntimeError("engine error: FlaggerUnavailable: kernels do not match v3.aoflag_gpu_pin")

    b = _fake_batch(fail)
    with caplog.at_level(logging.WARNING):
        assert V3Batch._aoflag_gpu(b, [object()] * 3) is None
    assert "v3.aoflag_gpu_pin" in b._aof_fallback
    assert any("CPU flagger" in r.getMessage() and "aoflag_gpu_pin" in r.getMessage() for r in caplog.records)


def test_gpu_success_returns_the_engine_stats():
    seen = {}

    def ok(op, timeout, **req):
        seen.update(req, op=op)
        return dict(status="ok", stats=dict(engine="gpu", kernels=dict(source_sha256="ab")))

    b = _fake_batch(ok)
    stats = V3Batch._aoflag_gpu(b, [object()] * 3)
    assert seen["op"] == "aoflag" and seen["buffer"] == dict(n_time=3) and seen["pin"] == ""
    assert stats["engine"] == "gpu" and stats["short_time_axis"] and stats["strategy"] == "s.lua"
    assert b._aof_fallback is None


def _setup_batch(engine_request, keep="disk"):
    b = SimpleNamespace(
        band=55, batch=3, _aofbuf=None, _aof_keep_dir=None, _aof_root=None, _aof_fills=[], _aof_filler=None,
        _aof_fallback=None, engine=SimpleNamespace(request=engine_request),
        v3=SimpleNamespace(ram_reserve_gb=0.0, aoflag_gpu_keep=keep, aoflag_gpu_fill_threads=1,
                           aoflag_gpu_module="/m/aoflag_gpu.py", aoflag_gpu_pin="cb50580"),
        pl=SimpleNamespace(cal=SimpleNamespace(aoflagger_strategy="s.lua")))
    b._aofgpu_drop = lambda why: V3Batch._aofgpu_drop(b, why)
    b._aofgpu_check = lambda: V3Batch._aofgpu_check(b)
    return b


@pytest.fixture
def shm(tmp_path, monkeypatch):
    """slots.SHM_ROOT in tmp_path; the RAM reservation calls recorded instead of written to /dev/shm."""
    root = tmp_path / "shm"
    root.mkdir()
    monkeypatch.setattr(slots, "SHM_ROOT", str(root))
    extras = []
    monkeypatch.setattr(memory, "reserve_extra", lambda name, nbytes, root="/dev/shm": extras.append(nbytes))
    monkeypatch.setattr(memory, "reserved_by_others", lambda *a: 0.0)
    return root, extras


def test_unavailable_flagger_falls_back_before_any_shm_is_allocated(tmp_path, shm, caplog):
    """The engine's aoflag_check fails (e.g. the venv's TTCalX has no GPU AOFlagger): the CPU flagger runs and
    no flag buffer is reserved, allocated or filled."""
    root, extras = shm
    p, _ = _write(tmp_path, 0, 0)
    seen = []

    def engine(op, timeout, **req):
        seen.append(op)
        raise RuntimeError("gsi v3 engine aoflag_check: FlaggerUnavailable('ttcalx_imager.aoflag_gpu: "
                           "ModuleNotFoundError: No module named ttcalx_imager.aoflag_gpu')")

    b = _setup_batch(engine)
    with caplog.at_level(logging.WARNING):
        V3Batch._aofgpu_setup(b, 360, p, tmp_path / "copies")
    assert seen == ["aoflag_check"]
    assert b._aofbuf is None and b._aof_keep_dir is None
    assert "FlaggerUnavailable" in b._aof_fallback
    assert list(root.iterdir()) == []                         # nothing allocated in /dev/shm
    assert all(x == 0 for x in extras)                        # nothing reserved
    msg = [r.getMessage() for r in caplog.records if "V3_AOFLAG_GPU" in r.getMessage()]
    assert any("FlaggerUnavailable" in m and "-> the CPU flagger runs" in m for m in msg)


def test_available_flagger_gets_the_buffer(tmp_path, shm):
    root, extras = shm
    p, _ = _write(tmp_path, 0, 0)
    seen = {}

    def engine(op, timeout, **req):
        seen.update(req, op=op)
        return dict(status="ok", kernels=dict(source_sha256="cb50580775b5" + "0" * 52, package_version="0.5.1"))

    b = _setup_batch(engine)
    V3Batch._aofgpu_setup(b, 3, p, tmp_path / "copies")
    assert (seen["op"], seen["module"], seen["pin"], seen["strategy"]) == \
        ("aoflag_check", "/m/aoflag_gpu.py", "cb50580", "s.lua")
    assert b._aofbuf is not None and b._aof_fallback is None and b._aof_keep_dir is None
    assert b._aof_root.parent == root and (b._aof_root / "amp.f32").exists()
    assert extras == [b._aofbuf.nbytes()]
    b._aofgpu_drop(None)


def test_check_flagger_needs_cupy_and_the_kernel_source(tmp_path, monkeypatch):
    """check_flagger (the engine's aoflag_check): no CuPy -> FlaggerUnavailable; with CuPy, a module whose kernel
    source is missing (a wheel without aoflag_gpu.cu) is refused."""
    import builtins
    real_import = builtins.__import__

    def no_cupy(name, *a, **k):
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("No module named 'cupy'")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_cupy)
    with pytest.raises(agp.FlaggerUnavailable, match="CuPy"):
        agp.check_flagger(_fake_module(tmp_path, "good2", FAKE))
    monkeypatch.setattr(builtins, "__import__", real_import)
    nocu = _fake_module(tmp_path, "nocu", FAKE.replace(
        'def source_sha256():\n    return "abcdef0123456789" * 4',
        'def source_sha256():\n    open(__file__ + ".missing.cu").read()'))
    with pytest.raises(agp.FlaggerUnavailable, match="kernel source"):
        agp.load_flagger(nocu)


def test_cpu_flagger_stats_name_the_engine(tmp_path):
    """The CPU flagger's stats (the run record's aoflag.stats) carry engine "cpu", as the GPU's carry "gpu"."""
    fake = tmp_path / "python"                            # stands in for v3.aoflag_python running aoflag_hour
    fake.write_text('#!/bin/sh\necho \'{"n_snap": 2, "flag_frac_after": 0.1}\' > "$6"\n')
    fake.chmod(0o755)
    cdir = tmp_path / "copies"
    cdir.mkdir()
    b = SimpleNamespace(band=55, batch=0, _aoflag_proc=None, _kill_aoflag=lambda: None,
                        v3=SimpleNamespace(aoflag_python=str(fake), aoflag_procs=2, aoflag_timeout_s=60.0,
                                           aoflag_min_snaps=60),
                        pl=SimpleNamespace(cal=SimpleNamespace(aoflagger_strategy="s.lua"),
                                           env=SimpleNamespace(dev_env="/nonexistent")))
    saved = [SimpleNamespace(slot=tmp_path / f"{k}.slot") for k in range(2)]
    stats = V3Batch._aoflag_hour(b, cdir, saved)
    assert (stats["engine"], stats["n_snap"], stats["strategy"], stats["short_time_axis"]) == ("cpu", 2, "s.lua", True)


def test_fill_failure_drops_the_buffer(tmp_path):
    p, _ = _write(tmp_path, 0, 0)
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 1, p)
    from concurrent.futures import Future
    f = Future()
    f.set_exception(OSError("boom"))
    assert "boom" in agp.wait_fills([f])
    ok = Future()
    ok.set_result(None)
    assert agp.wait_fills([ok]) is None
    buf.close()


# ------------------------------------------------------------------ GPU: the flagging of a filled buffer

def _gpu_flagger():
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() < 1:
            return None
    except Exception:
        return None
    try:
        return agp.load_flagger(os.environ.get("GSI_TEST_AOFLAG_GPU_MODULE", ""))
    except agp.FlaggerUnavailable:
        return None


AG = _gpu_flagger()
needs_gpu_flagger = pytest.mark.skipif(AG is None, reason="needs CuPy, a device and TTCalX aoflag_gpu "
                                                           "(installed, or GSI_TEST_AOFLAG_GPU_MODULE)")


@needs_gpu_flagger
def test_flag_buffer_equals_flag_hour_per_correlation(tmp_path):
    """Pass 1 + engine + pass 2 give the per-correlation flags of TTCalX flag_hour (exact against the CPU
    AOFlagger in TTCalX's own tests) with gsi's semantics: cross rows only, the mask OR-ed into all 4."""
    import cupy as cp
    nt, nant, nchan = 40, 9, 48
    rng = np.random.default_rng(11)
    paths, snaps = [], []
    for t in range(nt):
        s = make_snap(nant=nant, nchan=nchan, seed=100 + t)
        s.data[rng.random(s.data.shape[:2]) < 0.01] *= 50                  # RFI-like spikes
        s.data[:, nchan // 3] *= 20
        s.flag[:] = False
        s.flag[2] = True                                                      # a fully flagged cross row
        s.flag[rng.random(s.flag.shape[:2]) < 0.02, 1] = True
        p = tmp_path / f"t{t}.slot"
        slots.write_slot(p, s)
        paths.append(p)
        snaps.append(s)
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", nt, paths[0])
    for t, p in enumerate(paths):
        buf.add(t, p)
    stats = agp.flag_buffer(AG, buf.request(), block=7)
    agp.free(AG)
    for t, p in enumerate(paths):
        buf.apply(t, p)
    got = np.stack([slots.view_slot(p, writable=False).flag for p in paths])
    data = np.stack([s.data for s in snaps])
    flags = np.stack([s.flag for s in snaps])
    ref = AG.flag_hour(cp.asarray(data), cp.asarray(flags), rows=buf.cross).get()
    assert np.array_equal(got, ref)
    assert stats["n_cross"] == buf.cross.size and stats["skipped_fully_flagged"] >= 1
    buf.close()


def test_kernel_cache_follows_the_cupy_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("AOFLAG_GPU_CACHE_DIR", raising=False)
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "cupy"))
    assert agp.use_kernel_cache() == str(tmp_path / "cupy" / "aoflag_gpu")
    assert os.environ["AOFLAG_GPU_CACHE_DIR"] == str(tmp_path / "cupy" / "aoflag_gpu")
    monkeypatch.setenv("AOFLAG_GPU_CACHE_DIR", str(tmp_path / "own"))         # an explicit setting wins
    assert agp.use_kernel_cache() == str(tmp_path / "own")
    monkeypatch.delenv("AOFLAG_GPU_CACHE_DIR")
    monkeypatch.delenv("CUPY_CACHE_DIR")
    assert agp.use_kernel_cache() == "" and "AOFLAG_GPU_CACHE_DIR" not in os.environ


def test_compile_info_is_json_safe():
    ag = SimpleNamespace(COMPILE_INFO={(0, ""): dict(seconds=1.5, cache_hit=False, key="k")})
    assert json.loads(json.dumps(agp.compile_info(ag))) == {"(0, '')": dict(seconds=1.5, cache_hit=False, key="k")}
    assert agp.compile_info(SimpleNamespace()) == {}
