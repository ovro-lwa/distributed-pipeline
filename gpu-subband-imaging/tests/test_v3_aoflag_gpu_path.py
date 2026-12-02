"""v3.aoflag_engine gpu, host side: the flag buffer (amplitudes + OR-ed flags), the pass-2 mask, the ring detach."""
import numpy as np
import pytest

from gpu_subband_imaging.v3 import aoflag_gpu_path as agp
from gpu_subband_imaging.v3 import slots
from test_v3_slots import make_snap


def _write(tmp_path, k, seed):
    p = tmp_path / f"s{k}.slot"
    s = make_snap(nant=6, nchan=5, seed=seed)
    s.data[3, 2, 1] = np.complex64(np.nan)
    slots.write_slot(p, s)
    return p, s


def test_buffer_holds_amplitude_and_flag_or(tmp_path):
    paths, snaps = zip(*[_write(tmp_path, k, k) for k in range(3)])
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 3, paths[0])
    for t, p in enumerate(paths):
        buf.add(t, p)
    cross = np.flatnonzero(snaps[0].antenna1 != snaps[0].antenna2)
    assert buf.n_cross == cross.size
    for t, s in enumerate(snaps):
        d = s.data[cross]
        re, im = d.real.astype(np.float32), d.imag.astype(np.float32)
        ref = np.sqrt(np.add(np.multiply(re, re), np.multiply(im, im)))
        np.testing.assert_array_equal(buf.amp[t].view(np.uint32)[np.isfinite(ref)],
                                      ref.view(np.uint32)[np.isfinite(ref)])      # bitwise
        assert np.array_equal(np.isnan(buf.amp[t]), np.isnan(ref))
        assert np.array_equal(buf.mask[t].astype(bool), s.flag[cross].any(axis=2))
    req = buf.request()
    assert (req["n_time"], req["n_cross"], req["nchan"]) == (3, cross.size, 5)
    buf.close()
    assert not (tmp_path / "buf" / "amp.f32").exists()


def test_apply_ors_mask_into_all_correlations_of_cross_rows(tmp_path):
    p, s = _write(tmp_path, 0, 1)
    buf = agp.HourFlagBuffer.for_slot(tmp_path / "buf", 1, p)
    buf.add(0, p)
    rng = np.random.default_rng(3)
    buf.mask[0] |= (rng.random(buf.mask[0].shape) < 0.3).astype(np.uint8)
    before = slots.view_slot(p, writable=False).flag.copy()
    buf.apply(0, p)
    after = slots.view_slot(p, writable=False).flag
    cross = buf.cross
    expect = before.copy()
    expect[cross] |= buf.mask[0].astype(bool)[:, :, None]
    assert np.array_equal(after, expect)
    auto = np.flatnonzero(s.antenna1 == s.antenna2)
    assert np.array_equal(after[auto], before[auto])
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
        ring.release(path)
        assert ring.n_free == 2
        np.testing.assert_array_equal(slots.view_slot(dest, writable=False).data, make_snap(seed=5).data)
    finally:
        ring.close()
