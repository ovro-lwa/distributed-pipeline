"""Camera records (hourstore.camera_planes / derive_record): a record built from the INPUT flags plus the camera
bit planes, with any mask dropped from it, is exactly the record of the snapshot with that mask OR-ed into its 4
correlations -- the camera's own products (its mask) and the two-stage products (the whole-hour AOFlagger's)
come from one store."""
import numpy as np
import pytest

from gpu_subband_imaging.v3 import hourstore

from test_v3_hourstore import IMAGER_SRC
from test_v3_slots import make_snap

needs_imager = pytest.mark.skipif(IMAGER_SRC is None, reason="ttcalx_imager source not found")


def _with_mask(snap, mask):
    import dataclasses
    keep = snap.antenna1 != snap.antenna2
    f = snap.flag.copy()
    rows = np.flatnonzero(keep)
    f[rows] |= mask[:, :, None]
    return dataclasses.replace(snap, flag=f)


def _same(a, b):
    assert a.meta["n"] == b.meta["n"]
    for k in ("flagfrac", "zero_frac", "ok_shape", "time", "stem"):
        assert a.meta[k] == b.meta[k], k
    assert a.meta["extra"] == b.meta["extra"]
    for k in ("I", "V", "ok_bits", "uvw", "natw", "R"):
        assert np.asarray(a.arrays[k]).tobytes() == np.asarray(b.arrays[k]).tobytes(), k


@needs_imager
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_derived_record_equals_the_record_of_the_masked_snapshot(seed):
    snap = make_snap(nant=9, nchan=7, seed=seed)
    snap.data[0, 0, 0] = 1 + 1j
    keep = snap.antenna1 != snap.antenna2
    ncross = int(keep.sum())
    rng = np.random.default_rng(seed + 10)
    cross = np.flatnonzero(keep)
    snap.data[cross[3], 2, :] = 0                                  # zero samples (zero_frac)
    snap.data[cross[5], :, 0] = 0
    snap.data[cross[5], :, 3] = 0
    cam = rng.random((ncross, 7)) < 0.2
    whole = cam | (rng.random((ncross, 7)) < 0.1)
    base = hourstore.records_from_snap(snap, stem=snap.stem)
    base.arrays.update(hourstore.camera_planes(snap, cam))
    assert np.array_equal(hourstore.camera_mask(base), cam)
    for m in (cam, whole, np.zeros_like(cam), np.ones_like(cam)):
        ref = hourstore.records_from_snap(_with_mask(snap, m), stem=snap.stem)
        got = hourstore.derive_record(base, m)
        _same(got, ref)
        assert not set(hourstore.CAMERA_PLANES) & set(got.arrays)


@needs_imager
def test_camera_records_round_trip_through_a_store_file(tmp_path):
    snap = make_snap(nant=8, nchan=6, seed=3)
    snap.data[0, 0, 0] = 1 + 1j
    ncross = int((snap.antenna1 != snap.antenna2).sum())
    cam = np.random.default_rng(1).random((ncross, 6)) < 0.3
    rec = hourstore.records_from_snap(snap, stem=snap.stem)
    rec.arrays.update(hourstore.camera_planes(snap, cam))
    st = hourstore.HourStore(tmp_path / "h.gsiv", backend="memmap", header_meta=dict(mode="iv", band=23))
    st.append(rec)
    # a torn tail (a record being appended) does not stop a products reader
    with open(tmp_path / "h.gsiv", "ab") as fh:
        fh.write(b"GSIVREC1" + b"\0" * 100)
    got = hourstore.read_for_products(tmp_path / "h.gsiv", [snap.stem])
    r = got[snap.stem]
    assert np.array_equal(hourstore.camera_mask(r), cam)
    ref = hourstore.records_from_snap(_with_mask(snap, cam), stem=snap.stem)
    _same(hourstore.derive_record(r, hourstore.camera_mask(r)), ref)
    with pytest.raises(hourstore.GSIVError, match="no record"):
        hourstore.read_for_products(tmp_path / "h.gsiv", ["missing"])
    st.close()


@needs_imager
def test_planes_and_masks_are_checked():
    snap = make_snap(nant=5, nchan=4, seed=4)
    snap.data[0, 0, 0] = 1 + 1j
    rec = hourstore.records_from_snap(snap, stem=snap.stem)
    with pytest.raises(hourstore.GSIVError, match="not a camera record"):
        hourstore.derive_record(rec, np.zeros((10, 4), bool))
    with pytest.raises(ValueError):
        hourstore.camera_planes(snap, np.zeros((3, 4), bool))
    rec.arrays.update(hourstore.camera_planes(snap, np.zeros((10, 4), bool)))
    with pytest.raises(hourstore.GSIVError, match="does not match"):
        hourstore.derive_record(rec, np.zeros((9, 4), bool))
