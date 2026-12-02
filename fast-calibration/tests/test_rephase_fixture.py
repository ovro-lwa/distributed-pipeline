"""Regression test against chgcentre itself: six real input MSs (2026-12-02 02:09, 82 MHz, antennas 0-5) and
the subband MS production's steps make of them (CASA-concat rows, chgcentre to the midpoint zenith;
fixtures/make_rephase_fixture.py).  The direct preparation must give the same UVW, DATA, FLAG and PHASE_DIR,
bit for bit with the chgcentre UVW engine."""
from __future__ import annotations

import glob
import json
import os
import shutil

import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("casacore.tables")

from ovro_fastcal import prepare, rephase  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "rephase_82mhz")
CHGCENTRE = os.environ.get("OVRO_FASTCAL_CHGCENTRE", "/opt/bin/chgcentre")


def _inputs(tmp_path):
    files = []
    for f in sorted(glob.glob(os.path.join(FIXTURE, "inputs", "*.ms"))):     # writable copies (table locks)
        files.append(str(tmp_path / os.path.basename(f)))
        shutil.copytree(f, files[-1])
    with open(os.path.join(FIXTURE, "chgcentre.json")) as f:
        meta = json.load(f)
    return files, meta["command"][1], meta["command"][2], np.load(os.path.join(FIXTURE, "chgcentre.npz"))


def test_raw_rows_are_concat_rows(tmp_path):
    files, _, _, ref = _inputs(tmp_path)
    cols = prepare.read_raw_subband(files)
    for k in ("time", "antenna1", "antenna2"):
        np.testing.assert_array_equal(cols[k], ref[k])
    np.testing.assert_array_equal(cols["flag"], ref["flag"])


@pytest.mark.skipif(not os.access(CHGCENTRE, os.X_OK), reason="needs production's chgcentre binary")
def test_direct_rotation_bit_identical_to_chgcentre(tmp_path):
    files, ra, dec, ref = _inputs(tmp_path)
    cols = prepare.read_raw_subband(files)
    rephase.rephase_columns(cols, ra, dec, files[0], engine="chgcentre", chgcentre=CHGCENTRE,
                            work_ms=str(tmp_path / "uvw.ms"))
    np.testing.assert_array_equal(cols["uvw"], ref["uvw"])
    np.testing.assert_array_equal(cols["data"], ref["data"])
    np.testing.assert_array_equal(cols["phase_dir"], ref["phase_dir"][0, 0])
    assert not os.path.exists(tmp_path / "uvw.ms")


def test_direct_rotation_with_measures_engine(tmp_path):
    """python-casacore measures: same UVW to ~1e-12 m with chgcentre's measures data (CASARCFILES naming
    /opt/measures), else to the accuracy of the measures data in use (the pipeline refuses those)."""
    files, ra, dec, ref = _inputs(tmp_path)
    cols = prepare.read_raw_subband(files)
    try:
        rephase.check_measures_directory()
        chgcentre_data = True
    except RuntimeError:
        chgcentre_data = False
    rephase.rephase_columns(cols, ra, dec, files[0], engine="measures", check_data=False,
                            telescope=prepare.read_telescope_name(files[0]),
                            antenna_xyz=prepare.read_antenna_positions(files[0]))
    tol = 1e-9 if chgcentre_data else 0.05
    np.testing.assert_allclose(cols["uvw"], ref["uvw"], rtol=0, atol=tol)
    if chgcentre_data:
        np.testing.assert_allclose(cols["data"], ref["data"], rtol=3e-7, atol=1e-6)
    np.testing.assert_array_equal(cols["phase_dir"], ref["phase_dir"][0, 0])
