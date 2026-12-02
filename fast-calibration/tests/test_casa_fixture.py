"""Regression test against CASA itself: a small real-data subset (2026-12-02, 55 MHz, antennas 0-23,
8 channels, 6 integrations) solved by CASA 6.5.5 `bandpass` with the production parameters
(fixtures/make_casa_fixture.py) and by the fast CPU path (solvedata.average_spw, bandpass.solve_spw,
bandpass.apply_refant) from the same DATA, MODEL_DATA and FLAG columns."""
from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("numba")
tables = pytest.importorskip("casacore.tables")

from ovro_fastcal import bandpass, selection, solvedata  # noqa: E402

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "casa_b_55mhz")
UVRANGE = ">5lambda,<350lambda"


def _casa(name):
    with tables.table(os.path.join(FIXTURE, name), ack=False) as t:
        spw = t.getcol("SPECTRAL_WINDOW_ID")
        assert (spw == 0).all()
        order = np.argsort(t.getcol("ANTENNA1"))
        return {c: t.getcol(c)[order] for c in ("CPARAM", "FLAG", "PARAMERR", "SNR", "TIME", "ANTENNA2")}


def _fast(x, flag):
    nant = x["ant_xyz"].shape[0]
    sel = selection.select_rows(x["uvw"], float(x["ref_freq"]), UVRANGE)
    keep = sel | (x["antenna1"] == x["antenna2"])
    sd = solvedata.average_spw(x["data"][keep], x["model"][keep], flag[keep], solvedata.weights_from_sigma(x["sigma"][keep]),
                               x["antenna1"][keep], x["antenna2"][keep], x["time"][keep],
                               x["time_centroid"][keep], nant)
    sol = bandpass.solve_spw(sd["vis"], sd["model"], sd["w"], sd["a1"], sd["a2"], nant, int(x["refant"]))
    (cp,), (fl,), (used,) = bandpass.apply_refant([sol["cparam"]], [sol["flag"]], x["ant_xyz"], int(x["refant"]))
    return {"CPARAM": cp, "FLAG": fl, "PARAMERR": sol["paramerr"], "SNR": sol["snr"], "TIME": sd["time"],
            "ANTENNA2": used}


@pytest.fixture(scope="module")
def inputs():
    path = os.path.join(FIXTURE, "inputs.npz")
    if not os.path.exists(path):
        pytest.skip("CASA fixture not built (tests/fixtures/make_casa_fixture.py)")
    return dict(np.load(path))


@pytest.mark.parametrize("case,flagkey", [("refant.B", "flag"), ("altref.B", "flag_altref")])
def test_fast_solve_reproduces_casa_bandpass(inputs, case, flagkey):
    casa = _casa(case)
    fast = _fast(inputs, inputs[flagkey])
    np.testing.assert_array_equal(fast["FLAG"], casa["FLAG"])
    ok = ~casa["FLAG"]
    assert ok.sum() >= 300                       # 22-23 antennas x 8 channels x 2 pols
    # same data and arithmetic types: rounding-level agreement (measured: CPARAM 6e-6 relative, 7e-5
    # PARAMERR; PARAMERR 4e-6 relative; TIME identical); CASA's PARAMERR is ~1e-2 relative
    rel = np.abs(fast["CPARAM"][ok] - casa["CPARAM"][ok]) / np.abs(casa["CPARAM"][ok])
    assert np.max(rel) < 5e-5
    np.testing.assert_allclose(fast["PARAMERR"][ok], casa["PARAMERR"][ok], rtol=5e-5)
    np.testing.assert_allclose(fast["SNR"][ok], casa["SNR"][ok], rtol=5e-5)
    assert fast["TIME"] == pytest.approx(float(casa["TIME"][0]), abs=1e-6)
    assert (casa["ANTENNA2"] == fast["ANTENNA2"]).all()
    if case == "altref.B":
        assert fast["ANTENNA2"] != int(inputs["refant"])
