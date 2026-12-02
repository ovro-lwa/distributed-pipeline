import os

import numpy as np
import pytest

casacore_tables = pytest.importorskip("casacore.tables")

from ovro_fastcal import caltable  # noqa: E402


def _template_ms(path, nant=4, nchan=3, nspw=2):
    """Minimal MS with ANTENNA/FIELD/OBSERVATION/HISTORY and one SPECTRAL_WINDOW per spw MS."""
    t = casacore_tables.default_ms(path)
    t.close()
    a = casacore_tables.table(os.path.join(path, "ANTENNA"), readonly=False, ack=False)
    a.addrows(nant)
    a.putcol("NAME", [f"LWA{i:03d}" for i in range(nant)])
    a.putcol("POSITION", np.arange(nant * 3, dtype=float).reshape(nant, 3))
    a.close()
    for sub in ("FIELD", "OBSERVATION", "HISTORY"):
        s = casacore_tables.table(os.path.join(path, sub), readonly=False, ack=False)
        s.addrows(1)
        s.close()
    spws = []
    for k in range(nspw):
        p = f"{path}_spw{k}"
        casacore_tables.default_ms(p).close()
        s = casacore_tables.table(os.path.join(p, "SPECTRAL_WINDOW"), readonly=False, ack=False)
        s.addrows(1)
        s.putcell("NUM_CHAN", 0, nchan)
        s.putcell("CHAN_FREQ", 0, 1e6 * (10 * k + np.arange(nchan)))
        s.putcell("CHAN_WIDTH", 0, np.full(nchan, 1e6))
        s.putcell("EFFECTIVE_BW", 0, np.full(nchan, 1e6))
        s.putcell("RESOLUTION", 0, np.full(nchan, 1e6))
        s.close()
        spws.append(os.path.join(p, "SPECTRAL_WINDOW"))
    return spws


def test_bandpass_table_round_trip(tmp_path):
    ms = str(tmp_path / "t.ms")
    spws = _template_ms(ms)
    rng = np.random.default_rng(3)
    shape = (2, 4, 3, 2)
    sols = caltable.Solutions(spw_ids=np.arange(2), times=np.array([5e9, 5e9 + 1]),
                              param=(rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64),
                              paramerr=rng.uniform(size=shape).astype(np.float32),
                              snr=rng.uniform(size=shape).astype(np.float32),
                              flag=rng.uniform(size=shape) > 0.7, antenna2=2)
    path = str(tmp_path / "x.B")
    caltable.write_caltable(path, sols, ms, spws, "B Jones", "t.ms")
    back = caltable.read_bandpass(path)
    np.testing.assert_array_equal(back["cparam"], sols.param)
    np.testing.assert_array_equal(back["flag"], sols.flag)
    np.testing.assert_array_equal(back["paramerr"], sols.paramerr)
    np.testing.assert_array_equal(back["snr"], sols.snr)
    t = casacore_tables.table(path, ack=False)
    assert t.getkeyword("VisCal") == "B Jones"
    assert t.info()["subType"] == "B Jones"
    assert set(t.getcol("ANTENNA2")) == {2}
    assert t.getcoldesc("CPARAM")["valueType"] == "complex"
    np.testing.assert_allclose(back["chan_freq"][1], 1e6 * (10 + np.arange(3)))
    assert casacore_tables.table(os.path.join(path, "HISTORY"), ack=False).nrows() == 0
    assert casacore_tables.table(os.path.join(path, "ANTENNA"), ack=False).colnames() == caltable.SUBTABLE_COLUMNS["ANTENNA"]
