import os

import numpy as np
import pytest

casacore_tables = pytest.importorskip("casacore.tables")

from ovro_fastcal import arrival, beamformer, caltable  # noqa: E402

NANT, NCHAN, NSPW = 4, 3, 3
FIRST_MHZ = 17.9921875 + 4.59375 * np.arange(15)      # first channel of the 15 subbands (Hz / 1e6)
STAMP = "20261210_021117"


def _template_ms(path):
    """Minimal MS with ANTENNA/FIELD/OBSERVATION/HISTORY and one SPECTRAL_WINDOW per SPW."""
    casacore_tables.default_ms(path).close()
    with casacore_tables.table(os.path.join(path, "ANTENNA"), readonly=False, ack=False) as a:
        a.addrows(NANT)
        a.putcol("NAME", [f"LWA{i:03d}" for i in range(NANT)])
        a.putcol("POSITION", np.arange(NANT * 3, dtype=float).reshape(NANT, 3))
    for sub in ("FIELD", "OBSERVATION"):
        with casacore_tables.table(os.path.join(path, sub), readonly=False, ack=False) as s:
            s.addrows(1)
    spws = []
    for k in range(NSPW):
        p = f"{path}_spw{k}"
        casacore_tables.default_ms(p).close()
        with casacore_tables.table(os.path.join(p, "SPECTRAL_WINDOW"), readonly=False, ack=False) as s:
            s.addrows(1)
            s.putcell("NUM_CHAN", 0, NCHAN)
            s.putcell("CHAN_FREQ", 0, 1e6 * FIRST_MHZ[k] + 23926.0 * np.arange(NCHAN))
            for col in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
                s.putcell(col, 0, np.full(NCHAN, 23926.0))
            s.putcell("REF_FREQUENCY", 0, 1e6 * FIRST_MHZ[k])
        spws.append(os.path.join(p, "SPECTRAL_WINDOW"))
    return spws


@pytest.fixture
def btable(tmp_path):
    """B table of NSPW SPWs x NANT antennas under <tmp>/<STAMP>/tables/, its rows shuffled."""
    ms = str(tmp_path / "t.ms")
    spws = _template_ms(ms)
    rng = np.random.default_rng(7)
    shape = (NSPW, NANT, NCHAN, 2)
    sols = caltable.Solutions(spw_ids=np.arange(NSPW), times=5.3e9 + np.arange(NSPW),
                              param=(rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64),
                              paramerr=rng.uniform(size=shape).astype(np.float32),
                              snr=rng.uniform(size=shape).astype(np.float32),
                              flag=rng.uniform(size=shape) > 0.7, antenna2=np.array([2, 3, 2]))
    path = str(tmp_path / STAMP / "tables" / "calibration_2026-12-10_23h.B.flagged")
    os.makedirs(os.path.dirname(path))
    caltable.write_caltable(path, sols, ms, spws, "B Jones", "t.ms")
    with casacore_tables.table(path, readonly=False, ack=False) as t:
        perm = rng.permutation(t.nrows())
        for col in t.colnames():
            if t.iscelldefined(col, 0):
                t.putcol(col, t.getcol(col)[perm])
    return path, sols


def _names(stamp=STAMP):
    return sorted(beamformer.bcal_name(stamp, int(round(f))) for f in FIRST_MHZ[:NSPW])


def test_band_names_are_the_archive_subbands():
    assert beamformer.band_names(1e6 * FIRST_MHZ[:, None]) == list(arrival.BANDS)
    assert beamformer.bcal_name(STAMP, 69) == "20261210_021117_69MHz.bcal"


def test_default_stamp():
    assert beamformer.default_stamp(f"/r/2026-12-10/23h/successful/{STAMP}/tables/x.B.flagged") == STAMP
    assert beamformer.default_stamp(f"/r/{STAMP}.1765400000/tables/x.B.flagged") == STAMP
    with pytest.raises(ValueError):
        beamformer.default_stamp("/r/tables/x.B.flagged")


def test_split_rows_values_and_subtables(btable, tmp_path):
    path, sols = btable
    out = str(tmp_path / "out")
    paths = beamformer.split_bandpass(path, out, STAMP)
    assert [os.path.basename(p) for p in paths] == [beamformer.bcal_name(STAMP, b) for b in (18, 23, 27)]
    assert sorted(os.listdir(out)) == _names()
    with casacore_tables.table(os.path.join(path, "SPECTRAL_WINDOW"), ack=False) as s:
        src_freq = s.getcol("CHAN_FREQ")
    for spw, p in enumerate(paths):
        with casacore_tables.table(p, ack=False) as t:
            assert t.nrows() == NANT
            np.testing.assert_array_equal(t.getcol("ANTENNA1"), np.arange(NANT))
            np.testing.assert_array_equal(t.getcol("SPECTRAL_WINDOW_ID"), 0)
            np.testing.assert_array_equal(t.getcol("ANTENNA2"), sols.antenna2[spw])
            np.testing.assert_array_equal(t.getcol("TIME"), sols.times[spw])
            np.testing.assert_array_equal(t.getcol("CPARAM"), sols.param[spw])
            np.testing.assert_array_equal(t.getcol("FLAG"), sols.flag[spw])
            np.testing.assert_array_equal(t.getcol("PARAMERR"), sols.paramerr[spw])
            np.testing.assert_array_equal(t.getcol("SNR"), sols.snr[spw])
            assert t.getcol("CPARAM").shape == (NANT, NCHAN, 2)
            assert t.info() == {"type": "Calibration", "subType": "B Jones", "readme": ""}
            kw = t.getkeywords()
            assert kw["VisCal"] == "B Jones" and kw["ParType"] == "Complex" and kw["MSName"] == "t.ms"
            for sub in beamformer.SUBTABLES:
                assert kw[sub] == "Table: " + os.path.join(p, sub)
        with casacore_tables.table(os.path.join(p, "SPECTRAL_WINDOW"), ack=False) as s:
            assert s.nrows() == 1
            np.testing.assert_array_equal(s.getcol("CHAN_FREQ"), src_freq[spw:spw + 1])
        with casacore_tables.table(os.path.join(p, "ANTENNA"), ack=False) as a:
            assert a.getcol("NAME") == [f"LWA{i:03d}" for i in range(NANT)]
    beamformer.check_split(path, paths)


def test_check_split_detects_a_changed_value(btable, tmp_path):
    path, _ = btable
    paths = beamformer.split_bandpass(path, str(tmp_path / "out"), STAMP)
    with casacore_tables.table(paths[1], readonly=False, ack=False) as t:
        c = t.getcell("CPARAM", 2)
        c[0, 0] += 1e-3
        t.putcell("CPARAM", 2, c)
    with pytest.raises(ValueError, match="CPARAM"):
        beamformer.check_split(path, paths)


def test_split_refuses_a_missing_antenna_row(btable, tmp_path):
    path, _ = btable
    with casacore_tables.table(path, readonly=False, ack=False) as t:
        t.removerows([int(np.flatnonzero(t.getcol("SPECTRAL_WINDOW_ID") == 1)[0])])
    with pytest.raises(ValueError, match="one per antenna"):
        beamformer.split_bandpass(path, str(tmp_path / "out"), STAMP)


def test_publish_creates_the_directory_and_replaces_the_set(btable, tmp_path):
    path, _ = btable
    dest = str(tmp_path / "caltables" / "latest_night")
    first = beamformer.publish(path, dest, stamp="20261209_021500", min_bands=NSPW)
    assert sorted(os.listdir(dest)) == _names("20261209_021500")
    assert first[0] == os.path.join(dest, "20261209_021500_18MHz.bcal")
    paths = beamformer.publish(path, dest + "/", min_bands=NSPW)
    assert sorted(os.listdir(dest)) == _names()
    assert os.listdir(str(tmp_path / "caltables")) == ["latest_night"]
    with casacore_tables.table(paths[0], ack=False) as t:
        assert t.getkeyword("SPECTRAL_WINDOW") == "Table: " + os.path.join(dest, _names()[0], "SPECTRAL_WINDOW")
    beamformer.check_split(path, paths)


def test_publish_failure_keeps_the_previous_set(btable, tmp_path):
    path, _ = btable
    dest = str(tmp_path / "latest_night")
    beamformer.publish(path, dest, stamp="20261209_021500", min_bands=NSPW)
    with casacore_tables.table(path, readonly=False, ack=False) as t:
        t.removerows([0])
    with pytest.raises(ValueError):
        beamformer.publish(path, dest, min_bands=NSPW)
    assert sorted(os.listdir(dest)) == _names("20261209_021500")
    assert not [n for n in os.listdir(str(tmp_path)) if n.startswith("latest_night.")]


def test_publish_restores_the_previous_set_when_the_switch_fails(btable, tmp_path, monkeypatch):
    path, _ = btable
    dest = str(tmp_path / "latest_night")
    beamformer.publish(path, dest, stamp="20261209_021500", min_bands=NSPW)
    rename = os.rename

    def failing_rename(src, dst):
        if ".tmp-" in src:
            raise OSError("rename failed")
        rename(src, dst)

    monkeypatch.setattr(beamformer.os, "rename", failing_rename)
    with pytest.raises(OSError):
        beamformer.publish(path, dest, min_bands=NSPW)
    monkeypatch.undo()
    assert sorted(os.listdir(dest)) == _names("20261209_021500")
    assert not [n for n in os.listdir(str(tmp_path)) if n.startswith("latest_night.")]


def test_publish_removes_what_a_killed_publish_left(btable, tmp_path):
    path, _ = btable
    dest = str(tmp_path / "latest_night")
    stale = [dest + ".tmp-2147483647", dest + ".old-2147483646"]     # no such processes
    alive = dest + f".tmp-{os.getppid()}"                             # a running process's
    for d in stale + [alive]:
        os.makedirs(d)
    beamformer.publish(path, dest, min_bands=NSPW)
    assert sorted(os.listdir(dest)) == _names()
    assert [n for n in os.listdir(str(tmp_path)) if n.startswith("latest_night.")] == [os.path.basename(alive)]


def test_publish_refuses_a_partial_set(btable, tmp_path, capsys):
    path, _ = btable
    dest = str(tmp_path / "latest_night")
    beamformer.publish(path, dest, stamp="20261209_021500", min_bands=NSPW)
    with pytest.raises(beamformer.TooFewBands, match="3 SPWs .*fewer than 15"):
        beamformer.publish(path, dest)                                   # default: all 15 subbands
    assert beamformer.main([path, dest]) == beamformer.EXIT_TOO_FEW_BANDS
    assert capsys.readouterr().out == ""
    assert sorted(os.listdir(dest)) == _names("20261209_021500")
    assert not [n for n in os.listdir(str(tmp_path)) if n.startswith("latest_night.")]


def test_cli(btable, tmp_path, capsys):
    path, _ = btable
    dest = str(tmp_path / "latest_night")
    assert beamformer.main([path, dest, "--min-bands", str(NSPW)]) == 0
    assert sorted(os.listdir(dest)) == _names()
    assert capsys.readouterr().out.split() == [os.path.join(dest, n) for n in
                                               [beamformer.bcal_name(STAMP, b) for b in (18, 23, 27)]]
