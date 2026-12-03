"""casarc.measures_directory: where casacore finds its measures tables (CASARCFILES, ~/.casarc, defaults)."""
from gpu_subband_imaging import casarc


def _data(root):
    for n in casarc.NEEDED:
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.mkdir()                              # casacore tables are directories
    return root


def test_measures_directory_from_casarcfiles_home_or_none(tmp_path, monkeypatch):
    monkeypatch.setattr(casarc, "DEFAULT_DATA", (str(tmp_path / "no_default"),))
    good = _data(tmp_path / "data")
    rc = tmp_path / "rc"
    rc.write_text(f"# casarc\nmeasures.directory: {good}\n")
    empty = tmp_path / "empty_rc"
    empty.write_text("logfile: x\n")
    monkeypatch.setenv("CASARCFILES", f"{empty}:{rc}")
    assert casarc.measures_directory() == str(good)
    monkeypatch.setenv("CASARCFILES", str(empty))                # no entry, no default: none
    assert casarc.measures_directory() is None
    (rc).write_text(f"measures.directory: {tmp_path / 'missing'}\n")
    monkeypatch.setenv("CASARCFILES", str(rc))                   # an entry without the tables
    assert casarc.measures_directory() is None
    monkeypatch.delenv("CASARCFILES")
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".casarc").write_text(f"measures.directory: {good}\n")
    assert casarc.measures_directory() == str(good)
    (tmp_path / ".casarc").unlink()
    monkeypatch.setattr(casarc, "DEFAULT_DATA", (str(good),))    # the compiled-in default
    assert casarc.measures_directory() == str(good)
