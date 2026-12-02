import time

from ovro_fastcal.pipeline import FitsWatcher


def test_fits_watcher_submits_finished_files(tmp_path):
    seen = []
    w = FitsWatcher([str(tmp_path)], seen.append, interval=0.05)
    w.start()
    (tmp_path / "a-image.fits").write_bytes(b"x" * 10)
    (tmp_path / "b.txt").write_bytes(b"x")
    time.sleep(0.3)
    w.stop()
    assert seen == [str(tmp_path / "a-image.fits")]


def test_prepared_state_round_trip(tmp_path):
    import json

    import numpy as np

    from ovro_fastcal import pipeline
    d = tmp_path / "18MHz_data"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"calibrated": False}))
    sb = {"ms": str(tmp_path / "18MHz.ms"), "files": ["a.ms", "b.ms"], "solve_dir": "s", "data_dir": str(d),
          "n_rows_antflag": 3, "timings": {"build": 1.0}, "freqs": np.array([1.0, 2.0]), "times": np.array([5.0])}
    pipeline.save_prepared(str(tmp_path), [sb], [29, 37], "fallback", 12.5)

    class NoPool:
        def map(self, *a):
            raise AssertionError("nothing to restore")

    rec = pipeline.load_prepared(str(tmp_path), NoPool())
    assert rec["bad_antennas"] == [29, 37] and rec["t_flagdata"] == 12.5
    got = rec["subbands"][0]
    assert got["files"] == ["a.ms", "b.ms"] and np.array_equal(got["freqs"], [1.0, 2.0])


def test_wait_bad_antennas(tmp_path):
    import threading

    import pytest

    from ovro_fastcal import pipeline
    path = str(tmp_path / "bad.json")
    threading.Timer(0.2, pipeline._write_json_atomic, (path, {"bad_antennas": [29, 37]})).start()
    assert pipeline.wait_bad_antennas(path, timeout=5, poll=0.01) == [29, 37]
    pipeline._write_json_atomic(path, {"error": "RuntimeError: etcd"})
    with pytest.raises(RuntimeError):
        pipeline.wait_bad_antennas(path, timeout=1)
    with pytest.raises(TimeoutError):
        pipeline.wait_bad_antennas(str(tmp_path / "never.json"), timeout=0.1)


def test_scratch_cleaner(tmp_path):
    from ovro_fastcal import pipeline
    dirs = [tmp_path / n for n in ("a", "b")]
    for d in dirs:
        (d / "x").mkdir(parents=True)
    off = pipeline.ScratchCleaner(enabled=False)
    off.remove([str(dirs[0])])
    off.close()
    assert dirs[0].exists()
    on = pipeline.ScratchCleaner(enabled=True)
    on.remove([str(d) for d in dirs] + [None])
    on.close()
    assert not any(d.exists() for d in dirs)


def test_records_before_the_log_file_reach_it(tmp_path):
    import logging

    from ovro_fastcal import pipeline
    pkg = logging.getLogger("ovro_fastcal")
    buf = pipeline.RecordBuffer()
    pkg.addHandler(buf)
    try:
        logging.getLogger("ovro_fastcal.pipeline").warning("ERROR: anthealth.get_badants failed")
    finally:
        pkg.removeHandler(buf)
    prod = logging.getLogger("OVRO_Pipeline")
    fh = logging.FileHandler(tmp_path / "pipeline.log")
    console = logging.StreamHandler()
    prod.addHandler(fh)
    prod.addHandler(console)
    try:
        pipeline.write_to_production_log(buf.records)
    finally:
        prod.removeHandler(fh)
        prod.removeHandler(console)
        fh.close()
    assert "ERROR: anthealth.get_badants failed" in (tmp_path / "pipeline.log").read_text()
