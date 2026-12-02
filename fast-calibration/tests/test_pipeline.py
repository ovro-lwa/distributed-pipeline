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
