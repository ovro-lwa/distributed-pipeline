"""Tests of the arrival watcher (ovro_fastcal.arrival)."""
from __future__ import annotations

import importlib.util
import io
import os
import tarfile
from datetime import datetime
from pathlib import Path

import pytest

from ovro_fastcal import arrival

SCHEDULER = Path(__file__).resolve().parents[2] / "gpu-subband-imaging" / "scripts" / "run_daily_cal_lst.py"
DATE = "2026-12-02"


def _scheduler():
    if not SCHEDULER.is_file():
        pytest.skip("run_daily_cal_lst.py not in this checkout")
    spec = importlib.util.spec_from_file_location("run_daily_cal_lst", SCHEDULER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_tar(path: Path, payload: bytes = b"x" * 3000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tf:
        info = tarfile.TarInfo(name=path.name[:-4] + "/table.dat")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))


def _name(band: int, hh: int, mm: int, ss: int, kind: str = ".ms.tar") -> str:
    return f"20261202_{hh:02d}{mm:02d}{ss:02d}_{band}MHz{kind}"


def _synthetic_archive(root: Path) -> None:
    """Files around t0 = 02:59:30, across the hour boundary, with distractors."""
    layout = {
        18: [(2, 59, 20), (2, 59, 30), (2, 59, 40), (2, 59, 50), (3, 0, 0), (3, 0, 10), (3, 0, 20)],
        23: [(2, 59, 31), (3, 0, 1), (3, 0, 11)],                          # fewer than 6
        27: [(2, 58, 0), (2, 59, 29)],                                     # all before t0
        32: [(3, 0, 5), (3, 0, 15), (3, 0, 25), (3, 0, 35), (3, 0, 45), (3, 0, 55), (3, 1, 5)],
    }
    for band, stamps in layout.items():
        for i, (hh, mm, ss) in enumerate(stamps):
            kind = ".ms" if (band == 32 and i % 2) else ".ms.tar"
            p = root / f"{band}MHz" / DATE / f"{hh:02d}" / _name(band, hh, mm, ss, kind)
            if kind == ".ms":
                p.mkdir(parents=True)
                (p / "table.dat").write_bytes(b"t")
            else:
                _write_tar(p)
    for band in (18, 32):
        (root / f"{band}MHz" / DATE / "02").mkdir(parents=True, exist_ok=True)
        (root / f"{band}MHz" / DATE / "02" / "notes.txt").write_text("x")
    (root / "36MHz" / DATE / "02").mkdir(parents=True)


@pytest.mark.parametrize("t0", [datetime(2026, 12, 2, 2, 59, 30), datetime(2026, 12, 2, 3, 0, 0),
                                datetime(2026, 12, 2, 2, 0, 0)])
def test_select_files_matches_scheduler(tmp_path, t0):
    sched = _scheduler()
    _synthetic_archive(tmp_path)
    bands = [18, 23, 27, 32, 36, 41]
    assert arrival.select_files(str(tmp_path), DATE, t0, bands, 6) == \
        sched.select_files(str(tmp_path), DATE, t0, bands, 6)


def test_bands_match_scheduler():
    assert list(arrival.BANDS) == _scheduler().BANDS


def test_looks_complete(tmp_path):
    full = tmp_path / "20261202_020900_55MHz.ms.tar"
    _write_tar(full)
    assert arrival.looks_complete(full)
    cut = tmp_path / "20261202_020910_55MHz.ms.tar"
    cut.write_bytes(full.read_bytes()[:2048])
    assert not arrival.looks_complete(cut)
    ms = tmp_path / "20261202_020920_55MHz.ms"
    ms.mkdir()
    assert not arrival.looks_complete(ms)
    (ms / "table.dat").write_bytes(b"t")
    assert arrival.looks_complete(ms)


def test_watcher_calls_back_per_completed_subband(tmp_path):
    t0 = datetime(2026, 12, 2, 2, 9, 0)
    for band in (55, 64):
        for k in range(6):
            _write_tar(tmp_path / f"{band}MHz" / DATE / "02" / _name(band, 2, 9, 10 * k))
    partial = tmp_path / "64MHz" / DATE / "02" / _name(64, 2, 9, 50)
    data = partial.read_bytes()
    partial.write_bytes(data[:1024])                        # still being written
    calls = []
    w = arrival.ArrivalWatcher(str(tmp_path), DATE, t0, lambda b, f: calls.append((b, f)),
                               bands=[55, 64], poll_seconds=0, stable_polls=2)
    assert w.poll() == [] and w.poll() == []                # sizes recorded, then stable once
    assert w.poll() == [55]
    assert calls[0][0] == 55 and len(calls[0][1]) == 6
    partial.write_bytes(data)
    assert w.poll() == [] and w.poll() == []
    assert w.poll() == [64]
    assert w.done() and w.run() == {55: calls[0][1], 64: calls[1][1]}
    assert len(calls) == 2


def test_watcher_requires_only_bands_with_a_date_directory(tmp_path):
    t0 = datetime(2026, 12, 2, 2, 9, 0)
    for k in range(6):
        _write_tar(tmp_path / "55MHz" / DATE / "02" / _name(55, 2, 9, 10 * k))
    w = arrival.ArrivalWatcher(str(tmp_path), DATE, t0, lambda b, f: None, bands=[55, 64],
                               poll_seconds=0, stable_polls=1)
    assert w.expected_bands() == [55]
    assert w.run() == {55: sorted((tmp_path / "55MHz" / DATE / "02").iterdir())}


def test_stage_files_extracts_tars(tmp_path):
    src = tmp_path / "a" / _name(55, 2, 9, 0)
    _write_tar(src)
    assert arrival.stage_files([src], tmp_path / "dest") == 1
    assert (tmp_path / "dest" / src.name[:-4] / "table.dat").is_file()


def test_replay_and_production_timing():
    arrivals = {55: [100.0, 110.0, 161.0], 64: [100.0, 199.5]}
    ready = arrival.replay_ready_times(arrivals, poll_seconds=5.0, stable_polls=2, first_poll=0.0)
    assert ready == {55: 175.0, 64: 210.0}
    assert arrival.production_start_time(199.5, 600, 300, first_poll=50.0) == 950.0
    assert arrival.production_start_time(100.0, 600, 300, first_poll=1000.0) == 1000.0


def test_file_mtimes(tmp_path):
    p = tmp_path / "f.ms.tar"
    _write_tar(p)
    os.utime(p, (1000.0, 1234.0))
    assert arrival.file_mtimes({55: [p]}) == {55: [1234.0]}


def test_staged_name():
    from ovro_fastcal.arrival import staged_name
    assert staged_name("/x/20261202_020908_18MHz.ms.tar") == "20261202_020908_18MHz.ms"
    assert staged_name("/x/20261202_020908_18MHz.ms/") == "20261202_020908_18MHz.ms"
