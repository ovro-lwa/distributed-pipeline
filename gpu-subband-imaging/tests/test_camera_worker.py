"""The camera-mode band worker (camera/worker.py CameraRun) end to end without a GPU or Julia.

Faked: staging, the prep (a synthetic snapshot written into the slot), the peel (data x 2, PEELED), fpack and the
LST clock (a linear LST so that the stream crosses an LST hour).  Real: the replay source (as fast as possible),
the slot ring, the stream engine and the products engine (child processes with the fake imaging backend and the
fake hour imager; the streaming flagger is TTCalX's on numpy with its stand-in strategy), the camera records and
their derivation, the causal QA, the archive move, the 10-min / 1-h product placement, provenance and metrics.
"""
import json
import logging
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from gpu_subband_imaging import hour_lst, lst, metadata
from gpu_subband_imaging.camera import schedule
from gpu_subband_imaging.camera.source import ReplaySource
from gpu_subband_imaging.camera.worker import CameraRun
from gpu_subband_imaging.config import Config
from gpu_subband_imaging.stages import compress
from gpu_subband_imaging.v3 import fastprep, hourstore, slots
from gpu_subband_imaging.worker import Worker

from test_v3_batch import FakeDaemon
from test_v3_engine import needs_v3_imager
from test_v3_hourstore import CASACORE, IMAGER_SRC
from test_v3_slots import make_snap

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "examples" / "config"
T0 = datetime(2026, 10, 31, 10, 10, 7)
N = 150                                    # 25 min of 10-s snapshots
LST0 = 5.8                                 # the stream starts at LST 05.8h: 12 min of 05h, then 06h


def lst_of(t: datetime) -> float:
    return LST0 + (t - T0).total_seconds() / 3600 * schedule.SIDEREAL_RATE


def stamp(i: int) -> str:
    return f"{(T0 + timedelta(seconds=10 * i)).strftime('%Y%m%d_%H%M%S')}_23MHz"


def fake_prep(raw_ms, bp, xy, badants, chanbin, fix_uvw_mode, sample_rows, min_amplitude, slot, min_nonzero=0.0):
    st = Path(raw_ms).name[:-3]
    i = int((lst.frame_time(st) - T0).total_seconds() // 10)
    snap = make_snap(nant=8, nchan=6, seed=i, stem=st)
    snap.data[0, 0, 0] = 1 + 1j
    snap.data[:, :, :] = np.abs(snap.data) + 0j                    # stable amplitudes
    if i == 40:
        snap.data[:, 3] *= 50                                      # an RFI channel the flagger takes out
    h = slots.write_slot(slot, snap)
    return dict(stats=dict(sampled_values=100, usable_values=90, nonzero_count=80, nonzero_fraction=0.9,
                           median_amplitude=1.0, max_amplitude=9.0),
                slot_written=True, slot_nbytes=h["nbytes"], meta=dict(timings={}), task_wall=0.0, maxrss_mb=1.0,
                pid=os.getpid())


def _config(tmp_path, gpu_env=None, products=None, **camera):
    d = yaml.safe_load((CONFIG / "pipeline.yaml").read_text())
    cam = dict(block=6, window=24, lookahead=6, past_bins=2, history=60, qa_min_history=5, keep_store=True,
               products_gpu=1)
    cam.update(camera)
    genv = dict(PYTHONPATH=IMAGER_SRC or "", GSI_V3_ENGINE_BACKEND="fake", GSI_V3_FAKE_HOUR="1",
                GSI_V3_FAKE_AOFLAG="1", GSI_V3_FAKE_GPU_MEM="1", CUDA_VISIBLE_DEVICES="")
    genv.update(gpu_env or {})
    d.update(date="2026-10-31", bands=[23], layout="lst", lst_hours=[5, 6], run_label="Run_c", sun_cut=False,
             snapshot_phase_centre="lst", stream_hour_images=True, prep="numpy", do_aoflag=False, do_badants=False,
             output_root=str(tmp_path / "out"), data_root=str(tmp_path / "in"), mode="camera", camera=cam,
             imaging=dict(imager="ttcalx", mode="clean", gpu_python=sys.executable, gpu_env=genv),
             hour_imaging=dict(ttcalx_image=str(tmp_path / "bin" / "ttcalx-image"),
                               products=products or ["I-Deep-Taper-Robust-0", "V-Taper-Deep", "I-Taper-10min",
                                                      "V-Taper-10min"],
                               timeout_seconds=300),
             movie=dict(enabled=False),
             v3=dict(prep_inmem="on", peel_io="shm", snapshot_io="shm", hour_source="memory", write_kept_ms=False,
                     spill_dirs=[str(tmp_path / "spill")], lookahead=2, engine_timeout_s=120,
                     engine_start_timeout_s=120, ram_reserve_gb=0.0))
    d["cal"].update(bp=str(tmp_path / "bp"), xy=str(tmp_path / "xy"))
    c = tmp_path / "cfg"
    c.mkdir(exist_ok=True)
    (c / "pipeline.yaml").write_text(yaml.safe_dump(d))
    cl = yaml.safe_load((CONFIG / "cluster.yaml").read_text())
    cl["control"]["state_dir"] = str(tmp_path / "state")
    cl["defaults"].update(work_root=str(tmp_path / "work"), max_feeders=2, zest_recycle_files=0)
    (c / "cluster.yaml").write_text(yaml.safe_dump(cl))
    shutil.copy(CONFIG / "subbands.yaml", c / "subbands.yaml")
    return Config.load(c)


@pytest.fixture
def env(tmp_path, monkeypatch):
    if not CASACORE:
        pytest.skip("needs casacore measures (the rotations)")
    tars = []
    for i in range(N):
        t = tmp_path / "in" / f"{stamp(i)}.ms.tar"
        t.parent.mkdir(parents=True, exist_ok=True)
        t.write_bytes(b"x")
        tars.append(str(t))
    monkeypatch.setattr(Worker, "_stage_cal", lambda self, src: src)
    monkeypatch.setattr(Worker, "_v3_start_pool", lambda self: None)
    monkeypatch.setattr(Worker, "_v3_run", lambda self, fn, *a: fn(*a))
    monkeypatch.setattr(fastprep, "prep_slot_task", fake_prep)
    monkeypatch.setattr(Worker, "lst_hour", lambda self, st: int(lst_of(lst.frame_time(st))) % 24)
    monkeypatch.setattr(schedule, "lst_hours_of", lambda times: [lst_of(t) for t in times])

    def stage(self, tar, d, st):
        ms = d / f"{st}.ms"
        ms.mkdir(parents=True, exist_ok=True)
        return ms
    monkeypatch.setattr(Worker, "_stage", stage)

    def fpack(f, deterministic=False):
        fz = Path(f"{f}.fz")
        shutil.copy(f, fz)
        return fz
    monkeypatch.setattr(compress, "fpack", fpack)
    monkeypatch.setattr(metadata, "software_versions", lambda cfg: {})
    monkeypatch.setenv("GSI_WORKERS", str(REPO / "workers"))
    return SimpleNamespace(tars=tars, tmp=tmp_path)


def _bdir(tmp, group):
    return tmp / "out" / group / "2026-10-31" / "Run_c" / "23MHz"


def _run(env, cfg, daemon=None):
    run = CameraRun(cfg, 23, 0, ReplaySource(env.tars, speed=None))
    d = daemon or FakeDaemon()
    run.w._start_daemon = lambda: d
    return run, run.run(), d


@needs_v3_imager
def test_camera_run_end_to_end(env, caplog):
    tmp = env.tmp
    cfg = _config(tmp)
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, d = _run(env, cfg)
    assert summ["stopped"] is None and summ["pushed"] == N
    n05 = sum(1 for i in range(N) if int(lst_of(T0 + timedelta(seconds=10 * i))) == 5)
    counts = {}
    for g, n in (("05h", n05), ("06h", N - n05)):
        b = _bdir(tmp, g)
        assert len(list((b / "snapshots_clean").glob("*.fits.fz"))) == n
        assert len(list((b / "snapshots").glob("*.fits.fz"))) == n
        prov = json.loads((b / "provenance.json").read_text())
        h = prov["hour"]
        assert h["mode"] == "camera" and h["n_snapshots"] == n and h["status"] == "ok", h.get("errors")
        assert prov["v3"]["mode"] == "camera" and h["flagger"]["key"].startswith("24_6p12+h+P90+L.rollH.95")
        # camera products: 10-min I + V per interval with snapshots, 1-h I + V
        ten_i = sorted((b / "camera" / "I" / "10min").glob("*.fits"))
        ten_v = sorted((b / "camera" / "V" / "10min").glob("*.fits"))
        assert ten_i and len(ten_i) == len(ten_v) and all("-I-Taper-10min-" in p.name for p in ten_i)
        deep = sorted(p.name for p in (b / "camera" / "I" / "deep").iterdir())
        assert len(deep) == 1 and deep[0].startswith("23MHz-I-Deep-Taper-Robust-0-image-")
        assert len(list((b / "camera" / "V" / "deep").iterdir())) == 1
        assert not (b / "I").exists()                             # no archive products without two_stage
        qa = (b / "QA")
        assert (qa / "snapshot_qa_23MHz.csv").exists() and (qa / "camera_qa.jsonl").exists()
        m = json.loads((qa / "23MHz-camera-metrics.json").read_text())
        assert m["latency_s"]["latency"]["n"] == n and m["latency_s"]["pushed->decided"]["n"] == n
        assert m["stage_s"]["gpu:image"] > 0 and m["stage_s"]["gpu:flag_window"] > 0
        mem = m["memory_high_water_GB"]                             # the fake device: the products pool holds 2 GB
        assert mem["products_pool_GB"] == 2.0 and mem["products_device_used_GB"] == 2.5
        counts[g] = len(ten_i)
        # hour mode's 10-min membership and names: the hour's n snapshots split by index (05h: 72, 06h: 78, as the
        # stream ends 13 min into it), <mid> = the middle of each interval's centre times
        stems = sorted(stamp(i) for i in range(N) if int(lst_of(T0 + timedelta(seconds=10 * i))) == int(g[:2]))
        times = [lst.frame_time(x) + timedelta(seconds=5) for x in stems]
        bnd = schedule.interval_bounds(len(stems))
        want = {hour_lst._mid(times[bnd[k]:bnd[k + 1]]) for k in range(6)}
        assert {p.name.split("-")[4] for p in ten_i} == want
        assert all(p.name.endswith(("-image.fits", "-residual.fits", "-model.fits", "-dirty.fits", "-psf.fits"))
                   for p in ten_i)
        if g == "06h":                                              # interval 0 was made for a full-hour count
            assert h["intervals_redone"] >= 1
    assert counts["05h"] == counts["06h"] and counts["05h"] % 6 == 0
    # the archive order follows the stream: the QA rows' reference sizes grow by one per snapshot
    rows = [json.loads(x) for x in (_bdir(tmp, "05h") / "QA" / "camera_qa.jsonl").read_text().splitlines()]
    assert [r["n_ref"] for r in rows] == list(range(1, n05 + 1))
    # the camera records: input flags + planes; derived = the record of the peeled snapshot with the camera mask
    from ttcalx_imager import rotate
    store = Path(json.loads((_bdir(tmp, "05h") / "provenance.json").read_text())["hour"]["store"])
    recs = {r.stem: r for r in hourstore.read_records(store)[2]}
    assert len(recs) == n05
    ra, dec = rotate.parse_phase_centre(lst.phase_centre(5))
    for st in (stamp(3), stamp(40)):
        r = recs[st]
        cam = hourstore.camera_mask(r)
        i = int((lst.frame_time(st) - T0).total_seconds() // 10)
        p = make_snap(nant=8, nchan=6, seed=i, stem=st)
        p.data[0, 0, 0] = 1 + 1j
        p.data[:, :, :] = np.abs(p.data) + 0j
        if i == 40:
            p.data[:, 3] *= 50
        p.data[...] *= 2                                            # the fake peel
        keep = np.flatnonzero(p.antenna1 != p.antenna2)
        p.flag[keep] |= cam[:, :, None]
        ref = hourstore.records_from_snap(p, ra, dec, stem=st, path=f"{st}.ms")
        got = hourstore.derive_record(r, cam)
        for k in ("I", "V", "ok_bits"):
            assert got.arrays[k].tobytes() == ref.arrays[k].tobytes(), (st, k)
        assert got.meta["n"] == ref.meta["n"] and got.meta["zero_frac"] == ref.meta["zero_frac"]
    assert hourstore.camera_mask(recs[stamp(40)])[:, 3].mean() > 0.5        # the RFI channel was flagged
    # clean up: no slot, no work dir; daemon and engines closed
    assert not list(Path("/dev/shm").glob(f"gsi3_{os.getpid()}_*")) and not run.w.work.exists() and d.closed >= 1
    assert "CAMERA_STOP" not in caplog.text and "streaming flagger 24_6p12" in caplog.text
    assert "GPU budget: stream pool" in caplog.text and summ["gpu_budget"]["mode"] == "refuse"
    assert not summ["gpu_budget"]["errors"]


@needs_v3_imager
def test_camera_two_stage_adds_the_archive_products(env):
    tmp = env.tmp
    cfg = _config(tmp, two_stage=True, interval_products=False)
    run, summ, _ = _run(env, cfg)
    assert summ["stopped"] is None
    for g in ("05h", "06h"):
        b = _bdir(tmp, g)
        prov = json.loads((b / "provenance.json").read_text())["hour"]
        ts = prov["two_stage"]
        assert ts["ok"], ts
        assert ts["aoflag"]["engine"] == "fake" and ts["products_s"] > 0
        assert len(list((b / "I" / "deep").glob("23MHz-I-Deep-Taper-Robust-0-image-*.fits"))) == 1
        assert list((b / "I" / "10min").glob("*.fits")) and list((b / "V" / "deep").glob("*.fits"))
        assert not (b / "camera" / "I" / "10min").exists()          # interval_products off
        assert (b / "camera" / "I" / "deep").exists()               # the camera's own 1-h images
    assert not list(Path("/dev/shm").glob(f"gsi_cam_{os.getpid()}_*"))   # the flag buffers are gone


@needs_v3_imager
def test_budget_refusal_stops_the_run_at_the_first_snapshot(env):
    cfg = _config(env.tmp, engine_pool_gb=1e-6, imaging_gpu_gb=0.0)
    run, summ, _ = _run(env, cfg)
    assert summ["pushed"] == 0 and "camera GPU budget" in (summ["stopped"] or "")   # the flagger took none
    assert "engine_pool_gb" in summ["stopped"]


@needs_v3_imager
def test_a_failed_peel_skips_the_snapshot_and_the_stream_goes_on(env):
    tmp = env.tmp
    cfg = _config(tmp)
    run, summ, _ = _run(env, cfg, FakeDaemon(fail=stamp(7)))
    assert summ["stopped"] is None and summ["pushed"] == N - 1
    prov = json.loads((_bdir(tmp, "05h") / "provenance.json").read_text())["hour"]
    assert any(stamp(7) in s for s in prov["skipped_inputs"])
    assert not (_bdir(tmp, "05h") / "snapshots_clean" / f"{lst.clean_name(23, lst.timestamp(stamp(7)))}.fz").exists()


@needs_v3_imager
def test_graceful_stop_finishes_what_is_in_flight(env):
    """SIGTERM (request_stop): no new inputs; the snapshots already fed are decided (flush), imaged and archived,
    and the open hour gets its products."""
    tmp = env.tmp
    cfg = _config(tmp)
    holder = {}

    class StopAfter(ReplaySource):
        def __iter__(self):
            for k, a in enumerate(super().__iter__()):
                if k == 40:
                    holder["run"].request_stop("test")
                yield a

    run = CameraRun(cfg, 23, 0, StopAfter(env.tars, speed=None))
    holder["run"] = run
    d = FakeDaemon()
    run.w._start_daemon = lambda: d
    summ = run.run()
    assert summ["stopped"] is None and summ["stop_request"] == "test"
    n = summ["pushed"]
    assert 40 <= n < N
    b = _bdir(tmp, "05h")
    assert len(list((b / "snapshots_clean").glob("*.fits.fz"))) == n
    h = json.loads((b / "provenance.json").read_text())["hour"]
    assert h["n_snapshots"] == n and h["status"] == "ok"


QA_PHI = 0.6180339887


def qa_rms(i: int) -> float:
    """Pilot V rms of snapshot i (all distinct): quiet for the first 30, then noisier, with outliers.  The causal
    rule (trailing, min_history 5) and hour mode's rule on each LST hour disagree both ways."""
    special = {2: 3.0, 60: 5.0, 100: 4.0, 120: 0.3}       # 2: before the trailing reference exists (hour only)
    if i in special:
        return special[i]
    scale = 0.2 if i < 30 else 1.0                          # i >= 30 near +0.1: high for the quiet reference only
    return 1.0 + scale * (0.2 * ((i * QA_PHI) % 1.0) - 0.1)


def _index(path) -> int:
    import re
    st = re.search(r"(\d{8}_\d{6})", Path(path).name).group(1)
    return int((datetime.strptime(st, "%Y%m%d_%H%M%S") - T0).total_seconds() // 10)


def _products(b):
    """name -> data of the camera 10-min and 1-h products of a band directory."""
    from astropy.io import fits
    out = {}
    for f in sorted((b / "camera").rglob("*.fits")):
        with fits.open(str(f)) as hd:
            out[str(f.relative_to(b))] = np.asarray(hd[0].data).copy()
    return out


@needs_v3_imager
def test_hour_products_use_hour_modes_qa_decision(env, monkeypatch, caplog):
    """Causal and hour-relative QA disagree: the snapshots keep the causal decision (QA rows, camera_qa.jsonl),
    the QA files (hour mode's format), the 1-h images and the final 10-min set get hour mode's decision, and the
    intervals made early with other exclusions are made again (intervals_redone_qa).  The final products equal a
    run whose QA gives hour mode's decision from the start (no QA redo)."""
    from gpu_subband_imaging.camera import qa as cqa
    from gpu_subband_imaging.stages import image as image_stage
    monkeypatch.setattr(image_stage, "v_stats", lambda path, box_r=512: {"rms": qa_rms(_index(path)), "peak": 9.0})
    hour_of = {i: int(lst_of(T0 + timedelta(seconds=10 * i))) for i in range(N)}
    trailing = cqa.TrailingQA(window=360, min_history=5)
    causal = {i for i in range(N) if trailing.decide(qa_rms(i))["rejected"]}
    hour_bad = set()
    for hr in (5, 6):
        idx = [i for i in range(N) if hour_of[i] == hr]
        bad, _, _ = hour_lst.qa_reject([qa_rms(i) for i in idx])
        hour_bad |= {idx[k] for k in bad}
    assert {2} <= hour_bad - causal and causal - hour_bad      # both ways
    runs = {}
    for name in ("camera", "oracle"):
        tmp = env.tmp / name
        tmp.mkdir()
        if name == "oracle":                                   # the causal QA answers with hour mode's decision
            by_rms = {qa_rms(i): i in hour_bad for i in range(N)}
            monkeypatch.setattr(cqa.TrailingQA, "decide", lambda self, rms: dict(
                rejected=by_rms[float(rms)], n_ref=1, median=None, mad_std=None, reason="oracle"))
        cfg = _config(tmp)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="gsi"):
            run = CameraRun(cfg, 23, 0, ReplaySource(env.tars, speed=None))
            run.w._start_daemon = lambda: FakeDaemon()
            summ = run.run()
        assert summ["stopped"] is None and summ["pushed"] == N
        runs[name] = dict(log=caplog.text, b={g: _bdir(tmp, g) for g in ("05h", "06h")})
    cam, ora = runs["camera"], runs["oracle"]
    for g, hr in (("05h", 5), ("06h", 6)):
        b = cam["b"][g]
        idx = [i for i in range(N) if hour_of[i] == hr]
        # QA files: hour mode's format and decision; the causal decision only in camera_qa.jsonl (below)
        import csv as _csv
        rows = list(_csv.DictReader(open(b / "QA" / "snapshot_qa_23MHz.csv")))
        assert list(rows[0]) == ["snapshot_index", "scan_number", "timestamp_utc", "rms_jy_per_beam",
                                 "peak_jy_per_beam", "flagged", "filename"]
        assert [r["flagged"] == "true" for r in rows] == [i in hour_bad for i in idx]
        listed = [ln.split()[4] for ln in (b / "QA" / "pilot_qa_rejected.txt").read_text().splitlines()[1:]]
        assert [_index(f) for f in listed] == [i for i in idx if i in hour_bad]
        # the snapshot QA rows (real-time) stay causal
        jl = [json.loads(x) for x in (b / "QA" / "camera_qa.jsonl").read_text().splitlines()]
        assert [x["rejected"] for x in jl] == [i in causal for i in idx]
        assert [x["rejected_hour"] for x in jl] == [i in hour_bad for i in idx]
        h = json.loads((b / "provenance.json").read_text())["hour"]
        assert h["qa"]["rule"] == "hour" and h["qa"]["rejected"] == len([i for i in idx if i in hour_bad])
        assert h["qa"]["excluded_from_hour"] == h["qa"]["rejected"]
        # the final 10-min and 1-h products: names and contents of the run with hour mode's QA from the start
        got, want = _products(b), _products(ora["b"][g])
        assert got and sorted(got) == sorted(want)
        for k in got:
            assert np.array_equal(got[k], want[k]), (g, k)
        ho = json.loads((ora["b"][g] / "provenance.json").read_text())["hour"]
        assert ho["intervals_redone_qa"] == 0
    h05 = json.loads((cam["b"]["05h"] / "provenance.json").read_text())["hour"]
    assert h05["intervals_redone_qa"] >= 1 and h05["intervals_redone"] >= h05["intervals_redone_qa"]
    assert "the hour-relative QA changed its exclusions" in cam["log"]
    assert "intervals_redone_qa" in cam["log"]


def test_gsi_run_refuses_camera_mode_and_camera_needs_a_band(tmp_path):
    from gpu_subband_imaging import cli
    from test_camera_config import _write
    c = _write(tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["run", "--config", str(c)])
    with pytest.raises(SystemExit, match="--band"):
        cli.main(["camera", "--config", str(c)])


@needs_v3_imager
def test_first_block_shifts_the_block_grid(env):
    """camera.first_block 4: the stream's first block has 4 snapshots, the following ones 6 (and an hour start still
    starts a block): 05h (72 snapshots) has 1 + 11 + 1 blocks instead of 12, 06h 13 either way."""
    for fb, blocks in ((0, 25), (4, 26)):
        tmp = env.tmp / f"fb{fb}"
        tmp.mkdir()
        cfg = _config(tmp, first_block=fb)
        run = CameraRun(cfg, 23, 0, ReplaySource(env.tars, speed=None))
        d = FakeDaemon()
        run.w._start_daemon = lambda: d
        summ = run.run()
        assert summ["stopped"] is None and summ["flagger"]["blocks"] == blocks, (fb, summ["flagger"]["blocks"])


N05 = sum(1 for i in range(N) if int(lst_of(T0 + timedelta(seconds=10 * i))) == 5)


def _prov(tmp, group):
    p = _bdir(tmp, group) / "provenance.json"
    return json.loads(p.read_text())["hour"] if p.exists() else None


@needs_v3_imager
def test_a_failure_before_the_image_request_never_stalls_the_archive(env, monkeypatch):
    """ENOSPC creating one snapshot's work directory (the first step of its imaging): the snapshot is left out,
    its slot comes back, and every later snapshot is still archived in order, so both hours complete."""
    tmp = env.tmp
    cfg = _config(tmp)
    bad = Path(cfg.cluster.work_root) / "camera_23" / stamp(20)
    calls = {"n": 0}
    real_mkdir = Path.mkdir

    def mkdir(self, *a, **kw):
        if self == bad:
            calls["n"] += 1
            if calls["n"] == 2:                              # 1: staging (prep), 2: imaging
                raise OSError(28, "No space left on device", str(self))
        return real_mkdir(self, *a, **kw)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    run, summ, _ = _run(env, cfg)
    assert calls["n"] >= 2 and summ["stopped"] is None and summ["pushed"] == N
    h = _prov(tmp, "05h")
    assert h is not None and h["status"] == "ok" and h["n_snapshots"] == N05 - 1
    assert h["failed_after_flagger"] == [run.w._kept_stem(stamp(20))]
    assert len(list((_bdir(tmp, "05h") / "snapshots_clean").glob("*.fits.fz"))) == N05 - 1
    assert _prov(tmp, "06h")["n_snapshots"] == N - N05
    assert not list(Path("/dev/shm").glob(f"gsi3_{os.getpid()}_*"))


@needs_v3_imager
def test_failed_hour_products_never_wedge_the_hour(env):
    """Every products request fails (the fake hour imager raises): each hour still ends -- QA files, provenance
    with the errors, metrics, the bookkeeping dropped -- and its record file is kept for a remake."""
    tmp = env.tmp
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_HOUR="fail"), keep_store=False)
    run, summ, _ = _run(env, cfg)
    assert summ["stopped"] is None and summ["pushed"] == N
    for g in ("05h", "06h"):
        h = _prov(tmp, g)
        assert h is not None and h["status"] == "errors"
        assert any(e.startswith("hour products I-Deep-Taper-Robust-0: ") and "fake hour failure" in e
                   for e in h["errors"])                     # one error per 1-h product request
        assert (_bdir(tmp, g) / "QA" / "23MHz-camera-metrics.json").exists()
        assert (_bdir(tmp, g) / "QA" / "snapshot_qa_23MHz.csv").exists()
        assert Path(h["store"]).exists()
        assert summ["hours"][g]["status"] == "errors"
    assert run.book.hours == {} and run.hours == {}


@needs_v3_imager
def test_products_engine_is_restarted_and_the_request_made_again(env, caplog):
    """The products engine dies in its first products request (the fake hour imager exits): it is restarted and
    that request is made once more, so every product of both hours is there."""
    tmp = env.tmp
    marker = tmp / "died_once"
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_HOUR=f"die_once:{marker}"))
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, _ = _run(env, cfg)
    assert marker.exists() and summ["stopped"] is None
    assert summ["products_engine_restarts"] == 1 and "CAMERA_PRODUCTS_RETRY" in caplog.text
    for g in ("05h", "06h"):
        h = _prov(tmp, g)
        assert h["status"] == "ok", h["errors"]
        assert len(list((_bdir(tmp, g) / "camera" / "I" / "deep").iterdir())) == 1
        assert len(list((_bdir(tmp, g) / "camera" / "I" / "10min").glob("*-image.fits"))) == 6


@needs_v3_imager
def test_fatal_stop_leaves_the_open_hour_incomplete(env, caplog):
    """The stream engine dies imaging a 06h snapshot: the run stops; the snapshots in flight are failed, not
    counted as alive; 05h (complete before) keeps its products; 06h gets no 10-min / 1-h images under hour mode's
    names -- the interval made before the stop is moved to camera/incomplete/ -- and provenance says incomplete."""
    tmp = env.tmp
    # 132 is decided after the 144th push (block [132, 138) + look-ahead 6), after interval 0 of 06h (72-131)
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_DIE=stamp(132)), keep_store=False)
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, _ = _run(env, cfg)
    assert summ["stopped"] and "stream engine" in summ["stopped"]
    h05 = _prov(tmp, "05h")
    assert h05["status"] == "ok" and len(list((_bdir(tmp, "05h") / "camera" / "I" / "deep").iterdir())) == 1
    b = _bdir(tmp, "06h")
    h = _prov(tmp, "06h")
    assert h["status"] == "incomplete" and "stream engine" in h["incomplete"]["reason"]
    inflight = h["incomplete"]["in_flight"]                   # pushed, never decided
    assert inflight and all(i > 137 for i in map(_index, inflight))
    assert stamp(132) in h["failed_after_flagger"] and set(inflight) <= set(h["failed_after_flagger"])
    assert h["products"] == {} and not (b / "camera" / "I" / "deep").exists()
    assert not list((b / "camera" / "I" / "10min").glob("*.fits"))
    q = h["incomplete"]["quarantined"]
    assert q and all("/camera/incomplete/" in f and Path(f).exists() for f in q)
    assert Path(h["store"]).exists()                             # kept for a remake
    archived = len(list((b / "snapshots_clean").glob("*.fits.fz")))
    assert h["n_snapshots"] == archived and archived + len(h["failed_after_flagger"]) <= N - N05
    assert "CAMERA_HOUR_INCOMPLETE" in caplog.text and run.book.hours == {}


@needs_v3_imager
def test_a_refused_input_is_skipped_and_out_of_memory_retried(env, caplog):
    """The flagger refuses one snapshot (fake: another row layout) and runs out of GPU memory deciding after
    another: the first is skipped like a failed peel, the second succeeds on the engine's retry; the stream goes
    on and both hours end normally."""
    tmp = env.tmp
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_PUSH_BAD=stamp(30), GSI_V3_FAKE_PUSH_OOM=stamp(50)))
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, _ = _run(env, cfg)
    assert summ["stopped"] is None and summ["pushed"] == N - 1
    h = _prov(tmp, "05h")
    assert h["status"] == "ok" and h["n_snapshots"] == N05 - 1
    assert any(x.startswith(f"{stamp(30)}: flagger") for x in h["skipped_inputs"])
    assert "CAMERA_PUSH_REFUSED" in caplog.text and "succeeded on the retry" in caplog.text
    assert _prov(tmp, "06h")["status"] == "ok"


@needs_v3_imager
def test_late_and_duplicate_arrivals_are_dropped(env, caplog):
    """A source that repeats a snapshot and delivers one late: both are dropped before staging (listed in
    skipped_inputs, CAMERA_LATE), so the flagger and the hour bookkeeping see every snapshot once, in time order."""
    tmp = env.tmp
    cfg = _config(tmp)

    class Disorder(ReplaySource):
        def __iter__(self):
            held = None
            for a in super().__iter__():
                if a.stamp == stamp(12):
                    held = a                                     # delivered late, after 14
                    continue
                yield a
                if a.stamp == stamp(10):
                    yield a                                      # a duplicate
                if a.stamp == stamp(14):
                    yield held

    run = CameraRun(cfg, 23, 0, Disorder(env.tars, speed=None))
    run.w._start_daemon = lambda: FakeDaemon()
    with caplog.at_level(logging.INFO, logger="gsi"):
        summ = run.run()
    assert summ["stopped"] is None and summ["pushed"] == N - 1
    h = _prov(tmp, "05h")
    assert h["status"] == "ok" and h["n_snapshots"] == N05 - 1
    late = [x for x in h["skipped_inputs"] if "late or duplicate" in x]
    assert sorted(x.split(":")[0] for x in late) == [stamp(10), stamp(12)]
    assert caplog.text.count("CAMERA_LATE") == 2


@needs_v3_imager
def test_a_restart_sweeps_the_earlier_runs_files_of_its_first_hour(env, caplog):
    """Files of an earlier run of 05h (a crash in the middle of the hour): its camera 10-min image is moved to
    camera/superseded/ and its record file (lock of a dead process) replaced, so 05h's camera products and
    records are this run's only."""
    tmp = env.tmp
    cfg = _config(tmp)
    run = CameraRun(cfg, 23, 0, ReplaySource(env.tars, speed=None))
    run.w._start_daemon = lambda: FakeDaemon()
    b = _bdir(tmp, "05h")
    stale = b / "camera" / "I" / "10min" / "23MHz-I-Taper-10min-20261031_100000-image.fits"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    store = run._store_dir() / "23MHz-2026-10-31-05h.gsiv"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"old records")
    Path(f"{store}.lock").write_text(json.dumps(dict(pid=2 ** 22 + 7, host=os.uname().nodename)))
    with caplog.at_level(logging.INFO, logger="gsi"):
        summ = run.run()
    assert summ["stopped"] is None
    assert not stale.exists()
    moved = list((b / "camera" / "superseded").glob("*/I/10min/" + stale.name))
    assert len(moved) == 1 and moved[0].read_bytes() == b"old"
    assert {_index(p) for p in (b / "camera" / "I" / "10min").glob("*-image.fits")} <= set(range(N05))
    assert _prov(tmp, "05h")["status"] == "ok"
    assert len(hourstore.read_records(store)[2]) == N05
    assert "CAMERA_STALE_STORE" in caplog.text and "CAMERA_STALE_PRODUCTS" in caplog.text


@needs_v3_imager
def test_a_record_file_written_by_a_live_process_stops_the_run(env):
    """Another live process on this node holds 05h's record file (a second worker of the band): the run stops
    at the hour's first snapshot instead of deleting it."""
    import subprocess
    tmp = env.tmp
    cfg = _config(tmp)
    run = CameraRun(cfg, 23, 0, ReplaySource(env.tars, speed=None))
    run.w._start_daemon = lambda: FakeDaemon()
    store = run._store_dir() / "23MHz-2026-10-31-05h.gsiv"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"records of another worker")
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        Path(f"{store}.lock").write_text(json.dumps(dict(pid=other.pid, host=os.uname().nodename)))
        summ = run.run()
    finally:
        other.kill()
        other.wait()
    assert summ["stopped"] and "is being written by pid" in summ["stopped"]
    assert store.read_bytes() == b"records of another worker"


FAKE_WORKER = """
import os, signal, sys, time
out = sys.argv[1]


def term(*_):
    open(out + ".term", "w").write(str(os.getpid()))
    print("worker: graceful stop", flush=True)
    sys.exit(0)


signal.signal(signal.SIGTERM, term)
print("worker: started", flush=True)
open(out + ".pid", "w").write(str(os.getpid()))
time.sleep(60)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bash >= 4 launcher")
def test_run_camera_sh_hands_sigterm_to_the_worker(tmp_path):
    """workers/run_camera.sh: the worker replaces the launcher (same pid), so SIGTERM to the launcher is the
    worker's graceful stop, and its output reaches the log (before: the shell died and the worker ran on)."""
    import signal
    import subprocess
    import time as _time
    from test_camera_config import _write
    cfg = _write(tmp_path)
    shim = tmp_path / "shim"
    shim.mkdir()
    out = tmp_path / "w"
    (tmp_path / "fake_worker.py").write_text(FAKE_WORKER)
    py = shim / "python"
    py.write_text(f"""#!/bin/bash
if [ "$1" = "-m" ] && [ "$2" = "gpu_subband_imaging.camera.worker" ]; then
    exec "{sys.executable}" "{tmp_path / 'fake_worker.py'}" "{out}"
fi
exec "{sys.executable}" "$@"
""")
    py.chmod(0o755)
    conda = tmp_path / "conda.sh"
    conda.write_text("conda() { :; }\n")
    env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}", GSI_CONDA_SH=str(conda), GSI_TASKSET_CPUS="",
               GSI_JULIA_BIN=str(shim))
    p = subprocess.Popen(["bash", str(REPO / "workers" / "run_camera.sh"), "0", str(cfg), "23"], env=env,
                         start_new_session=True)
    pidf = Path(f"{out}.pid")
    try:
        t0 = _time.time()
        while not pidf.exists() and _time.time() - t0 < 60 and p.poll() is None:
            _time.sleep(0.2)
        assert pidf.exists(), "the fake worker did not start"
        _time.sleep(0.5)
        p.send_signal(signal.SIGTERM)
        rc = p.wait(timeout=30)
        assert Path(f"{out}.term").exists(), "the worker never got SIGTERM"
        assert rc == 0 and int(pidf.read_text()) == p.pid
        logs = list((tmp_path / "out" / "_logs").rglob("camera-23-*.log"))
        assert len(logs) == 1
        t0 = _time.time()
        while "graceful stop" not in logs[0].read_text() and _time.time() - t0 < 10:
            _time.sleep(0.2)
        assert "worker: started" in logs[0].read_text() and "graceful stop" in logs[0].read_text()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        if pidf.exists():                                   # an orphaned worker (the bug): its exact pid
            wpid = int(pidf.read_text())
            if wpid != p.pid:
                try:
                    os.kill(wpid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def test_gsi_camera_execs_the_launcher(tmp_path, monkeypatch):
    """`gsi camera` becomes workers/run_camera.sh (exec, no child process left behind on a signal)."""
    from gpu_subband_imaging import cli
    from test_camera_config import _write
    c = _write(tmp_path)
    seen = {}

    def execv(path, argv):
        seen.update(path=path, argv=list(argv))
        raise SystemExit(0)
    monkeypatch.setattr(os, "execv", execv)
    monkeypatch.setenv("GSI_WORKER_SH", str(REPO / "workers" / "run_worker.sh"))
    with pytest.raises(SystemExit):
        cli.main(["camera", "--config", str(c), "--band", "23", "--gpu", "1", "--products-gpu", "0"])
    assert seen["path"] == str(REPO / "workers" / "run_camera.sh")
    assert seen["argv"] == [seen["path"], "1", str(c), "23", "--products-gpu", "0"]


@needs_v3_imager
def test_fatal_stop_removes_the_two_stage_flag_buffer(env):
    """Two-stage with a fatal stop in 06h: 06h never ends, and its /dev/shm flag buffer goes at the teardown."""
    tmp = env.tmp
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_DIE=stamp(132)), two_stage=True, interval_products=False)
    run, summ, _ = _run(env, cfg)
    assert summ["stopped"] and _prov(tmp, "06h")["status"] == "incomplete"
    assert _prov(tmp, "05h")["two_stage"]["ok"]
    assert not list(Path("/dev/shm").glob(f"gsi_cam_{os.getpid()}_*"))


@needs_v3_imager
def test_both_engines_on_one_gpu_are_refused_unless_allowed(env):
    """products_gpu -1 (the stream's GPU): refused before anything starts; camera.allow_shared_gpu runs it."""
    tmp = env.tmp
    (tmp / "a").mkdir()
    (tmp / "b").mkdir()
    run, summ, _ = _run(env, _config(tmp / "a", products_gpu=-1))
    assert summ["pushed"] == 0 and "would share GPU 0" in (summ["stopped"] or "")
    assert "camera.allow_shared_gpu" in summ["stopped"]
    run, summ, _ = _run(env, _config(tmp / "b", products_gpu=0, allow_shared_gpu=True))
    assert summ["stopped"] is None and summ["pushed"] == N
    assert summ["gpu_budget"]["products_GB"] > 0                # the shared GPU's budget counts the products engine


@needs_v3_imager
def test_a_failed_image_is_made_once_more_and_its_mask_freed(env, monkeypatch, caplog):
    """A snapshot whose image fails (every time) is made once more, then left out; one that fails before its
    image request (ENOSPC) too: the engine holds no mask of either at the end."""
    tmp = env.tmp
    cfg = _config(tmp, gpu_env=dict(GSI_V3_FAKE_FAIL=stamp(25)))
    bad = Path(cfg.cluster.work_root) / "camera_23" / stamp(20)
    calls = {"n": 0}
    real_mkdir = Path.mkdir

    def mkdir(self, *a, **kw):
        if self == bad:
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError(28, "No space left on device", str(self))
        return real_mkdir(self, *a, **kw)
    monkeypatch.setattr(Path, "mkdir", mkdir)
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, _ = _run(env, cfg)
    assert summ["stopped"] is None
    h = _prov(tmp, "05h")
    assert sorted(h["failed_after_flagger"]) == [stamp(20), stamp(25)] and h["n_snapshots"] == N05 - 2
    assert f"image {stamp(25)} failed" in caplog.text and "made once more" in caplog.text
    assert summ["flagger"]["waiting_masks"] == 0


def test_a_failed_interval_remake_keeps_the_earlier_files(env, monkeypatch):
    """An interval made again at the end of the hour: the new files are written apart and renamed into place, so
    a failed remake leaves the earlier files (and lists them); a successful one replaces them and removes the
    earlier files it does not overwrite."""
    from gpu_subband_imaging.camera.schedule import Hour, Interval
    from gpu_subband_imaging.camera.worker import HourState
    run = CameraRun(_config(env.tmp), 23, 0, ReplaySource([], speed=None))
    b = env.tmp / "band"
    old = [b / "camera" / "I" / "10min" / f"23MHz-I-Taper-10min-20261031_101500-{k}.fits" for k in ("image", "psf")]
    for f in old:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"old")
    h = HourState("05h", 5, b, b / "store.gsiv")
    h.intervals[1] = [str(f) for f in old]
    run.hours["05h"] = h
    hour = Hour("05h", 5, T0, T0 + timedelta(hours=1))
    iv = Interval(1, [stamp(i) for i in range(12, 24)], final=True, replaces=True)

    def fail(*a, **kw):
        raise RuntimeError("products engine: out of time")
    monkeypatch.setattr(run, "_run_products", fail)
    with pytest.raises(RuntimeError):
        run._interval_products(hour, iv)
    assert all(f.read_bytes() == b"old" for f in old) and h.intervals[1] == [str(f) for f in old]
    new = old[0].with_name("23MHz-I-Taper-10min-20261031_101600-image.fits")

    def ok(*a, **kw):
        new.write_bytes(b"new")
        return [str(new), str(old[1])]
    monkeypatch.setattr(run, "_run_products", ok)
    run._interval_products(hour, iv)
    assert not old[0].exists() and old[1].exists() and new.read_bytes() == b"new"
    assert h.intervals[1] == [str(new), str(old[1])]



def _spy_requests(monkeypatch):
    """Record every products-engine request of CameraRun (op, kwargs, reply)."""
    calls = []
    orig = CameraRun._products_request

    def spy(self, op, timeout, **kw):
        r = orig(self, op, timeout, **kw)
        calls.append((op, kw, r))
        return r
    monkeypatch.setattr(CameraRun, "_products_request", spy)
    return calls


def _argv_products(argv):
    return argv[argv.index("--products") + 1].split(",")


@needs_v3_imager
def test_two_stage_qa_is_hour_modes_on_the_whole_hour_flags(env, caplog, monkeypatch):
    """camera.two_stage_qa exact (default): the two-stage products leave out hour mode's rejections on every
    snapshot's pilot V statistics with the whole-hour flags (camera_vqa on its record), and the QA files
    (QA/snapshot_qa_<band>MHz.csv, pilot_qa_rejected.txt) are then hour mode's files (hour_lst.write_qa, byte for
    byte) on those values: the decision the archive products in I/, V/ were made with.  QA/camera_qa.jsonl keeps
    the camera's decisions; provenance lists the stems each rule rejected (two-stage, camera hour-relative,
    causal).  two_stage_qa camera: the camera products' hour-relative rejections, and the QA files keep them."""
    import csv as _csv
    calls = _spy_requests(monkeypatch)
    for mode in ("exact", "camera"):
        tmp = env.tmp / mode
        tmp.mkdir()
        cfg = _config(tmp, two_stage=True, two_stage_qa=mode)
        calls.clear()
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="gsi"):
            run, summ, _ = _run(env, cfg)
        assert summ["stopped"] is None
        vqa = {st: (r["rms"][st], r["peak"][st]) for op, kw, r in calls if op == "camera_vqa" for st in kw["stems"]}
        stem_of = {lst.timestamp(st): st for st in vqa}
        for g in ("05h", "06h"):
            h = _prov(tmp, g)
            ts = h["two_stage"]
            assert h["status"] == "ok" and ts["ok"], ts
            q = ts["qa"]
            assert q["rule"] == "hour" and q["rejected"] == len(q["rejected_stems"])
            assert q["excluded"] == q["rejected_stems"]
            assert q["camera_rejected_stems"] == h["qa"]["rejected_stems"]
            assert q["causal_rejected_stems"] == h["qa"]["rejected_causal_stems"]
            assert len(list((_bdir(tmp, g) / "I" / "deep").glob("23MHz-I-Deep-Taper-Robust-0-image-*.fits"))) == 1
            assert list((_bdir(tmp, g) / "I" / "10min").glob("*.fits"))
            m = json.loads((_bdir(tmp, g) / "QA" / "23MHz-camera-metrics.json").read_text())
            qa_dir = _bdir(tmp, g) / "QA"
            cam = [json.loads(x) for x in (qa_dir / "camera_qa.jsonl").read_text().splitlines()]
            assert len(cam) == h["n_snapshots"]
            # the camera's decisions stay in camera_qa.jsonl
            assert sorted(lst.timestamp(st) for st in q["camera_rejected_stems"]) == \
                [r["ts"] for r in cam if r["rejected_hour"]]
            rows = list(_csv.DictReader(open(qa_dir / f"snapshot_qa_23MHz.csv")))
            assert len(rows) == h["n_snapshots"]
            flagged = [r["filename"] for r in rows if r["flagged"] == "true"]
            if mode == "exact":
                assert "whole-hour" in q["statistics"] and ts["qa_s"] > 0 and m["stage_s"]["gpu:two_stage_qa"] > 0
                assert h["qa"]["files_decision"] == "two_stage"
                # hour mode's files on the two-stage values, byte for byte
                want = [dict(ts=r["ts"], rms=vqa[stem_of[r["ts"]]][0], peak=vqa[stem_of[r["ts"]]][1],
                             file=lst.pilot_name(23, r["ts"])) for r in cam]
                ref = tmp / f"ref_{g}"
                ref.mkdir()
                bad, qs = hour_lst.write_qa(ref, 23, want)
                for f in ("snapshot_qa_23MHz.csv", "pilot_qa_rejected.txt"):
                    assert (qa_dir / f).read_bytes() == (ref / f).read_bytes(), f
                assert sorted(stem_of[t] for t in bad) == q["rejected_stems"]
                assert flagged == [lst.pilot_name(23, lst.timestamp(st)) for st in q["rejected_stems"]]
                assert q["median"] == qs["median_rms"] and q["mad_std"] == qs["mad_std_rms"]
                assert any(float(r["rms_jy_per_beam"]) != c["rms"] for r, c in zip(rows, cam))   # replaced
                assert not list(qa_dir.glob("two_stage_qa_*"))
            else:
                assert "camera snapshots" in q["statistics"] and q["rejected_stems"] == q["camera_rejected_stems"]
                assert "gpu:two_stage_qa" not in m["stage_s"] and h["qa"]["files_decision"] == "camera"
                assert flagged == [lst.pilot_name(23, lst.timestamp(st)) for st in q["camera_rejected_stems"]]
                assert [float(r["rms_jy_per_beam"]) for r in rows] == [c["rms"] for c in cam]
        assert not list(Path("/dev/shm").glob(f"gsi_cam_{os.getpid()}_*"))


@needs_v3_imager
def test_hour_end_work_is_one_request_per_image_product(env, monkeypatch, caplog):
    """The camera's 1-h products and two-stage are one products request per image product (an I image with its
    V) and per 10-min interval, so a real-time request waits for one of them at most: two-stage makes each of hour
    mode's 6 intervals on its own (hour mode's membership and names in I/10min, V/10min) and each 1-h product;
    the real-time waits are in the metrics and the run summary."""
    calls = _spy_requests(monkeypatch)
    tmp = env.tmp
    cfg = _config(tmp, two_stage=True, products=["I-Deep-Taper-Robust-0", "I-Deep-NoTaper-Robust-0", "V-Taper-Deep",
                                                 "I-Taper-10min", "V-Taper-10min"])
    with caplog.at_level(logging.INFO, logger="gsi"):
        run, summ, _ = _run(env, cfg)
    assert summ["stopped"] is None and set(summ["products_wait_max_s"]) == {"interval", "hour"}
    assert "measures_directory" in summ
    for g in ("05h", "06h"):
        h = _prov(tmp, g)
        assert h["status"] == "ok" and h["two_stage"]["ok"], h["two_stage"]
        store = h["store"]
        reqs = [(kw, r) for op, kw, r in calls if op == "camera_products" and kw["store"] == store]
        cam_hour = [kw for kw, _ in reqs if kw["mask"] == "camera" and not kw["single_interval"]]
        assert [_argv_products(kw["argv"]) for kw in cam_hour] == [["I-Deep-Taper-Robust-0", "V-Taper-Deep"],
                                                                   ["I-Deep-NoTaper-Robust-0"]]
        ts = [kw for kw, _ in reqs if kw["mask"] != "camera"]
        ts_10 = [kw for kw in ts if kw["single_interval"]]
        ts_deep = [kw for kw in ts if not kw["single_interval"]]
        assert [_argv_products(kw["argv"]) for kw in ts_deep] == [["I-Deep-Taper-Robust-0", "V-Taper-Deep"],
                                                                  ["I-Deep-NoTaper-Robust-0"]]
        n = h["n_snapshots"]
        assert all(len(kw["stems"]) == n for kw in ts_deep)
        assert len(ts_10) == 6 and all(_argv_products(kw["argv"]) == ["I-Taper-10min", "V-Taper-10min"]
                                       for kw in ts_10)
        b = schedule.interval_bounds(n, 6)
        all_stems = ts_deep[0]["stems"]
        assert [kw["stems"] for kw in ts_10] == [all_stems[b[k]:b[k + 1]] for k in range(6)]
        assert all(set(kw["mask"]["whole_hour"]["index"]) == set(kw["stems"]) for kw in ts)
        # hour mode's 10-min names: the middle of each interval's snapshot centre times (hour_lst.place_products)
        times = [lst.frame_time(st) + timedelta(seconds=5) for st in all_stems]
        want = {hour_lst._mid(times[b[k]:b[k + 1]]) for k in range(6)}
        for pol in ("I", "V"):
            got = {p.name.split("-")[4] for p in (_bdir(tmp, g) / pol / "10min").glob(f"23MHz-{pol}-Taper-10min-*")}
            assert got == want, (pol, got, want)
        assert h["two_stage"]["steps"] == 1 + -(-n // 60) + 1 + 6 + 2
        m = json.loads((_bdir(tmp, g) / "QA" / "23MHz-camera-metrics.json").read_text())
        assert m["products_wait_s"]["hour"]["n"] == 1
    assert "phase=wait-interval-" in caplog.text and "phase=two_stage elapsed" in caplog.text
