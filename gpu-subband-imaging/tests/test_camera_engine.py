"""The engine's camera ops with the fake backend (no GPU): camera_open / camera_push / camera_flush, image_slot
{camera: true} (the decided mask on a copy of the flags, the input-flag record + planes in a keyed store),
store_close, camera_products, and the error replies."""
import numpy as np
import pytest

from gpu_subband_imaging.v3 import engine_client, hourstore, slots

from test_v3_engine import _client, _peeled_slot, _req, needs_v3_imager

STEMS = [f"20261031_1017{s:02d}_23MHz" for s in (9, 19, 29)]
CFG = dict(block=1, window=2, lookahead=1, past_bins=0, history=10, persist_frac=0.0, lane="off", store="float32")


@needs_v3_imager
def test_camera_push_decide_image_and_record(tmp_path):
    c = _client(GSI_V3_FAKE_HOUR="1")
    try:
        r = c.request("camera_open", config=CFG)
        assert r["backend"] == "numpy" and r["key"].startswith("2_1+h")
        snaps = [_peeled_slot(tmp_path / f"s{i}", seed=i, stem=st) for i, st in enumerate(STEMS)]
        r0 = c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        assert r0["decided"] == [] and r0["pending"] == 1
        r1 = c.request("camera_push", slot=str(tmp_path / "s1"), stem=STEMS[1])
        assert [d["stem"] for d in r1["decided"]] == [STEMS[0]] and r1["decided"][0]["lookahead"] == 1
        # an undecided snapshot cannot be imaged in camera mode
        with pytest.raises(engine_client.EngineError, match="no final camera mask"):
            c.request("image_slot", timeout=60, **_req(tmp_path / "s1", tmp_path / "img1", STEMS[1], camera=True,
                                                       store_key="05h", record=False))
        store = tmp_path / "h05.gsiv"
        c.request("store_open", key="05h", path=str(store), backend="memmap", header=dict(mode="iv", band=23))
        r = c.request("image_slot", timeout=60, **_req(tmp_path / "s0", tmp_path / "img0", STEMS[0], camera=True,
                                                       store_key="05h"))
        assert r["status"] == "ok" and r["record"]["stem"] == STEMS[0]
        c.request("camera_push", slot=str(tmp_path / "s2"), stem=STEMS[2])
        rf = c.request("camera_flush")
        assert [d["stem"] for d in rf["decided"]] == [STEMS[2]]
        info = c.request("camera_info")
        assert info["flagger"]["pushed"] == 3 and info["flagger"]["decided"] == 3
        assert c.request("store_close", key="05h")["closed"]
        # the record holds the input flags + the camera planes; the slot itself still has its input flags
        rec = hourstore.read_records(store)[2][0]
        assert set(hourstore.CAMERA_PLANES) <= set(rec.arrays)
        ref = hourstore.records_from_snap(snaps[0], stem=STEMS[0], path=f"/kept/{STEMS[0]}.ms")
        assert rec.arrays["ok_bits"].tobytes() == ref.arrays["ok_bits"].tobytes()
        assert np.array_equal(slots.view_slot(tmp_path / "s0", writable=False).flag, snaps[0].flag)
        # camera products from the store: one interval of the fake hour imager
        out = tmp_path / "prod" / "23MHz"
        r = c.request("camera_products", timeout=120, store=str(store), stems=[STEMS[0]],
                      argv=["--band", "23", "--out", str(out), "--products", "I-Taper-10min,V-Taper-10min",
                            "--lst-hour", "5", "--qa", "none"], single_interval=True, mask="camera")
        assert r["status"] == "ok" and r["n_loaded"] == 1
        assert (tmp_path / "prod" / "23MHz-I-Taper-10min-image.fits").exists()
        assert (tmp_path / "prod" / "23MHz-V-Taper-10min-image.fits").exists()
    finally:
        c.close()


@needs_v3_imager
def test_camera_budget_refuses_or_warns_at_the_first_push(tmp_path):
    _peeled_slot(tmp_path / "s0", stem=STEMS[0])
    tiny = dict(pool_gb=1e-6, imaging_gb=0.0, zest_gb=0.0, products_gb=0.0)
    c = _client(GSI_V3_FAKE_GPU_MEM="1")
    try:
        c.request("camera_open", config=CFG, budget=dict(mode="refuse", **tiny))
        with pytest.raises(engine_client.EngineError, match="camera GPU budget"):
            c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        c.request("camera_open", config=CFG, budget=dict(mode="warn", **tiny))
        r = c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        b = r["budget"]
        assert b["errors"] and b["mode"] == "warn" and b["device_total_GB"] == 16.0 and b["store"] == "float32"
        assert b["flagger_state_GB"] > 0 and b["n_chan"] > 0
        r = c.request("camera_flush")
        assert "budget" not in r                                    # sent once
    finally:
        c.close()


@needs_v3_imager
def test_camera_products_report_the_pool_high_water(tmp_path):
    """The products engine releases its pool before replying: the reply's mem_peak still has it."""
    c = _client(GSI_V3_FAKE_HOUR="1", GSI_V3_FAKE_GPU_MEM="1")
    try:
        c.request("camera_open", config=CFG)
        _peeled_slot(tmp_path / "s0", seed=0, stem=STEMS[0])
        c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        c.request("camera_flush")
        store = tmp_path / "h05.gsiv"
        c.request("store_open", key="05h", path=str(store), backend="memmap", header=dict(mode="iv", band=23))
        c.request("image_slot", timeout=60, **_req(tmp_path / "s0", tmp_path / "img0", STEMS[0], camera=True,
                                                   store_key="05h"))
        c.request("store_close", key="05h")
        r = c.request("camera_products", timeout=120, store=str(store), stems=[STEMS[0]],
                      argv=["--band", "23", "--out", str(tmp_path / "prod" / "23MHz"), "--products",
                            "I-Taper-10min", "--lst-hour", "5", "--qa", "none"], single_interval=True, mask="camera")
        assert r["mem"]["pool_GB"] == 0.0 and r["mem_peak"]["pool_GB"] == 2.0
        assert abs(r["mem_peak"]["gpu_used_GB"] - 2.5) < 1e-9
    finally:
        c.close()


@needs_v3_imager
def test_camera_ops_need_camera_open(tmp_path):
    c = _client()
    try:
        _peeled_slot(tmp_path / "s0", stem=STEMS[0])
        with pytest.raises(engine_client.EngineError, match="camera_open"):
            c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0])
        with pytest.raises(engine_client.EngineError, match="camera_open"):
            c.request("image_slot", timeout=60, **_req(tmp_path / "s0", tmp_path / "i", STEMS[0], camera=True))
        with pytest.raises(engine_client.EngineError):
            c.request("camera_open", config=dict(window=1, block=6))       # CameraFlagConfig refuses it
    finally:
        c.close()


@needs_v3_imager
def test_camera_push_refuses_bad_input_and_survives_out_of_memory(tmp_path):
    """camera_push: a refused input (the wrong stem in the slot, fake: another row layout) leaves the flagger
    untouched (input_error, not appended, recoverable); a GPU out of memory while deciding is retried once in the
    engine (reply ok, "retried"); another failure after appending is reported (appended, recoverable) and the
    snapshot's decision comes with the next push, so every snapshot is decided once, in order."""
    stems = STEMS + ["20261031_101739_23MHz"]
    c = _client(GSI_V3_FAKE_PUSH_OOM=stems[1], GSI_V3_FAKE_PUSH_FAIL=stems[2], GSI_V3_FAKE_PUSH_BAD="bad_23MHz")
    try:
        c.request("camera_open", config=CFG)
        for i, st in enumerate(stems):
            _peeled_slot(tmp_path / f"s{i}", seed=i, stem=st)
        _peeled_slot(tmp_path / "bad", seed=9, stem="bad_23MHz")
        assert c.request("camera_push", slot=str(tmp_path / "s0"), stem=stems[0], new_hour=True)["decided"] == []
        for slot, stem in (("s0", stems[3]), ("bad", "bad_23MHz")):
            with pytest.raises(engine_client.EngineError) as ei:
                c.request("camera_push", slot=str(tmp_path / slot), stem=stem)
            r = ei.value.reply
            assert r["input_error"] and r["appended"] is False and r["recoverable"] is True
        assert c.request("camera_info")["flagger"]["pushed"] == 1
        r1 = c.request("camera_push", slot=str(tmp_path / "s1"), stem=stems[1])
        assert "Out of memory" in r1["retried"] and [d["stem"] for d in r1["decided"]] == [stems[0]]
        with pytest.raises(engine_client.EngineError) as ei:
            c.request("camera_push", slot=str(tmp_path / "s2"), stem=stems[2])
        r = ei.value.reply
        assert r["appended"] is True and r["recoverable"] is True and not r.get("input_error")
        assert c.request("camera_info")["flagger"]["pushed"] == 3
        r3 = c.request("camera_push", slot=str(tmp_path / "s3"), stem=stems[3])
        assert [d["stem"] for d in r3["decided"]] == [stems[1], stems[2]]
        assert [d["stem"] for d in c.request("camera_flush")["decided"]] == [stems[3]]
        assert c.alive
    finally:
        c.close()



@needs_v3_imager
def test_a_mask_stays_until_its_image_is_done_or_dropped(tmp_path):
    """image_slot {camera} keeps the snapshot's final mask until the image and record succeed: a failed image can
    be made again; camera_drop frees the mask of a snapshot given up; hour mode's info reply has no camera keys."""
    c = _client(GSI_V3_FAKE_FAIL=STEMS[0], GSI_V3_FAKE_GPU_MEM="1")
    try:
        c.request("camera_open", config=CFG)
        for i, st in enumerate(STEMS[:2]):
            _peeled_slot(tmp_path / f"s{i}", seed=i, stem=st)
        c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        c.request("camera_push", slot=str(tmp_path / "s1"), stem=STEMS[1])
        c.request("camera_flush")
        c.request("store_open", key="05h", path=str(tmp_path / "h.gsiv"), backend="memmap",
                  header=dict(mode="iv", band=23))
        assert c.request("camera_info")["flagger"]["waiting_masks"] == 2
        for _ in range(2):                                       # the mask is still there for the second attempt
            with pytest.raises(engine_client.EngineError, match="fake failure"):
                c.request("image_slot", timeout=60, **_req(tmp_path / "s0", tmp_path / "i0", STEMS[0], camera=True,
                                                           store_key="05h"))
        r = c.request("image_slot", timeout=60, **_req(tmp_path / "s1", tmp_path / "i1", STEMS[1], camera=True,
                                                       store_key="05h"))
        assert r["status"] == "ok" and c.request("camera_info")["flagger"]["waiting_masks"] == 1
        d = c.request("camera_drop", stems=[STEMS[0], STEMS[1]])        # STEMS[1]'s went with its image
        assert d["dropped"] == 1 and d["waiting"] == 0
        assert c.request("camera_info")["flagger"]["waiting_masks"] == 0
        with pytest.raises(engine_client.EngineError, match="no final camera mask"):
            c.request("image_slot", timeout=60, **_req(tmp_path / "s0", tmp_path / "i0", STEMS[0], camera=True,
                                                       store_key="05h"))
        info = c.request("info")
        assert "pool_GB" in info and "pool_used_GB" not in info
        assert "pool_used_GB" in c.request("camera_info")["mem"]
    finally:
        c.close()



@needs_v3_imager
def test_camera_vqa_uses_the_whole_hour_mask(tmp_path):
    """camera_vqa (two-stage QA): each snapshot's pilot V statistic from its record derived with the whole-hour
    mask given, not with the camera's (fake backend: the std of |V| of the derived record)."""
    c = _client(GSI_V3_FAKE_HOUR="1")
    try:
        c.request("camera_open", config=CFG)
        snaps = [_peeled_slot(tmp_path / f"s{i}", seed=i, stem=st) for i, st in enumerate(STEMS[:2])]
        c.request("camera_push", slot=str(tmp_path / "s0"), stem=STEMS[0], new_hour=True)
        c.request("camera_push", slot=str(tmp_path / "s1"), stem=STEMS[1])
        c.request("camera_flush")
        store = tmp_path / "h05.gsiv"
        c.request("store_open", key="05h", path=str(store), backend="memmap", header=dict(mode="iv", band=23))
        for i in range(2):
            c.request("image_slot", timeout=60, **_req(tmp_path / f"s{i}", tmp_path / f"i{i}", STEMS[i], camera=True,
                                                       store_key="05h"))
        c.request("store_close", key="05h")
        n_rows, nchan = snaps[0].data.shape[:2]
        cross = np.flatnonzero(np.asarray(snaps[0].antenna1) != np.asarray(snaps[0].antenna2))
        mfile = tmp_path / "mask.u8"
        m = np.memmap(mfile, np.uint8, "w+", shape=(2, n_rows, nchan))
        m[:] = 0
        m[0, :, : nchan // 2] = 1                                    # half the band of the first snapshot
        m.flush()
        mask = dict(whole_hour=dict(mask=str(mfile), n_alloc=2, n_rows=int(n_rows), nchan=int(nchan),
                                    index={STEMS[0]: 0, STEMS[1]: 1}, cross=[int(x) for x in cross]))
        r = c.request("camera_vqa", timeout=120, store=str(store), stems=STEMS[:2], mask=mask, band=23,
                      phase_centre=None)
        recs = hourstore.read_for_products(str(store), STEMS[:2])
        for t, st in enumerate(STEMS[:2]):
            want = hourstore.derive_record(recs[st], np.asarray(m[t])[cross] != 0)
            cam = hourstore.derive_record(recs[st], hourstore.camera_mask(recs[st]))
            assert r["rms"][st] == float(np.std(np.abs(np.asarray(want.arrays["V"]))))
            if t == 0:
                assert r["rms"][st] != float(np.std(np.abs(np.asarray(cam.arrays["V"]))))
    finally:
        c.close()
