"""mode: camera configuration (config.CameraParams, the camera-mode requirements)."""
import shutil
from pathlib import Path

import pytest
import yaml

from gpu_subband_imaging.config import CameraParams, Config, ConfigError, cadence_speed

from test_v3_hourstore import IMAGER_SRC  # noqa: F401  (puts the ttcalx_imager source on sys.path)

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "examples" / "config"


def _write(tmp_path, mode="camera", camera=None, **over):
    d = yaml.safe_load((CONFIG / "pipeline.yaml").read_text())
    v3 = dict(prep_inmem="on", peel_io="shm", snapshot_io="shm", hour_source="memory", write_kept_ms=False,
              spill_dirs=[str(tmp_path / "spill")])
    v3.update(over.pop("v3", {}))
    d.update(date="2026-12-02", layout="lst", run_label="Run_t", snapshot_phase_centre="lst",
             stream_hour_images=True, prep="numpy", do_aoflag=False, output_root=str(tmp_path / "out"),
             imaging=dict(imager="ttcalx", mode="clean"), v3=v3, mode=mode)
    if camera is not None:
        d["camera"] = camera
    d.update(over)
    c = tmp_path / "cfg"
    c.mkdir(exist_ok=True)
    (c / "pipeline.yaml").write_text(yaml.safe_dump(d))
    cl = yaml.safe_load((CONFIG / "cluster.yaml").read_text())
    cl["control"]["state_dir"] = str(tmp_path / "state")
    cl["defaults"]["work_root"] = str(tmp_path / "work")
    (c / "cluster.yaml").write_text(yaml.safe_dump(cl))
    shutil.copy(CONFIG / "subbands.yaml", c / "subbands.yaml")
    return c


def test_defaults_are_hour_mode_and_the_uniform_flagger(tmp_path):
    cfg = Config.load(_write(tmp_path, mode="hour"))
    assert cfg.pipeline.mode == "hour"
    cam = cfg.pipeline.camera
    assert (cam.block, cam.window, cam.lookahead, cam.past_bins, cam.history) == (6, 120, 12, 10, 359)
    assert (cam.persist_frac, cam.lane, cam.lane_frac, cam.store) == (0.9, "full", 0.95, "float16")
    assert cam.two_stage is False and cam.movie_scale == "trailing" and cam.source == "replay"
    assert cam.cadence == "realtime"
    assert (cam.budget_check, cam.imaging_gpu_gb, cam.zest_gpu_gb) == ("refuse", 0.0, 2.5)
    assert (cam.row_batch, cam.lane_mem_gb, cam.engine_pool_gb) == (1024, 1.0, 13.0)


def test_a_pipeline_yaml_without_mode_is_hour_mode(tmp_path):
    c = _write(tmp_path, mode="hour")
    d = yaml.safe_load((c / "pipeline.yaml").read_text())
    del d["mode"]
    (c / "pipeline.yaml").write_text(yaml.safe_dump(d))
    assert Config.load(c).pipeline.mode == "hour"


def test_camera_mode_loads(tmp_path):
    cfg = Config.load(_write(tmp_path, camera=dict(two_stage=True, lane="binned", cadence="4")))
    assert cfg.pipeline.mode == "camera" and cfg.pipeline.camera.two_stage
    assert cfg.pipeline.camera.lane == "binned" and cadence_speed(cfg.pipeline.camera.cadence) == 4.0


@pytest.mark.parametrize("over, msg", [
    (dict(v3=dict(aoflag="hour")), "v3.aoflag: off"),
    (dict(layout="utc", snapshot_phase_centre="zenith", stream_hour_images=False,
          v3=dict(hour_source="kept_ms", write_kept_ms=True)), "layout: lst"),
    (dict(snapshot_phase_centre="zenith"), "snapshot_phase_centre: lst"),
    (dict(v3=dict(hour_source="kept_ms", write_kept_ms=True)), "v3.hour_source: memory"),
])
def test_camera_mode_needs_the_v3_memory_path(tmp_path, over, msg):
    with pytest.raises(ConfigError, match=msg):
        Config.load(_write(tmp_path, **over))


def test_unknown_mode_and_keys(tmp_path):
    with pytest.raises(ConfigError, match="mode must be"):
        Config.load(_write(tmp_path, mode="realtime"))
    with pytest.raises(ConfigError, match="unknown camera key"):
        Config.load(_write(tmp_path, camera=dict(windw=60)))


@pytest.mark.parametrize("kw", [dict(block=0), dict(window=10), dict(lookahead=-1), dict(lane="rolling"),
                                dict(store="float64"), dict(persist_frac=1.2), dict(lane_frac=-0.1),
                                dict(source="kafka"), dict(movie_scale="hour"), dict(cadence="fast"),
                                dict(cadence="0"), dict(qa_min_history=400), dict(kernels_pin="abc"),
                                dict(products_gpu=-2), dict(store_dir="/lustre/x"), dict(two_stage="yes"),
                                dict(allow_shared_gpu=1), dict(flagger_mem_gb=0), dict(block=True),
                                dict(first_block=6), dict(history=390),
                                dict(first_block=-1), dict(budget_check="maybe"), dict(imaging_gpu_gb=-1),
                                dict(zest_gpu_gb="2")])
def test_camera_params_are_validated(kw):
    with pytest.raises(ConfigError):
        CameraParams(**kw)


def test_cadence_speed():
    assert cadence_speed("asap") is None and cadence_speed("realtime") == 1.0 and cadence_speed("2.5") == 2.5
    for bad in ("", "x", "-1", "inf", "nan"):
        with pytest.raises(ConfigError):
            cadence_speed(bad)


A4000 = 16.89                      # cudaMemGetInfo total of an RTX A4000 (GB)
MEASURED = {3122: (13.62, 16.18), 2357: (12.04, 15.20), 1507: (10.59, 12.88)}   # pool, device high-water (73/41/32)


def test_budget_with_ttcalx_estimate():
    """The validation's band (61776 x 48, UNIFORM) at the largest image (3122 px, 73 / 82 MHz): with the defaults
    float16 fits a 16 GB A4000 beside the daemon with >= 0.5 GB to spare in the worst case, float32 is refused (it
    ran out of the 14 GB pool at the 22nd snapshot).  The validation's settings (row_batch 2048, lane_mem_gb 2,
    engine_pool_gb 14) are covered by the estimate: it is at least the measured high-waters, and it warns that
    the pool limit leaves too little of the device."""
    cf = pytest.importorskip("ttcalx_imager.camera_flag")
    if "device_step" not in cf.estimate_memory(10, 4):
        pytest.skip("TTCalX without the estimate's step split")
    from gpu_subband_imaging.camera import budget
    cam = CameraParams()
    for store, refused in (("float16", False), ("float32", True)):
        est = cf.estimate_memory(61776, 48, cf.CameraFlagConfig(**{**cam.flagger_config(), "store": store}))
        r = budget.check(est, cam.engine_pool_gb, budget.imaging_peak_gb(3122), cam.zest_gpu_gb, device_total_gb=A4000)
        assert bool(r["errors"]) == refused, (store, r)
        assert not r["warnings"], r["warnings"]
        if not refused:
            assert r["pool_need_GB"] < cam.engine_pool_gb - 0.5 and r["device_free_GB"] >= 0.5
    old = cf.CameraFlagConfig(**{**cam.flagger_config(), "row_batch": 2048, "lane_mem_gb": 2.0})
    est = cf.estimate_memory(61776, 48, old)
    for px, (pool, dev) in MEASURED.items():
        r = budget.check(est, 14.0, budget.imaging_peak_gb(px), cam.zest_gpu_gb, device_total_gb=A4000)
        assert r["pool_need_GB"] >= pool and r["device_need_GB"] >= dev, (px, r)
        assert len(r["warnings"]) == 1 and "engine_pool_gb" in r["warnings"][0]


def test_flagger_config_matches_ttcalx():
    """The keys gsi passes are CameraFlagConfig fields, and the defaults are its UNIFORM configuration."""
    cf = pytest.importorskip("ttcalx_imager.camera_flag")
    kw = CameraParams().flagger_config()
    assert set(kw) <= set(cf.CameraFlagConfig.__dataclass_fields__)
    assert cf.CameraFlagConfig(**kw) == cf.UNIFORM
