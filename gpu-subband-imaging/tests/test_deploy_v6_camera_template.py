"""deploy/config-lst-v6-camera-template: the v5.1 GPU-AOFlagger template plus exactly the camera-mode keys; it loads,
its flagger is the UNIFORM one, and it is not used by any nightly script (disabled by default)."""
from pathlib import Path

import yaml

from gpu_subband_imaging import config as config_mod
from gpu_subband_imaging.config import CameraParams, Config

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
AOF = DEPLOY / "config-lst-v5.1-aoflag-gpu-template"
CAM = DEPLOY / "config-lst-v6-camera-template"

CAMERA_KEYS = {
    ("pipeline.yaml", "mode"): "camera",
    ("pipeline.yaml", "camera.kernels_pin"): "50a2d88b1af0",
    ("pipeline.yaml", "camera.products_gpu"): 1,
    ("pipeline.yaml", "camera.products_device_cache"): False,
    ("pipeline.yaml", "camera.store_dir"): "/fast/pipeline/gsi_v6_camera/store",
    ("pipeline.yaml", "camera.source"): "replay",
    ("pipeline.yaml", "camera.cadence"): "realtime",
    ("pipeline.yaml", "camera.two_stage"): False,
    ("pipeline.yaml", "v3.aoflag"): "off",
    ("pipeline.yaml", "v3.aoflag_engine"): "cpu",
    ("pipeline.yaml", "v3.aoflag_gpu_pin"): "",
    ("pipeline.yaml", "v3.aoflag_async_io"): False,
    ("pipeline.yaml", "v3.prefetch"): False,
    ("cluster.yaml", "defaults.work_root"): "/fast/pipeline/gsi_v6_camera",
}


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


def test_template_is_the_aoflag_gpu_template_plus_the_camera_keys():
    assert sorted(p.name for p in CAM.iterdir()) == sorted(p.name for p in AOF.iterdir())
    for f in sorted(p.name for p in AOF.glob("*.yaml")):
        a = _flat(yaml.safe_load((AOF / f).read_text()))
        b = _flat(yaml.safe_load((CAM / f).read_text()))
        want = {k: v for (ff, k), v in CAMERA_KEYS.items() if ff == f}
        assert {k: b[k] for k in b if a.get(k, object()) != b[k]} == want, f
        assert not [k for k in a if k not in b], f


def test_template_loads_in_camera_mode_with_the_uniform_flagger(monkeypatch):
    monkeypatch.setattr(config_mod, "check_protected", lambda path: None)     # model files live on calim
    cfg = Config.load(CAM)
    cam = cfg.pipeline.camera
    assert cfg.pipeline.mode == "camera" and cam.kernels_pin == "50a2d88b1af0"
    default = CameraParams()
    assert cam.flagger_config() == default.flagger_config()
    assert config_mod._warn_noop(cfg.pipeline) == []


def test_no_nightly_script_uses_the_camera_template():
    scripts = [p for p in (DEPLOY / "nightly").rglob("*") if p.is_file()] + \
        [p for p in (DEPLOY.parent / "scripts").glob("*.py")]
    assert scripts
    assert not [p for p in scripts if "v6-camera" in p.read_text(errors="ignore")]
