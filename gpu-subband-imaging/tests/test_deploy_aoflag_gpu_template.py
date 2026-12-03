"""deploy/config-lst-v5.1-aoflag-gpu-template: the v5.1 template plus exactly the GPU AOFlagger keys (v3.aoflag_engine
gpu, v3.aoflag_gpu_pin); the config checks pass and the GPU flagger is the TTCalX one of the imager environment."""
from pathlib import Path

import yaml

from gpu_subband_imaging import config as config_mod
from gpu_subband_imaging.config import Config, v3_params

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
V51 = DEPLOY / "config-lst-v5.1-template"
AOF = DEPLOY / "config-lst-v5.1-aoflag-gpu-template"

AOF_KEYS = {
    ("pipeline.yaml", "v3.aoflag_engine"): "gpu",
    ("pipeline.yaml", "v3.aoflag_gpu_pin"): "cb50580775b5",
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


def test_template_is_v5_1_plus_the_aoflag_gpu_keys():
    assert sorted(p.name for p in AOF.iterdir()) == sorted(p.name for p in V51.iterdir())
    for f in sorted(p.name for p in V51.glob("*.yaml")):
        a = _flat(yaml.safe_load((V51 / f).read_text()))
        b = _flat(yaml.safe_load((AOF / f).read_text()))
        want = {k: v for (ff, k), v in AOF_KEYS.items() if ff == f}
        assert {k: b[k] for k in b if a.get(k, object()) != b[k]} == want, f
        assert not [k for k in a if k not in b], f


def test_template_loads_with_the_gpu_flagger(monkeypatch):
    monkeypatch.setattr(config_mod, "check_protected", lambda path: None)     # model files live on calim
    cfg = Config.load(AOF)
    v3 = v3_params(cfg.pipeline)
    assert (v3.aoflag, v3.aoflag_engine, v3.aoflag_gpu_pin) == ("hour", "gpu", "cb50580775b5")
    # the kernels come from the imager environment; the rest at the defaults
    assert (v3.aoflag_gpu_module, v3.aoflag_gpu_keep, v3.aoflag_gpu_fill_threads, v3.aoflag_gpu_mem_gb) == \
        ("", "auto", 2, 6.0)
    assert config_mod._warn_noop(cfg.pipeline) == []


def test_engine_default_is_the_cpu_flagger(monkeypatch):
    monkeypatch.setattr(config_mod, "check_protected", lambda path: None)
    assert v3_params(Config.load(V51).pipeline).aoflag_engine == "cpu"


def test_header_names_the_ttcalx_release_of_the_pin():
    """The template's header names the TTCalX release (a tag) whose kernels the pin is, not a development branch."""
    header = [ln for ln in (AOF / "pipeline.yaml").read_text().splitlines()[:8] if ln.startswith("#")]
    text = " ".join(header)
    assert "TTCalX v0.5.1" in text and "cb50580775b5" in text
    assert "feature/" not in text and "exp/" not in text
