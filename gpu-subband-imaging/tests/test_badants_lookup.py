"""The MNC anthealth bad-antenna lookup: its interpreter (env.badants_python), its environment (a writable HOME),
the warnings when it fails, where the batch's list came from, and the nightly gate etcd_ok.sh (no MNC access: the
interpreter is a stand-in)."""
import logging
import os
import shutil
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from gpu_subband_imaging import worker as worker_mod
from gpu_subband_imaging.config import CalTables, Config, RuntimeEnv, load_pipeline, resolve_badants_python
from gpu_subband_imaging.stages import flag

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "config"
ETCD_OK = ROOT / "deploy" / "nightly" / "etcd_ok.sh"
DEPLOYMENT_PYTHON = "/opt/devel/pipeline/envs/deployment/bin/python"


@pytest.fixture(autouse=True)
def _lookup_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GSI_BADANTS_HOME", str(tmp_path / "home"))


class _Run:
    """Stand-in for subprocess.run: records each call and answers with the given CompletedProcess fields."""

    def __init__(self, rc=0, stdout="", stderr="", exc=None):
        self.rc, self.stdout, self.stderr, self.exc, self.calls = rc, stdout, stderr, exc, []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        if self.exc is not None:
            raise self.exc
        return subprocess.CompletedProcess(cmd, self.rc, self.stdout, self.stderr)


# -- config -------------------------------------------------------------------------------------------------------
def test_default_is_the_dev_env_python():
    env = RuntimeEnv(conda_env="c", dev_env="/envs/dev", julia_bin="j", ttcalx="t", shared_depot="d")
    assert env.badants_python == ""
    assert env.badants_lookup_python == "/envs/dev/bin/python"
    assert Config.load(EXAMPLE).pipeline.env.badants_python == ""      # the shipped example leaves it unset
    assert resolve_badants_python("/envs/dev", None) == "/envs/dev/bin/python"


def test_badants_python_is_read_from_pipeline_yaml(tmp_path):
    d = yaml.safe_load((EXAMPLE / "pipeline.yaml").read_text())
    d["env"]["badants_python"] = "/envs/deployment/bin/python"
    p = tmp_path / "pipeline.yaml"
    p.write_text(yaml.safe_dump(d))
    env = load_pipeline(p).env
    assert env.badants_python == "/envs/deployment/bin/python"
    assert env.badants_lookup_python == "/envs/deployment/bin/python"
    assert env.dev_env == d["env"]["dev_env"]                       # AOFlagger's bindings and fpack: unchanged


def test_v5_template_uses_the_deployment_python():
    d = yaml.safe_load((ROOT / "deploy" / "config-lst-v5-template" / "pipeline.yaml").read_text())
    assert d["env"]["badants_python"] == DEPLOYMENT_PYTHON
    assert d["env"]["dev_env"] == "/opt/devel/pipeline/envs/development"


# -- the lookup subprocess ---------------------------------------------------------------------------------------
def test_lookup_runs_the_given_python_with_a_writable_home(tmp_path, monkeypatch):
    run = _Run(stdout="Read antpos from default source\nGSI_BADANTS=61376.33 13,15,22\n")
    monkeypatch.setattr(subprocess, "run", run)
    res = flag.lookup_badants(61377.09, "/envs/deployment/bin/python")
    assert res.ok and res.csv == "13,15,22" and res.n == 3 and res.record_mjd == 61376.33
    (cmd, kw), = run.calls
    assert cmd[0] == "/envs/deployment/bin/python" and cmd[1] == "-c" and "time=61377.09" in cmd[2]
    home = str(tmp_path / "home")
    assert kw["env"]["HOME"] == home
    assert kw["env"]["XDG_CACHE_HOME"] == os.path.join(home, ".cache")
    assert kw["env"]["XDG_CONFIG_HOME"] == os.path.join(home, ".config")
    assert Path(home, ".cache").is_dir() and Path(home, ".config").is_dir()
    assert kw["timeout"] == flag.LOOKUP_TIMEOUT_S
    assert res.as_dict() == {"source": "mnc.anthealth selfcorr", "python": "/envs/deployment/bin/python",
                             "mjd": 61377.09, "record_mjd": 61376.33, "ok": True, "n": 3}


def test_default_home_is_per_user_in_the_temp_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("GSI_BADANTS_HOME")
    monkeypatch.setattr(flag.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(flag.getpass, "getuser", lambda: "someone")
    assert flag.lookup_home() == str(tmp_path / "gsi-badants-someone")
    assert flag.lookup_env()["HOME"] == str(tmp_path / "gsi-badants-someone")


def test_failed_lookup_warns_with_the_output_tail(monkeypatch, caplog):
    err = "Traceback (most recent call last):\n  ...\netcd3.exceptions.ConnectionFailedError: etcd connection failed\n"
    run = _Run(rc=1, stdout="Read antpos from default source\n", stderr=err)
    monkeypatch.setattr(subprocess, "run", run)
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        res = flag.lookup_badants(61377.09, "/envs/development/bin/python", label="55MHz batch3")
    assert not res.ok and res.csv == "" and res.n == 0 and res.record_mjd is None
    assert len(run.calls) == flag.LOOKUP_ATTEMPTS
    msg = "\n".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "FAILED for 55MHz batch3" in msg and "NO antennas are flagged" in msg
    assert "ConnectionFailedError: etcd connection failed" in msg and "exit 1" in msg
    assert "/envs/development/bin/python" in msg
    assert res.as_dict()["ok"] is False and "ConnectionFailedError" in res.as_dict()["error"]


def test_long_output_is_cut_to_its_tail(monkeypatch, caplog):
    monkeypatch.setattr(subprocess, "run", _Run(rc=1, stderr="x" * 10000 + "THE END"))
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        res = flag.lookup_badants(60000.0, "/py")
    assert res.error.endswith("THE END") and len(res.error) < 2000


@pytest.mark.parametrize("exc", [OSError(2, "No such file or directory"),
                                 subprocess.TimeoutExpired(cmd="py", timeout=120)])
def test_missing_or_hung_python_is_a_failed_lookup(monkeypatch, caplog, exc):
    monkeypatch.setattr(subprocess, "run", _Run(exc=exc))
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        res = flag.lookup_badants(60000.0, "/py")
    assert not res.ok and res.csv == ""
    assert any("FAILED" in r.getMessage() for r in caplog.records)


def test_empty_answer_and_missing_record_warn(monkeypatch, caplog):
    monkeypatch.setattr(subprocess, "run", _Run(stdout="GSI_BADANTS=61376.33 \n"))
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        res = flag.lookup_badants(61377.09, "/py")
    assert res.ok and res.n == 0 and res.record_mjd == 61376.33        # a record with no bad antennas
    assert any("answered with NO bad antennas" in r.getMessage() for r in caplog.records)
    caplog.clear()
    monkeypatch.setattr(subprocess, "run", _Run(stdout="GSI_BADANTS=None \n"))
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        res = flag.lookup_badants(61377.09, "/py")
    assert not res.ok and "no anthealth record" in res.error
    assert any("FAILED" in r.getMessage() for r in caplog.records)


def test_badants_and_badants_record_warn_on_failure(monkeypatch, caplog):
    monkeypatch.setattr(subprocess, "run", _Run(rc=1, stderr="etcd connection failed"))
    with caplog.at_level(logging.WARNING, logger="gsi.flag"):
        assert flag.badants(60000.0, "/py") == ""
        assert flag.badants_record(60000.0, "/py") == (None, "")
    fails = [r for r in caplog.records if "FAILED" in r.getMessage()]
    assert len(fails) == 2 and all("etcd connection failed" in r.getMessage() for r in fails)


def test_badants_record_answer(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _Run(stdout="GSI_BADANTS=61376.33 1,2\n"))
    assert flag.badants_record(61377.09, "/py") == (61376.33, "1,2")


# -- the batch's list --------------------------------------------------------------------------------------------
def _batch(badants=None, badants_python="", band=55):
    env = SimpleNamespace(dev_env="/envs/dev", badants_python=badants_python)
    pl = SimpleNamespace(env=env, cal=CalTables("bp", "xy", "s", "ao", badants=badants))
    return SimpleNamespace(cfg=SimpleNamespace(pipeline=pl), band=band, batch=4, group=lambda stamp: "05h",
                           _badants="", _badants_info=None)


def test_batch_lookup_uses_badants_python(monkeypatch, caplog):
    seen = []

    def fake_lookup(mjd, python, **kw):
        seen.append((mjd, python, kw))
        return flag.BadantsLookup(mjd, python, "13,15", 61376.33)

    monkeypatch.setattr(flag, "lookup_badants", fake_lookup)
    w = _batch(badants_python="/envs/deployment/bin/python")
    with caplog.at_level(logging.INFO, logger="gsi.worker"):
        worker_mod.Worker.resolve_badants(w, "20261203_061000_55MHz")
    assert w._badants == "13,15"
    assert seen[0][1] == "/envs/deployment/bin/python" and seen[0][2]["label"] == "55MHz batch4"
    assert w._badants_info["python"] == "/envs/deployment/bin/python" and w._badants_info["n"] == 2
    assert w._badants_info["record_mjd"] == 61376.33
    assert any("phase=badants(batch) n=2" in r.getMessage() for r in caplog.records)
    assert any("anthealth record 61376.33" in r.getMessage() and "13,15" in r.getMessage() for r in caplog.records)


def test_batch_lookup_defaults_to_the_dev_env(monkeypatch):
    seen = []
    monkeypatch.setattr(flag, "lookup_badants",
                        lambda mjd, python, **kw: seen.append(python) or flag.BadantsLookup(mjd, python, "1", 1.0))
    worker_mod.Worker.resolve_badants(_batch(), "20261203_061000_55MHz")
    assert seen == ["/envs/dev/bin/python"]


def test_batch_lookup_failure_keeps_the_batch_going(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _Run(rc=1, stderr="etcd connection failed"))
    w = _batch()
    worker_mod.Worker.resolve_badants(w, "20261203_061000_55MHz")
    assert w._badants == "" and w._badants_info["ok"] is False and w._badants_info["n"] == 0
    assert "etcd connection failed" in w._badants_info["error"]


def test_configured_list_is_not_looked_up(monkeypatch):
    monkeypatch.setattr(flag, "lookup_badants", lambda *a, **k: pytest.fail("looked up"))
    w = _batch(badants="3,7,11")
    worker_mod.Worker.resolve_badants(w, "20261203_061000_55MHz")
    assert w._badants == "3,7,11" and w._badants_info == {"source": "config cal.badants", "n": 3}


# -- the nightly gate --------------------------------------------------------------------------------------------
def _fake_python(path: Path, log: Path, rc: int) -> Path:
    path.write_text(f'#!/bin/bash\necho "$0 HOME=$HOME XDG_CACHE_HOME=$XDG_CACHE_HOME" >> {log}\nexit {rc}\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.mark.skipif(shutil.which("timeout") is None, reason="needs coreutils timeout")
def test_etcd_ok_uses_the_variable_or_the_argument(tmp_path):
    log = tmp_path / "calls.log"
    good = _fake_python(tmp_path / "good_python", log, 0)
    bad = _fake_python(tmp_path / "bad_python", log, 1)
    env = dict(os.environ, GSI_BADANTS_PYTHON=str(good), GSI_BADANTS_HOME=str(tmp_path / "h"))
    assert subprocess.run(["bash", str(ETCD_OK)], env=env).returncode == 0
    assert subprocess.run(["bash", str(ETCD_OK), str(bad)], env=env).returncode == 1      # the argument wins
    env["GSI_BADANTS_PYTHON"] = str(bad)
    assert subprocess.run(["bash", str(ETCD_OK)], env=env).returncode == 1
    lines = log.read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == [str(good), str(bad), str(bad)]
    assert all(f"HOME={tmp_path / 'h'} XDG_CACHE_HOME={tmp_path / 'h'}/.cache" in ln for ln in lines)


def test_etcd_ok_defaults_to_the_deployment_python():
    text = ETCD_OK.read_text()
    assert f"PY=${{1:-${{GSI_BADANTS_PYTHON:-{DEPLOYMENT_PYTHON}}}}}" in text
    assert "envs/development" not in text.replace("development env", "")


def test_v5_1_template_uses_the_deployment_python():
    d = yaml.safe_load((ROOT / "deploy" / "config-lst-v5.1-template" / "pipeline.yaml").read_text())
    assert d["env"]["badants_python"] == DEPLOYMENT_PYTHON
    assert d["env"]["dev_env"] == "/opt/devel/pipeline/envs/development"


def test_aoflag_gpu_template_uses_the_deployment_python():
    d = yaml.safe_load((ROOT / "deploy" / "config-lst-v5.1-aoflag-gpu-template" / "pipeline.yaml").read_text())
    assert d["env"]["badants_python"] == DEPLOYMENT_PYTHON
    assert d["env"]["dev_env"] == "/opt/devel/pipeline/envs/development"     # AOFlagger's bindings: unchanged
    assert d["v3"].get("aoflag_python", "") in ("", None) or "deployment" not in d["v3"]["aoflag_python"]


def test_v6_camera_template_uses_the_deployment_python():
    d = yaml.safe_load((ROOT / "deploy" / "config-lst-v6-camera-template" / "pipeline.yaml").read_text())
    assert d["env"]["badants_python"] == DEPLOYMENT_PYTHON
    assert d["env"]["dev_env"] == "/opt/devel/pipeline/envs/development"


# -- camera mode: one list per LST hour ----------------------------------------------------------------------------
def _camera_run(badants=None, badants_python=""):
    import threading
    from gpu_subband_imaging.camera import worker as cw
    run = cw.CameraRun.__new__(cw.CameraRun)
    run.band = 55
    run.pl = SimpleNamespace(env=SimpleNamespace(dev_env="/envs/dev", badants_python=badants_python),
                             cal=CalTables("bp", "xy", "s", "ao", badants=badants), do_badants=True)
    run._badants, run._badants_info, run._ba_lock = {}, {}, threading.Lock()
    return run


def test_camera_lookup_uses_badants_python_once_per_hour(monkeypatch):
    seen = []

    def fake_lookup(mjd, python, **kw):
        seen.append((python, kw["label"]))
        return flag.BadantsLookup(mjd, python, "13,15", 61376.33)

    monkeypatch.setattr(flag, "lookup_badants", fake_lookup)
    run = _camera_run(badants_python="/envs/deployment/bin/python")
    assert run._badants_for("05h", "20261203_061000_55MHz") == "13,15"
    assert run._badants_for("05h", "20261203_061010_55MHz") == "13,15"           # cached for the hour
    assert seen == [("/envs/deployment/bin/python", "camera 55MHz 05h")]
    assert run._badants_info["05h"]["n"] == 2 and run._badants_info["05h"]["record_mjd"] == 61376.33
    run._forget_badants("05h")
    assert "05h" not in run._badants and "05h" not in run._badants_info


def test_camera_lookup_failure_is_recorded(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _Run(rc=1, stderr="etcd connection failed"))
    run = _camera_run()
    assert run._badants_for("05h", "20261203_061000_55MHz") == ""
    info = run._badants_info["05h"]
    assert info["ok"] is False and info["python"] == "/envs/dev/bin/python" and "etcd" in info["error"]


def test_camera_configured_list_is_not_looked_up(monkeypatch):
    monkeypatch.setattr(flag, "lookup_badants", lambda *a, **k: pytest.fail("looked up"))
    run = _camera_run(badants="3,7")
    assert run._badants_for("05h", "20261203_061000_55MHz") == "3,7"
    assert run._badants_info["05h"] == {"source": "config cal.badants", "n": 2}
