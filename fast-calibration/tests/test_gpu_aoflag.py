"""gpu_aoflag: row layout check and the file-queue hand-off (no GPU needed: the flagging is replaced)."""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from ovro_fastcal import gpu_aoflag


def _rows(nt=3, nant=4):
    a1, a2 = np.triu_indices(nant)
    nbl = a1.size
    return (np.tile(a1, nt).astype(np.int32), np.tile(a2, nt).astype(np.int32),
            np.repeat(np.arange(nt, dtype=np.float64) * 10.0, nbl), nt, nbl)


def test_time_major_accepts_whole_integrations():
    a1, a2, t, nt, nbl = _rows()
    assert gpu_aoflag._time_major(a1, a2, t) == (nt, nbl)


def test_time_major_rejects_other_orders():
    a1, a2, t, nt, nbl = _rows()
    b1 = a1.copy()
    b1[nbl:2 * nbl] = b1[nbl:2 * nbl][::-1]
    assert gpu_aoflag._time_major(b1, a2, t) is None                        # baseline order changes
    assert gpu_aoflag._time_major(a1, a2, t[::-1].copy()) is None          # time not increasing
    assert gpu_aoflag._time_major(a1[:-1], a2[:-1], t[:-1]) is None        # an integration is incomplete


def test_no_server_raises(tmp_path):
    with pytest.raises(gpu_aoflag.GpuFlagUnavailable):
        gpu_aoflag.flag_on_gpu(str(tmp_path), "18MHz", "/nonexistent", "s.lua", timeout=1)


def _fake_server(queue, device, handled, stop):
    """The serve loop's claim / reply protocol with a stand-in for flag_data_dir."""
    alive = os.path.join(queue, f"server_{device}{gpu_aoflag.ALIVE}")
    while not stop.is_set():
        open(alive, "w").close()
        reqs = sorted(x for x in os.listdir(queue) if x.endswith(gpu_aoflag.REQ))
        if not reqs:
            time.sleep(0.01)
            continue
        name = reqs[0][:-len(gpu_aoflag.REQ)]
        claimed = os.path.join(queue, f"{name}.run.{device}")
        try:
            os.rename(os.path.join(queue, reqs[0]), claimed)
        except OSError:
            continue
        req = json.load(open(claimed))
        handled.append((device, name))
        res = {"stats": {"engine": "gpu", "data_dir": req["data_dir"]}, "device": device}
        if name == "bad":
            res = {"error": "RuntimeError: boom", "device": device}
        gpu_aoflag._write_json_atomic(os.path.join(queue, name + gpu_aoflag.DONE), res)


def test_requests_are_claimed_once_and_answered(tmp_path):
    q = str(tmp_path)
    handled, stop = [], threading.Event()
    servers = [threading.Thread(target=_fake_server, args=(q, d, handled, stop), daemon=True) for d in "01"]
    for s in servers:
        s.start()
    time.sleep(0.05)
    out = {}

    def client(name):
        out[name] = gpu_aoflag.flag_on_gpu(q, name, f"/data/{name}", "s.lua", timeout=10)

    names = [f"{b}MHz" for b in (18, 23, 27, 32, 36, 41)]
    cl = [threading.Thread(target=client, args=(n,)) for n in names]
    for c in cl:
        c.start()
    for c in cl:
        c.join()
    with pytest.raises(gpu_aoflag.GpuFlagUnavailable, match="boom"):
        gpu_aoflag.flag_on_gpu(q, "bad", "/data/bad", "s.lua", timeout=10)
    stop.set()
    assert sorted(n for _, n in handled) == sorted(names + ["bad"])      # each request handled exactly once
    assert all(out[n]["data_dir"] == f"/data/{n}" for n in names)


def test_timeout_withdraws_the_request(tmp_path):
    q = str(tmp_path)
    open(os.path.join(q, f"server_0{gpu_aoflag.ALIVE}"), "w").close()   # alive but never answers
    with pytest.raises(gpu_aoflag.GpuFlagUnavailable, match="not done"):
        gpu_aoflag.flag_on_gpu(q, "18MHz", "/data", "s.lua", timeout=0.2)
    assert not os.path.exists(os.path.join(q, "18MHz" + gpu_aoflag.REQ))
    assert os.path.exists(os.path.join(q, "18MHz" + gpu_aoflag.CANCEL))


def test_requests_wait_for_a_starting_server(tmp_path):
    q = str(tmp_path)
    with open(os.path.join(q, f"server_0{gpu_aoflag.STARTING}"), "w") as f:
        f.write(str(os.getpid()))                                          # starting: a live pid
    handled, stop = [], threading.Event()
    late = threading.Timer(0.3, lambda: threading.Thread(target=_fake_server, args=(q, "0", handled, stop),
                                                         daemon=True).start())
    late.start()
    try:
        res = gpu_aoflag.flag_on_gpu(q, "18MHz", "/data/18", "s.lua", timeout=10)
    finally:
        stop.set()
    assert res["data_dir"] == "/data/18" and handled == [("0", "18MHz")]


def test_a_dead_starting_server_is_not_waited_for(tmp_path):
    q = str(tmp_path)
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    with open(os.path.join(q, f"server_0{gpu_aoflag.STARTING}"), "w") as f:
        f.write(str(p.pid))
    assert gpu_aoflag.servers_available(q) == 0
    with pytest.raises(gpu_aoflag.GpuFlagUnavailable, match="alive or starting"):
        gpu_aoflag.flag_on_gpu(q, "18MHz", "/data", "s.lua", timeout=10)


def test_restore_flags_writes_a_new_file(tmp_path):
    d = str(tmp_path)
    np.save(os.path.join(d, "flag.npy"), np.zeros((4, 3, 4), bool))
    held = np.load(os.path.join(d, "flag.npy"), mmap_mode="r+")          # a withdrawn server's map
    ino = os.stat(os.path.join(d, "flag.npy")).st_ino
    want = np.ones((4, 3, 4), bool)
    gpu_aoflag.restore_flags(d, want)
    assert os.stat(os.path.join(d, "flag.npy")).st_ino != ino
    held[:] = False                                                       # late writes go to the old inode
    held.flush()
    assert np.array_equal(np.load(os.path.join(d, "flag.npy")), want)
    assert sorted(os.listdir(d)) == ["flag.npy"]


def _fake_kernels(root, body):
    pkg = root / "ttcalx_imager"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "aoflag_gpu.py").write_text(body)
    return str(root)


KERNELS = """
def flag_hour(data, flags, rows=None, out=None, full_mask="or"):
    return flags
def check_strategy(path):
    if path != "good.lua":
        raise RuntimeError("other strategy")
def matches_pin(pin):
    return "abcdef0123".startswith(pin)
def provenance():
    return {"module": __file__, "source_sha256": "abcdef0123", "git_commit": None}
"""


@pytest.fixture
def clean_modules(monkeypatch):
    for m in [m for m in sys.modules if m == "ttcalx_imager" or m.startswith("ttcalx_imager.")]:
        monkeypatch.delitem(sys.modules, m)
    yield
    for m in [m for m in sys.modules if m == "ttcalx_imager" or m.startswith("ttcalx_imager.")]:
        del sys.modules[m]


def test_load_kernels_checks_full_mask_strategy_and_pin(tmp_path, clean_modules, monkeypatch):
    path = _fake_kernels(tmp_path, KERNELS)
    monkeypatch.setattr(sys, "path", list(sys.path))
    ag = gpu_aoflag.load_kernels(path, "good.lua", "abcdef0")
    assert gpu_aoflag.kernel_provenance(ag)["source_sha256"] == "abcdef0123"
    with pytest.raises(gpu_aoflag.KernelsRefused, match="aoflag-gpu-pin"):
        gpu_aoflag.load_kernels(path, "good.lua", "1234567")
    with pytest.raises(RuntimeError, match="other strategy"):
        gpu_aoflag.load_kernels(path, "other.lua")


def test_load_kernels_refuses_kernels_without_full_mask(tmp_path, clean_modules, monkeypatch):
    path = _fake_kernels(tmp_path, "def flag_hour(data, flags, rows=None):\n    return flags\n"
                                   "def check_strategy(path):\n    pass\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    with pytest.raises(gpu_aoflag.KernelsRefused, match="full_mask"):
        gpu_aoflag.load_kernels(path, "good.lua")


def test_refused_kernels_stop_the_server_with_a_record(tmp_path, clean_modules, monkeypatch):
    (tmp_path / "k").mkdir()
    path = _fake_kernels(tmp_path / "k", KERNELS)
    monkeypatch.setattr(sys, "path", list(sys.path))
    q = tmp_path / "q"
    q.mkdir()
    (q / f"server_0{gpu_aoflag.STARTING}").write_text(str(os.getpid()))
    assert gpu_aoflag.serve(str(q), "0", "good.lua", path, pin="1234567", warm_shape=None) == 2
    rec = json.loads((q / "server_0.json").read_text())
    assert "aoflag-gpu-pin" in rec["error"]
    assert not (q / f"server_0{gpu_aoflag.STARTING}").exists()           # requests stop waiting at once


def _zombie():
    """A child process that died (SIGKILL) without being reaped: kill(pid, 0) still succeeds."""
    import signal
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    os.kill(p.pid, signal.SIGKILL)
    for _ in range(200):                                 # until the kernel has made it a zombie
        try:
            with open(f"/proc/{p.pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                    break
        except OSError:
            break
        time.sleep(0.01)
    return p


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_server_killed_during_warm_up_is_not_waited_for(tmp_path):
    q = str(tmp_path)
    p = _zombie()
    try:
        os.kill(p.pid, 0)                                # the zombie still answers
        gpu_aoflag.write_starting_marker(q, "0", p.pid)
        st = gpu_aoflag.server_status(q)
        assert st["starting"] == 0 and "exited during warm-up" in st["notes"][0]
        t0 = time.time()
        with pytest.raises(gpu_aoflag.GpuFlagUnavailable, match="exited during warm-up"):
            gpu_aoflag.flag_on_gpu(q, "18MHz", "/data", "s.lua", timeout=60)
        assert time.time() - t0 < 1.0                    # falls back at once, not after the start timeout
    finally:
        p.wait()


def test_start_timeout_caps_the_wait(tmp_path):
    q = str(tmp_path)
    path = gpu_aoflag.write_starting_marker(q, "1", os.getpid())
    old = time.time() - 50
    os.utime(path, (old, old))
    assert gpu_aoflag.servers_starting(q, start_timeout=100) == 1
    st = gpu_aoflag.server_status(q, start_timeout=10)
    assert st["starting"] == 0 and "start timeout 10 s" in st["notes"][0]
    with pytest.raises(gpu_aoflag.GpuFlagUnavailable, match="still warming up"):
        gpu_aoflag.flag_on_gpu(q, "18MHz", "/data", "s.lua", timeout=60, start_timeout=10)


def test_pipeline_servers_killed_during_warm_up(tmp_path):
    """pipeline.GpuFlaggers with a server that hangs in its warm-up (stand-in kernels) and is then killed
    (SIGKILL): the parent marks it starting at once, reaps it when it dies and the workers fall back."""
    import signal
    from ovro_fastcal import pipeline
    kernels = tmp_path / "kernels" / "ttcalx_imager"
    kernels.mkdir(parents=True)
    (kernels / "__init__.py").write_text("")
    (kernels / "aoflag_gpu.py").write_text(
        "import time\n"
        "def flag_hour(data, flags, rows=None, out=None, full_mask='or'):\n    return flags\n"
        "def check_strategy(path):\n    time.sleep(120)\n")
    opts = pipeline.Options(input_dir=str(tmp_path), output_base=str(tmp_path), scratch_dir=str(tmp_path),
                            gpu_python=sys.executable, gpu_device="0", aoflag_gpu_path=str(tmp_path / "kernels"))
    fl = pipeline.GpuFlaggers(opts, str(tmp_path), "s.lua")
    try:
        assert gpu_aoflag.servers_starting(fl.queue) == 1      # marked right after the start
        _, _, proc = fl.procs[0]
        time.sleep(0.5)
        os.kill(proc.pid, signal.SIGKILL)
        for _ in range(50):
            if gpu_aoflag.servers_available(fl.queue) == 0:
                break
            time.sleep(0.1)
        assert gpu_aoflag.servers_available(fl.queue) == 0
        with pytest.raises(gpu_aoflag.GpuFlagUnavailable):
            gpu_aoflag.flag_on_gpu(fl.queue, "18MHz", "/data", "s.lua", timeout=60)
    finally:
        fl.stop(timeout=5)
