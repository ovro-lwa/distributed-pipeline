"""gpu_aoflag: row layout check and the file-queue hand-off (no GPU needed: the flagging is replaced)."""
import json
import os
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
