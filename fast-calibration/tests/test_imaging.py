"""Tests of the imaging step: WSClean parameter parsing, product plan and names, and (with a GPU and
ttcalx_imager) the w-term gridder, the spectral fit and the joined-channel CLEAN."""
import itertools
import json
import math
import os

import numpy as np
import pytest

from ovro_fastcal import imaging
from ovro_fastcal.imaging import CleanSpec, ImagingConfig, ImagingRequest

# production pipeline_config (with the server edits), as dicts
BASE = {"pol": "I", "mgain": 0.85, "horizon-mask": "10deg", "taper-inner-tukey": 30,
        "no-update-model-required": True, "data-column": "CORRECTED_DATA"}
SPECTRUM = {"size": "512 512", "niter": 100, "scale": 0.01, "taper-inner-tukey": 30, "weight": "briggs 1",
            "fit-spectral-pol": 4, "join-channels": True, "mem": 10}
SCINT = {"size": "512 512", "niter": 100, "scale": 0.01, "taper-inner-tukey": 30, "weight": "briggs 1", "mem": 10}
FULLSKY = {"size": "4096 4096", "scale": 0.03125, "weight": "briggs 0", "fit-spectral-pol": 4, "niter": 10000,
           "parallel-reordering": 10, "mem": 50, "local-rms": True, "taper-inner-tukey": 3, "auto-threshold": 0.5,
           "auto-mask": 3, "join-channels": True}
ZEN = "02h09m33s +37d14m23s"


def spec(params):
    p = dict(BASE)
    p.update(params)
    return CleanSpec.from_wsclean(p)


def config(**kw):
    return ImagingConfig(spectrum=spec(SPECTRUM), scintillation=spec(SCINT), fullsky=spec(FULLSKY),
                         sources={"CygA": "19h59m28.356s +40d44m02.09s", "CasA": "23h23m24s +58d48m54s"},
                         site=dict(lat_deg=37.23978, lon_deg=-118.27625, height_m=1222.0), **kw)


def test_spectrum_spec():
    s = spec(SPECTRUM)
    assert (s.size, s.scale_deg, s.robust, s.taper_inner_tukey) == (512, 0.01, 1.0, 30.0)
    assert (s.niter, s.mgain, s.gain, s.horizon_deg) == (100, 0.85, 0.1, 10.0)
    assert s.join_channels and s.fit_spectral_pol == 4
    assert not s.local_rms and s.auto_mask == 0 and s.auto_threshold == 0


def test_fullsky_spec_overrides_base_taper():
    s = spec(FULLSKY)
    assert (s.size, s.scale_deg, s.robust, s.taper_inner_tukey) == (4096, 0.03125, 0.0, 3.0)
    assert (s.auto_mask, s.auto_threshold, s.local_rms, s.niter) == (3.0, 0.5, True, 10000)


def test_scintillation_spec_not_joined():
    s = spec(SCINT)
    assert not s.join_channels and s.fit_spectral_pol == 0


@pytest.mark.parametrize("bad", [{"multiscale": True}, {"weight": "uniform"}, {"pol": "IV"}, {"size": "512 256"}])
def test_unemulated_options_rejected(bad):
    p = dict(SPECTRUM)
    p.update(bad)
    with pytest.raises(ValueError):
        spec(p)


def test_plan_names_and_bands(tmp_path):
    dirs = imaging.product_dirs(tmp_path)
    targets = imaging.plan_targets(dirs, "2026-12-02_22h", ["CygA", "CasA", "VirA"], config(), ZEN)
    assert [t.name for t in targets] == ["CygA", "CasA", "Zenith"]
    assert targets[2].radec == ZEN and targets[0].radec == "19h59m28.356s +40d44m02.09s"
    cyg = targets[0].products
    assert cyg[0].prefix == str(tmp_path / "spectrum_images" / "CygA_spectrum_2026-12-02_22h")
    assert cyg[1].prefix == str(tmp_path / "scintillation_images" / "CygA_scintillation_2026-12-02_22h")
    assert cyg[1].per_interval and not cyg[0].per_interval
    sky = targets[2].products
    assert [os.path.basename(p.prefix) for p in sky] == [
        f"FullSky_zenith_{b}_2026-12-02_22h" for b in ("18-41MHz", "41-64MHz", "64-82MHz")]
    assert [(p.min_mhz, p.max_mhz) for p in sky] == [(18, 40), (41, 63), (64, 82)]
    # w bins only for the full-sky images
    assert [p.w_bins for p in sky] == [6] * 3 and [p.w_bins for p in cyg] == [1, 1]
    one = imaging.plan_targets(dirs, "2026-12-02_22h", [], config(fullsky_w_bins=1), ZEN)
    assert [p.w_bins for p in one[0].products] == [1] * 3


def test_split_targets_balances_products():
    targets = imaging.plan_targets(imaging.product_dirs(imaging.Path("/x")), "d_00h", ["CygA", "CasA"], config(), ZEN)
    one = imaging.split_targets(targets, 1)
    assert one == [targets]
    two = imaging.split_targets(targets, 2)
    assert len(two) == 2
    prods = sorted(p.prefix for g in two for t in g for p in t.products)
    assert prods == sorted(p.prefix for t in targets for p in t.products)
    loads = [sum(p.cost for t in g for p in t.products) for g in two]
    assert max(loads) - min(loads) <= max(p.cost for t in targets for p in t.products)
    costs = [p.cost for t in targets for p in t.products]       # the best of all two-way splits
    best = min(max(sum(c for c, b in zip(costs, bits) if b), sum(c for c, b in zip(costs, bits) if not b))
               for bits in itertools.product((0, 1), repeat=len(costs)))
    assert max(loads) == best
    for g in two:      # targets keep their phase centre and order
        assert [t.name for t in g] == [t.name for t in targets if t.name in {x.name for x in g}]


def test_fullsky_costs_follow_the_w_bins():
    """With one w bin the full-sky bands cost ~1.3x more: the split uses that table, so the GPUs stay balanced."""
    dirs = imaging.product_dirs(imaging.Path("/x"))
    six = imaging.plan_targets(dirs, "d_00h", [], config(), ZEN)[0].products
    one = imaging.plan_targets(dirs, "d_00h", [], config(fullsky_w_bins=1), ZEN)[0].products
    bands = [b for b, _, _ in imaging.FULLSKY_BANDS]
    assert [p.cost for p in six] == [imaging.FULLSKY_COST[b] for b in bands]
    assert [p.cost for p in one] == [imaging.FULLSKY_COST_ONE_BIN[b] for b in bands]
    assert all(a.cost > 1.2 * b.cost for a, b in zip(one, six))
    assert imaging.fullsky_cost("18-41MHz", 4) == imaging.FULLSKY_COST["18-41MHz"]


def _run_python(code, timeout=60):
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")]
        + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout, env=env)


def test_imager_entry_module_is_light():
    """A spawned beam-fit worker re-imports its parent's main module as __mp_main__: with the imager's entry
    module that must not import the GPU engine (CuPy)."""
    out = _run_python("import runpy, sys\n"
                      "runpy.run_module('ovro_fastcal._imager_main', run_name='__mp_main__')\n"
                      "print(sorted(m for m in ('ovro_fastcal._gpu_imager', 'cupy') if m in sys.modules))")
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def _gone(pid, seconds=10.0):
    import time
    t_end = time.time() + seconds
    while time.time() < t_end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        try:
            with open(f"/proc/{pid}/stat") as f:
                if f.read().rsplit(")", 1)[1].split()[0] in ("Z", "X"):
                    return True
        except OSError:
            return True
        time.sleep(0.1)
    return False


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_beam_fit_workers_end_with_a_killed_imager():
    """An imager killed with SIGKILL (proc.kill, out of memory) leaves no beam-fit worker behind."""
    pytest.importorskip("scipy")
    out = _run_python("import os, signal\n"
                      "from ovro_fastcal import _beamfit\n"
                      "pool = _beamfit.make_pool(2)\n"
                      "pids = set()\n"
                      "while len(pids) < 2:\n"
                      "    pids |= {f.result() for f in [pool.submit(os.getpid) for _ in range(8)]}\n"
                      "print(' '.join(map(str, sorted(pids))), flush=True)\n"
                      "os.kill(os.getpid(), signal.SIGKILL)\n")
    pids = [int(x) for x in out.stdout.split()]
    assert len(pids) == 2, (out.stdout, out.stderr)
    assert all(_gone(pid) for pid in pids)


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc")
def test_kill_imager_stops_its_process_group():
    import subprocess
    import sys
    code = ("import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "print(p.pid, flush=True)\n"
            "time.sleep(60)\n")
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
    child = int(proc.stdout.readline())
    imaging._kill_imager(proc)
    proc.stdout.close()
    assert proc.returncode is not None and _gone(child)


def test_request_json_round_trip(tmp_path):
    targets = imaging.plan_targets(imaging.product_dirs(tmp_path), "d_00h", ["CasA"], config(), ZEN)
    req = ImagingRequest(set_dir=str(tmp_path / "set"), targets=targets)
    back = ImagingRequest.from_json(json.loads(json.dumps(req.to_json())))
    assert back == req


def test_imager_command_and_env(tmp_path):
    cfg = config(gpu_python="/venv/bin/python", cpu_affinity="0-23", nice=10, extra_env={"X": "1"})
    cmd = imaging._imager_command(cfg, "r.json", "s.json")
    assert cmd[:6] == ["taskset", "-c", "0-23", "nice", "-n", "10"]
    assert cmd[6:] == ["/venv/bin/python", "-m", "ovro_fastcal._imager_main", "r.json", "s.json"]
    env = imaging._imager_env(cfg, 1, str(tmp_path))
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["X"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep)[0].endswith("src")


def test_stokes_i_set_in_the_run_scratch(tmp_path):
    with imaging._set_dir(None, None, str(tmp_path)) as d:
        assert d == str(tmp_path / "stokes_i") and os.path.isdir(d)
    (tmp_path / "shm").mkdir()
    with imaging._set_dir(None, str(tmp_path / "shm"), str(tmp_path)) as d:
        assert os.path.dirname(d) == str(tmp_path / "shm")
    assert not os.path.exists(d)
    with imaging._set_dir("/given", None, str(tmp_path)) as d:
        assert d == "/given"


def test_stokes_i_set_from_subband_data(tmp_path):
    from types import SimpleNamespace
    from ovro_fastcal import _msread
    rng = np.random.default_rng(0)
    nant, nchan, times = 4, 3, [5.0e9 + 10.5, 5.0e9 + 0.5]           # second subband: integrations reversed
    a1, a2 = np.triu_indices(nant)                                     # autocorrelations included
    subbands = []
    for f0, order in ((60e6, times), (40e6, times[::-1])):
        n = 2 * a1.size
        vis = (rng.normal(size=(n, nchan, 4)) + 1j * rng.normal(size=(n, nchan, 4))).astype(np.complex64)
        flag = rng.random((n, nchan, 4)) < 0.2
        subbands.append(SimpleNamespace(vis=vis, flag=flag, weight=np.ones((n, 4), np.float32),
                                        uvw=rng.normal(size=(n, 3)), antenna1=np.tile(a1, 2), antenna2=np.tile(a2, 2),
                                        time=np.repeat(order, a1.size), freqs=f0 + 1e5 * np.arange(nchan),
                                        name=str(f0)))
    info = _msread.ArrayInfo(ant_pos=np.zeros((nant, 3)), phase_dir=(0.1, 0.2), telescope="T", observer="o",
                             field_name="f")
    _msread.prepare_stokes_i(subbands, str(tmp_path / "set"), info)
    loaded, back = _msread.load_stokes_i(str(tmp_path / "set"))
    assert [sb.mhz for sb in loaded] == [40, 60] and back.phase_dir == (0.1, 0.2)
    for sb, src in zip(loaded, subbands[::-1]):
        cross = src.antenna1 != src.antenna2
        assert np.array_equal(sb.vis, (0.5 * (src.vis[cross][:, :, 0] + src.vis[cross][:, :, 3])).astype(np.complex64))
        assert np.array_equal(sb.ok, ~(src.flag[cross][:, :, 0] | src.flag[cross][:, :, 3]))
        assert np.allclose(sb.times[sb.tidx], src.time[cross])
        assert np.allclose(sb.chan_width, 1e5)

    # the same set made entry by entry (as the pipeline's applycal workers do) plus write_array_info
    for i, src in enumerate(subbands):
        _msread.convert_subband_data(src, _msread.stokes_i_entry(str(tmp_path / "set2"), i))
    _msread.write_array_info(str(tmp_path / "set2"), info)
    again, _ = _msread.load_stokes_i(str(tmp_path / "set2"))
    for x, y in zip(loaded, again):
        assert np.array_equal(x.vis, y.vis) and np.array_equal(x.ok, y.ok) and np.array_equal(x.tidx, y.tidx)


def test_from_production_matches_pipeline_config():
    try:
        cfg = ImagingConfig.from_production()
    except ImportError as e:  # the vendored production config needs astropy
        pytest.skip(str(e))
    assert cfg.spectrum == spec(SPECTRUM)
    assert cfg.scintillation == spec(SCINT)
    assert cfg.fullsky == spec(FULLSKY)
    assert {"CygA", "CasA"} <= set(cfg.sources)
    assert cfg.sources["CygA"].startswith("19h59m28.356s")


# ----------------------------------------------------------------------------- GPU engine

try:
    import cupy as cp
    cp.cuda.runtime.getDeviceCount()
    from ovro_fastcal import _gpu_imager as gi
    HAVE_GPU = True
except Exception:          # no CuPy, no CUDA device or no ttcalx_imager
    HAVE_GPU = False
gpu = pytest.mark.skipif(not HAVE_GPU, reason="needs CuPy, a CUDA device and ttcalx_imager")


@gpu
def test_spectral_projection():
    f = np.linspace(40e6, 60e6, 15)
    w = np.linspace(1, 2, 15)
    P = gi.spectral_projection(f, w, 4)
    cubic = 3 + 2 * (f / 50e6) - (f / 50e6) ** 3
    assert np.allclose(P @ cubic, cubic)
    assert np.allclose(P @ P, P)
    assert np.allclose(gi.spectral_projection(f[:4], w[:4], 4), np.eye(4))
    assert np.allclose(gi.spectral_projection(f, w, 0), np.eye(15))


class _Pts:
    """Samples-like points; with wbins ordered by |w| bin as ``Samples`` orders them (``order``: the
    permutation applied to the inputs)."""

    def __init__(self, u, v, w, sc, rng, wbins=None):
        wt = rng.uniform(0.5, 1.5, u.size)
        self.order = np.arange(u.size)
        self.wbins, self.wl, self.bin_starts = None, None, []
        if wbins is not None:
            order, self.bin_starts, self.wl = wbins.order(cp.asarray(np.abs(w), cp.float32))
            self.order = order.get()
            u, v, w, wt = (a[self.order] for a in (u, v, w, wt))
            self.wbins = wbins
        sg = np.where(w < 0, -1.0, 1.0)
        self.flip = cp.asarray(w < 0)
        self.x = cp.asarray(2 * np.pi * sc * u * sg, cp.float32)
        self.y = cp.asarray(2 * np.pi * sc * v * sg, cp.float32)
        self.wf = cp.asarray(w * sg, cp.float32)
        self.wt = cp.asarray(wt, cp.float32)
        self.npts = u.size
        self.sc = sc
        self.token = object()

    def coords(self, scale):
        f = np.float32(scale / self.sc)
        return self.x * f, self.y * f


def _direct_image(u, v, w, c, N, sc, pixels):
    """Direct sum Re sum_j c_j exp(2 pi i (u l + v m - w (n - 1))) at WSClean pixels (y, x)."""
    out = []
    for y, x in pixels:
        l, m = (x - N // 2) * sc, (N // 2 - y) * sc
        r2 = l * l + m * m
        n1 = math.sqrt(1 - r2) - 1 if r2 <= 1 else -1 - math.sqrt(r2 - 1)      # beyond the horizon as ducc0
        out.append(np.real(np.sum(c * np.exp(2j * np.pi * (u * l + v * m - w * n1)))))
    return np.asarray(out)


@gpu
@pytest.mark.parametrize("N,scale_deg,wmax,wbins", [(256, 0.01, 400.0, 1), (512, 0.25, 5.0, 1),
                                                     (256, 0.01, 400.0, 3), (512, 0.25, 5.0, 4)])
def test_wgridder_matches_direct_sum(N, scale_deg, wmax, wbins):
    rng = np.random.default_rng(3)
    sc = math.radians(scale_deg)
    umax = 0.4 / sc
    u, v, w = (rng.uniform(-a, a, 5000) for a in (umax, umax, wmax))
    bins = gi.WBins(wbins, wmax) if wbins > 1 else None
    s = _Pts(u, v, w, sc, rng, bins)
    vis = (rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64)[s.order]
    G = gi.WGridder(N, sc, wmax, wbins=wbins)
    img = G.grid(s, cp.asarray(vis)).get()
    pixels = [(N // 2, N // 2), (N // 2 + 17, N // 2 - 40), (N // 5, 3 * N // 5), (0, N // 2), (N - 1, 3)]
    u, v, w = (a[s.order] for a in (u, v, w))
    ref = _direct_image(u, v, w, s.wt.get() * vis, N, sc, pixels)
    got = np.asarray([img[p] for p in pixels])
    assert np.abs(got - ref).max() < 1e-3 * np.abs(img).max()
    # degridding is the adjoint of gridding: <grid(c), M> = Re sum_j c_j conj(degrid(M)_j)
    model = cp.zeros((N, N), cp.float32)
    model[N // 2 + 9, N // 2 - 30] = 2.0
    model[1, N - 2] = -1.0
    pred = G.degrid(s, model)
    lhs = float((G.grid(s, cp.asarray(vis)) * model).sum())
    rhs = float(cp.real(cp.sum(cp.asarray(vis) * s.wt * cp.conj(pred))))
    assert abs(lhs - rhs) < 1e-3 * abs(lhs)


@gpu
def test_w_bins_fewer_terms_same_image():
    """Binned and single factorisations of the same samples agree to the factorisation accuracy; the bins need
    fewer terms."""
    rng = np.random.default_rng(5)
    N, sc, wmax = 512, math.radians(0.25), 5.0
    u, v = (rng.uniform(-0.4 / sc, 0.4 / sc, 20000) for _ in range(2))
    w = rng.uniform(-wmax, wmax, 20000)
    vis = (rng.normal(size=u.size) + 1j * rng.normal(size=u.size)).astype(np.complex64)
    one = _Pts(u, v, w, sc, np.random.default_rng(6))
    four = _Pts(u, v, w, sc, np.random.default_rng(6), gi.WBins(4, wmax))
    G1, G4 = gi.WGridder(N, sc, wmax), gi.WGridder(N, sc, wmax, wbins=4)
    assert G4.K < G1.K
    a = G1.grid(one, cp.asarray(vis)).get()
    b = G4.grid(four, cp.asarray(vis[four.order])).get()
    assert np.abs(a - b).max() < 1e-3 * np.abs(a).max()
    model = cp.zeros((N, N), cp.float32)
    model[N // 2 + 9, N // 2 - 30] = 2.0
    p1, p4 = G1.degrid(one, model).get(), G4.degrid(four, model).get()
    assert np.abs(p1[four.order] - p4).max() < 1e-3 * np.abs(p1).max()
    with pytest.raises(ValueError):
        G4.grid(one, cp.asarray(vis))
    # the order is deterministic and keeps the original order within a bin
    order, starts, wl = gi.WBins(4, wmax).order(cp.asarray(np.abs(w), cp.float32))
    order = order.get()
    assert starts[0] == 0 and starts[-1] == w.size and np.all(np.diff(starts) >= 0)
    for b in range(4):
        seg = order[starts[b]:starts[b + 1]]
        assert np.all(np.diff(seg) > 0)
    assert float(wl.min()) >= 0 and float(wl.max()) <= wmax / 4 * (1 + 1e-6)


@gpu
def test_w_factors_made_once():
    """A second gridder with the same w range and field reuses the SVD tables (the same numbers)."""
    sc = math.radians(0.01)
    gi.w_factors.cache_clear()
    a = gi.WGridder(96, sc, 203.0, tol=1e-5, eps=1e-5)
    b = gi.WGridder(96, sc, 203.0, tol=1e-5, eps=1e-5)
    info = gi.w_factors.cache_info()
    assert info.misses == 1 and info.hits == 1 and a.K == b.K
    for k in range(a.K):
        assert cp.array_equal(a.a_re[k], b.a_re[k]) and cp.array_equal(a.b_im[0][k], b.b_im[0][k])


@gpu
def test_inversion_layout():
    sc = math.radians(0.03125)
    Np, Nc, T, coarse = gi.inversion_layout(512, sc, 1 / 300.0)
    # 616 * scale * 2 * 300 -> 202 -> multiple of 4 with factors <= 7: 216; central 216 / 1.2 = 180
    assert (Np, Nc, T) == (616, 216, 180)
    assert math.isclose(coarse, Np * sc / Nc)
    assert gi.inversion_layout(512, sc, sc) is None          # beam sampled at the pixel scale: no small inversion


@gpu
def test_fourier_resample_keeps_band_limited_image():
    n, m = 96, 616
    rng = np.random.default_rng(5)
    spec = cp.zeros((n, n), cp.complex128)
    for _ in range(6):
        a, b = rng.integers(-20, 20, 2)
        spec[int(a) % n, int(b) % n] += rng.normal()
    img = cp.real(cp.fft.ifft2(spec)).astype(cp.float32)
    up = gi.fourier_resample(img, m)
    assert up.shape == (m, m)
    back = gi.fourier_resample(up, n) * (n / m) ** 2      # upsampling keeps values, downsampling the sum
    assert float(cp.abs(back - img).max()) < 1e-4 * float(cp.abs(img).max())


def _gaussian_psf(N, sigma):
    y, x = np.mgrid[:N, :N] - N // 2
    return cp.asarray(np.exp(-(x * x + y * y) / (2 * sigma ** 2)), cp.float32)


@gpu
def test_joined_clean_recovers_point_source_spectrum():
    N = 64
    freqs = np.array([40e6, 50e6, 60e6])
    flux = np.array([30.0, 20.0, 14.0])
    psfs = [_gaussian_psf(N, 2.5)] * 3
    dirty = cp.stack([f * cp.roll(cp.roll(p, 5, 0), -7, 1) for f, p in zip(flux, psfs)])
    sp = CleanSpec(size=N, scale_deg=1.0, robust=0.0, niter=500, mgain=0.5, join_channels=True, fit_spectral_pol=2)
    D = gi.JoinedClean(psfs, np.ones(3), freqs, sp)
    calls = []

    def residual(M):
        calls.append(1)
        return dirty - cp.stack([D.cv(M[c], D.kpsf[c]) for c in range(3)])

    R, M, info = D.deconvolve(dirty.copy(), residual, theo_pix=2.0)
    assert info["nmajor"] == len(calls) >= 2
    got = M.sum(axis=(1, 2)).get()
    fit = gi.spectral_projection(freqs, np.ones(3), 2) @ flux     # a linear spectrum through the 3 fluxes
    assert np.allclose(got, fit, rtol=1e-3)
    assert float(M[0][N // 2 + 5, N // 2 - 7]) > 0.999 * float(M[0].sum())


@gpu
def test_fit_beam_recovers_elliptical_gaussian():
    N, scale = 256, 0.01
    y, x = np.mgrid[:N, :N] - N // 2
    sx, sy, pa = 6.0, 3.0, math.radians(30.0)          # sigma along major / minor axis [px], PA from +y to -x
    a = -x * math.sin(pa) + y * math.cos(pa)
    b = x * math.cos(pa) + y * math.sin(pa)
    psf = cp.asarray(np.exp(-0.5 * (a * a / sx ** 2 + b * b / sy ** 2)))
    bmaj, bmin, bpa = gi.fit_beam(psf, scale, theo_pix=4.0)
    fwhm = 2 * math.sqrt(2 * math.log(2))
    assert bmaj == pytest.approx(sx * fwhm * scale, rel=1e-3)
    assert bmin == pytest.approx(sy * fwhm * scale, rel=1e-3)
    assert bpa % 180 == pytest.approx(30.0, abs=0.1)


def _sky_subbands(rng, nant=40, nint=2, nchan=8, mhz=(50, 55)):
    """Synthetic subbands (``_msread.Subband``) of a point source off the phase centre, antennas spread
    +-15 m in height so that |w| reaches a few wavelengths; returns (subbands, rot)."""
    from ovro_fastcal._msread import Subband
    pos = np.c_[rng.uniform(-600, 600, (nant, 2)), rng.uniform(-15, 15, nant)]
    rot = np.stack([pos + 0.5 * t * np.array([1.0, 0.0, 0.0]) for t in range(nint)])
    a1, a2 = np.triu_indices(nant, 1)
    nb = a1.size
    tidx = np.repeat(np.arange(nint), nb).astype(np.int32)
    a1, a2 = np.tile(a1, nint).astype(np.int32), np.tile(a2, nint).astype(np.int32)
    uvw = rot[tidx, a1] - rot[tidx, a2]
    l, m = math.sin(math.radians(6.0)), math.sin(math.radians(-4.0))
    n1 = math.sqrt(1 - l * l - m * m) - 1
    out = []
    for f0 in mhz:
        freqs = f0 * 1e6 + 24e3 * np.arange(nchan)
        lam = freqs / gi.C_LIGHT
        ph = 2 * np.pi * (uvw[:, :1] * l + uvw[:, 1:2] * m + uvw[:, 2:3] * n1) * lam[None, :]
        vis = (100.0 * np.exp(1j * ph) + rng.normal(size=ph.shape) + 1j * rng.normal(size=ph.shape))
        out.append(Subband(path="synthetic", freqs=freqs, chan_width=np.full(nchan, 24e3),
                           times=np.arange(nint, dtype=float), tidx=tidx, a1=a1, a2=a2, uvw=uvw,
                           vis=vis.astype(np.complex64), ok=np.ones(vis.shape, bool),
                           natw=np.ones(uvw.shape[0], np.float32)))
    return out, rot


@gpu
def test_product_with_w_bins_matches_one_factorisation():
    """A joined-channel CLEANed product imaged with 4 w bins agrees with the single factorisation (the
    previous imager) to the gridding accuracy: restored images, beams and model flux."""
    sbs, rot = _sky_subbands(np.random.default_rng(7))
    spec = CleanSpec(size=256, scale_deg=0.25, robust=0.0, niter=200, mgain=0.85, gain=0.1, horizon_deg=10.0,
                     join_channels=True, fit_spectral_pol=2)
    wmax, uvwmax = gi.max_uvw(sbs, rot)
    assert wmax > 1.0
    res = {}
    for nb in (1, 4):
        imager = gi.ProductImager(spec, rot, wmax, uvwmax, 1e9, w_bins=nb)
        res[nb] = imager.image([gi.Channel(sb) for sb in sbs])
        gi.release_plans(False)
    a, b = res[1], res[4]
    assert b.info["w_bins"] == 4 and b.info["w_terms"][0] < a.info["w_terms"][0]
    peak = float(np.abs(a.mfs).max())
    assert peak > 10
    for x, y in zip(a.images + [a.mfs], b.images + [b.mfs]):
        assert np.abs(x - y).max() < 1e-3 * peak
    for x, y in zip(a.beams + [a.mfs_beam], b.beams + [b.mfs_beam]):
        assert np.allclose(x, y, rtol=1e-4, atol=1e-6)
    assert np.allclose(a.info["model_flux"], b.info["model_flux"], rtol=1e-3)


@gpu
def test_beam_fits_in_worker_processes_match_threads(monkeypatch):
    """The worker-process fits give the same beams as fits in this process."""
    yy, xx = np.mgrid[-32:32, -32:32].astype(np.float64)
    jobs = []
    for sx, sy, th in ((2.0, 3.5, 0.3), (4.0, 2.5, -0.7), (3.0, 3.0, 0.0)):
        a = xx * math.cos(th) + yy * math.sin(th)
        b = -xx * math.sin(th) + yy * math.cos(th)
        jobs.append((np.exp(-0.5 * (a * a / sx ** 2 + b * b / sy ** 2)).astype(np.float32), 3.0))
    try:
        in_procs = gi.fit_beams(jobs, 0.01)
    finally:
        gi.close_beam_fit_pool()
    monkeypatch.setattr(gi, "BEAM_FIT_PROCESSES", 0)
    in_threads = gi.fit_beams(jobs, 0.01)
    assert in_procs == in_threads == [gi.fit_beam(cp.asarray(p), 0.01, t) for p, t in jobs]


def _psfs():
    yy, xx = np.mgrid[-32:32, -32:32].astype(np.float64)
    jobs = []
    for sx, sy, th in ((2.0, 3.5, 0.3), (4.0, 2.5, -0.7), (3.0, 3.0, 0.0)):
        a = xx * math.cos(th) + yy * math.sin(th)
        b = -xx * math.sin(th) + yy * math.cos(th)
        jobs.append((np.exp(-0.5 * (a * a / sx ** 2 + b * b / sy ** 2)).astype(np.float32), 3.0))
    return jobs


@gpu
def test_beam_fit_error_is_raised_not_taken_for_a_worker_failure(caplog):
    """An exception of the fit itself comes back as itself; the workers stay in use."""
    try:
        with pytest.raises(ValueError):
            gi.fit_beams([(np.zeros(5, np.float32), 3.0)], 0.01)        # 1-D: not a PSF
        assert "unavailable" not in caplog.text
        assert gi.beam_fit_pool() is not None
        assert gi.fit_beams(_psfs(), 0.01) == [gi.fit_beam_host(p, 0.01, t) for p, t in _psfs()]
    finally:
        gi.close_beam_fit_pool()


@gpu
def test_beam_fits_fall_back_to_threads_when_workers_die_or_time_out(caplog):
    import signal
    want = [gi.fit_beam_host(p, 0.01, t) for p, t in _psfs()]
    try:
        pool = gi.beam_fit_pool()
        os.kill(pool.submit(os.getpid).result(), signal.SIGKILL)        # a worker killed
        assert gi.fit_beams(_psfs(), 0.01) == want
        assert "BrokenProcessPool" in caplog.text and gi.beam_fit_pool() is None     # threads from now on
        gi.close_beam_fit_pool()
        caplog.clear()
        gi.beam_fit_pool()
        assert gi.fit_beams(_psfs() * 20, 0.01, timeout=0.0) == want * 20
        assert "not done after 0 s" in caplog.text and gi.beam_fit_pool() is None
    finally:
        gi.close_beam_fit_pool()


@gpu
def test_write_product_names(tmp_path):
    info = gi.ArrayInfo(ant_pos=np.zeros((2, 3)), phase_dir=(0.0, 0.0), telescope="OVRO-LWA", observer="o",
                        field_name="zenith")
    sp = CleanSpec(size=16, scale_deg=0.5, robust=0.0)

    class Sb:
        freqs = np.array([50e6, 51e6])
        chan_width = np.array([1e6, 1e6])
        times = np.array([5e9, 5e9 + 10])

    chans = [gi.Channel(Sb(), -1), gi.Channel(Sb(), -1)]
    img = np.zeros((16, 16), np.float32)
    res = gi.Restored([img, img], [(1.0, 1.0, 0.0)] * 2, img, (1.0, 1.0, 0.0), {})
    files = gi.write_product(str(tmp_path / "X"), res, chans, sp, info, 0.1, 0.2, "h")
    assert [os.path.basename(f) for f in files] == ["X-0000-image.fits", "X-0001-image.fits", "X-MFS-image.fits"]
    one = gi.write_product(str(tmp_path / "Y"), gi.Restored([img], [(1.0, 1.0, 0.0)], None, None, {}), chans[:1],
                           sp, info, 0.1, 0.2, "h")
    assert [os.path.basename(f) for f in one] == ["Y-image.fits"]
    mask = gi.write_horizon_mask(str(tmp_path / "X"), CleanSpec(size=16, scale_deg=5.0, robust=0.0, horizon_deg=10))
    assert os.path.basename(mask) == "X-horizon-mask.fits"
    assert not list(tmp_path.glob("*.part"))                     # written under a temporary name, then renamed


@gpu
def test_crval_as_wsclean_writes_it():
    from astropy.io import fits
    h = fits.Header()
    ra, dec = gi.phase_centre("23h23m24s +58d48m54s")                # production's Cas A
    gi.wsclean_crval(h, ra, dec)
    assert h["CRVAL1"] == -9.15000000000001 and h["CRVAL2"] == 58.815          # WSClean's values in production
    ra, dec = gi.phase_centre("19h59m28.356s +40d44m02.09s")
    gi.wsclean_crval(h, ra, dec)
    assert h["CRVAL1"] == -60.13185 and h["CRVAL2"] == 40.7339138888889


def _random_subband(rng, nrow=60, nchan=8, nint=3):
    from types import SimpleNamespace
    nant = 6
    a1 = rng.integers(0, nant, nrow)
    a2 = (a1 + 1 + rng.integers(0, nant - 1, nrow)) % nant
    tidx = np.sort(rng.integers(0, nint, nrow))
    return SimpleNamespace(tidx=tidx, a1=a1, a2=a2, uvw=rng.normal(size=(nrow, 3)) * 100,
                           ok=rng.random((nrow, nchan)) > 0.2, natw=rng.random(nrow).astype(np.float32),
                           vis=(rng.normal(size=(nrow, nchan)) + 1j * rng.normal(size=(nrow, nchan))).astype(np.complex64),
                           freqs=50e6 + 1e5 * np.arange(nchan), mhz=50,
                           rows=lambda t: slice(None) if t < 0 else np.flatnonzero(tidx == t)), nant, nint


@gpu
@pytest.mark.parametrize("interval", [-1, 1])
def test_prefetched_samples_identical(interval):
    rng = np.random.default_rng(4)
    sb, nant, nint = _random_subband(rng)
    rot = rng.normal(size=(nint, nant, 3)) * 100
    rows = sb.rows(interval)
    plain = gi.Samples(sb, rows, rot, 1e-3, chan_avg=2)
    host = gi.HostRows.read(sb, rows, rot, True, pinned=True)
    est = gi.host_uvmax(sb, host, 2)
    pre = gi.Samples(sb, rows, rot, 1e-3, chan_avg=2, host=host)
    for k in ("u", "v", "x", "y", "wf", "vis", "nw", "flip"):
        assert cp.array_equal(getattr(plain, k), getattr(pre, k)), k
    assert plain.uvmax == pre.uvmax and abs(est - plain.uvmax) <= 1e-6 * plain.uvmax

    ch = [gi.Channel(sb, interval), gi.Channel(sb, -1 if interval >= 0 else 0)]
    pf = gi.HostPrefetch(rot)
    pf.order = ch
    first = pf.get(ch[0], True)
    assert pf.pending is not None and pf.pending[0] == pf._key(ch[1], True)
    second = pf.get(ch[1], True)
    assert np.array_equal(first.vis, sb.vis[sb.rows(ch[0].interval)])
    assert np.array_equal(second.vis, sb.vis[sb.rows(ch[1].interval)])


@gpu
def test_products_planned_first_then_claimed_from_the_others(tmp_path):
    targets = imaging.plan_targets(imaging.product_dirs(tmp_path), "d_00h", ["CygA", "CasA"], config(), ZEN)
    split = imaging.split_targets(targets, 2)
    plans = [[p.prefix for t in g for p in t.products] for g in split]
    (tmp_path / "claims").mkdir()
    reqs = [ImagingRequest(set_dir=str(tmp_path), targets=targets, claim_dir=str(tmp_path / "claims"), planned=p)
            for p in plans]
    order = gi.product_order(reqs[0])
    mine = [p for _, p in order[:len(plans[0])]]
    assert [p.prefix for p in mine] and {p.prefix for p in mine} == set(plans[0])
    assert [p.cost for p in mine] == sorted((p.cost for p in mine), reverse=True)
    rest = [p.cost for _, p in order[len(plans[0]):]]
    assert rest == sorted(rest)
    # process 0 finishes its plan and takes one of process 1's products; nothing is imaged twice
    for _, p in order[:len(plans[0]) + 1]:
        assert gi.claim(reqs[0].claim_dir, p.prefix)
    got1 = [p.prefix for _, p in gi.product_order(reqs[1]) if gi.claim(reqs[1].claim_dir, p.prefix)]
    assert len(got1) == len(plans[1]) - 1 and set(got1) < set(plans[1])
    assert gi.product_order(ImagingRequest(set_dir="", targets=targets)) == [
        (ti, p) for ti, t in enumerate(targets) for p in t.products]
