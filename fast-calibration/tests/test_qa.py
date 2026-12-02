"""Tests of the parallel QA driver (ovro_fastcal.qa)."""
from __future__ import annotations

import filecmp
import os
import shutil
import types
from concurrent.futures import Future

import numpy as np
import pytest

from ovro_fastcal import qa

TID = "2026-11-28_22h"


def _context(root: str, sources=("CygA",)) -> dict:
    qa_dir = os.path.join(root, "QA")
    web = os.path.join(qa_dir, "QA_website")
    ctx = {"qa_dir": qa_dir, "ood_dir": os.path.join(qa_dir, "OOD"), "website_dir": web,
           "web_spec_dir": os.path.join(web, "spectrum_images"),
           "web_scint_dir": os.path.join(web, "scintillation_images"),
           "web_allsky_dir": os.path.join(web, "all_sky_images"),
           "web_bp_dir": os.path.join(web, "bandpass_plots"),
           "time_identifier": TID, "model_sources": list(sources),
           "log_filepath": os.path.join(qa_dir, "pipeline.log")}
    for key in ("ood_dir", "web_spec_dir", "web_scint_dir", "web_allsky_dir", "web_bp_dir"):
        os.makedirs(ctx[key], exist_ok=True)
    with open(ctx["log_filepath"], "w") as f:
        f.write("2026-11-28 05:00:00,000 - OVRO_Pipeline - INFO - test log\n")
    return ctx


def _touch(path: str) -> None:
    open(path, "w").close()


def test_image_inputs_follow_production_globs(tmp_path):
    ctx = _context(str(tmp_path), sources=("CygA", "CasA"))
    spec, scint = ctx["web_spec_dir"], ctx["web_scint_dir"]
    wanted = []
    for src in ("CygA", "CasA"):
        names = [os.path.join(spec, f"{src}_spectrum_{TID}-{c:04d}-image.fits") for c in (1, 0)]
        names += [os.path.join(scint, f"{src}_scintillation_{TID}-t{t:04d}-{c:04d}-image.fits")
                  for t in (1, 0) for c in (0, 1)]
        for n in names:
            _touch(n)
        wanted += sorted(names[:2]) + sorted(names[2:])
    for extra in (f"CygA_spectrum_{TID}-MFS-image.fits", f"CygA_spectrum_{TID}-horizon-mask.fits"):
        _touch(os.path.join(spec, extra))
    _touch(os.path.join(scint, f"CygA_scintillation_{TID}-t0000-MFS-image.fits"))
    assert qa.image_inputs(ctx) == wanted


def test_submit_accepts_exactly_the_production_inputs(tmp_path):
    ctx = _context(str(tmp_path), sources=("CygA",))
    pattern = qa._image_pattern(ctx)
    assert pattern.match(f"CygA_spectrum_{TID}-0003-image.fits")
    assert pattern.match(f"CygA_scintillation_{TID}-t0001-0003-image.fits")
    for name in (f"CygA_spectrum_{TID}-MFS-image.fits", f"CasA_spectrum_{TID}-0003-image.fits",
                 f"CygA_scintillation_{TID}-t0001-MFS-image.fits",
                 f"CygA_spectrum_{TID}-horizon-mask.fits"):
        assert not pattern.match(name), name


def test_precomputed_serves_results_and_restores():
    calls = []

    def run_imfit_imstat(fits_file, context, is_cube=False):
        calls.append(fits_file)
        return "live", fits_file

    def generate_3color_image(context):
        raise AssertionError("must not run in the parent")

    fake = types.SimpleNamespace(run_imfit_imstat=run_imfit_imstat,
                                 generate_3color_image=generate_3color_image)
    done: Future = Future()
    done.set_result(None)
    with qa._precomputed(fake, {"a.fits": ("fit", "stats")}, done):
        assert fake.run_imfit_imstat("a.fits", {}) == ("fit", "stats")
        assert fake.run_imfit_imstat("b.fits", {}) == ("live", "b.fits")
        fake.generate_3color_image({})
    assert calls == ["b.fits"]
    assert fake.run_imfit_imstat is run_imfit_imstat
    assert fake.generate_3color_image is generate_3color_image


def test_failed_worker_tasks_fall_back_to_serial():
    ok_future: Future = Future()
    ok_future.set_result(("a.fits", ("fit", "stats")))
    bad_future: Future = Future()
    bad_future.set_exception(RuntimeError("worker died"))
    assert qa._collect([ok_future, bad_future]) == {"a.fits": ("fit", "stats")}

    ran = []
    fake = types.SimpleNamespace(run_imfit_imstat=lambda f, c, is_cube=False: ("live", f),
                                 generate_3color_image=lambda c: ran.append(c))
    with qa._precomputed(fake, {}, bad_future):
        fake.generate_3color_image({"qa_dir": "x"})
        assert fake.run_imfit_imstat("b.fits", {}) == ("live", "b.fits")
    assert ran == [{"qa_dir": "x"}]


def test_worker_count_is_capped():
    assert qa.worker_count(24, 5) == 5
    assert 1 <= qa.worker_count(24, 500) <= 24


def _write_image(path: str, freq_hz: float, amp: float) -> None:
    from astropy.io import fits

    n = 64
    y, x = np.mgrid[:n, :n]
    data = amp * np.exp(-((x - 30.3) ** 2 + (y - 33.1) ** 2) / (2 * 2.5 ** 2))
    data = data + np.random.default_rng(int(freq_hz) % 1000).normal(scale=0.01 * amp, size=data.shape)
    hdr = fits.Header()
    for k, v in (("CTYPE1", "RA---SIN"), ("CRVAL1", 299.868), ("CDELT1", -0.05), ("CRPIX1", 32.0),
                 ("CUNIT1", "deg"), ("CTYPE2", "DEC--SIN"), ("CRVAL2", 40.734), ("CDELT2", 0.05),
                 ("CRPIX2", 32.0), ("CUNIT2", "deg"), ("CTYPE3", "FREQ"), ("CRVAL3", freq_hz),
                 ("CDELT3", 4.59375e6), ("CRPIX3", 1.0), ("CUNIT3", "Hz"), ("CTYPE4", "STOKES"),
                 ("CRVAL4", 1.0), ("CDELT4", 1.0), ("CRPIX4", 1.0), ("BUNIT", "JY/BEAM"),
                 ("BMAJ", 0.3), ("BMIN", 0.3), ("BPA", 0.0), ("EQUINOX", 2000.0),
                 ("RADESYS", "FK5"), ("DATE-OBS", "2026-11-28T02:23:13.0")):
        hdr[k] = v
    fits.PrimaryHDU(data=data[None, None].astype(np.float32), header=hdr).writeto(path)


def test_run_qa_matches_production(tmp_path):
    """Production qa.run_qa and the parallel driver give identical files (PDF: same text)."""
    pytest.importorskip("casatasks")
    from astropy.time import Time

    from ovro_fastcal import production

    src = str(tmp_path / "src")
    ctx = _context(src)
    freqs = [43.2e6, 61.6e6, 80.0e6]
    for c, f in enumerate(freqs):
        _write_image(os.path.join(ctx["web_spec_dir"], f"CygA_spectrum_{TID}-{c:04d}-image.fits"), f, 50.0)
        for t in range(2):
            _write_image(os.path.join(ctx["web_scint_dir"],
                                      f"CygA_scintillation_{TID}-t{t:04d}-{c:04d}-image.fits"),
                         f, 40.0 + t)
    outputs = {}
    for mode in ("prod", "fast"):
        root = str(tmp_path / mode)
        shutil.copytree(src, root)
        run_ctx = _context(root)
        run_ctx["obs_info"] = {"lst_hour": "22h", "obs_mid_time": Time("2026-11-28T02:23:13"),
                               "unique_freqs_detected": ["41MHz", "59MHz", "78MHz"],
                               "total_channels_concatenated": 576, "num_spw_concatenated": 3}
        if mode == "prod":
            production.module("qa").run_qa(run_ctx)
        else:
            images = qa.image_inputs(run_ctx)
            with qa.QAWorkerPool(run_ctx, n_workers=2) as pool:
                assert all(pool.submit(f) for f in images[::2])      # the rest at finalize()
                assert not pool.submit(os.path.join(run_ctx["web_spec_dir"], "other.fits"))
                pool.finalize()
        outputs[mode] = root
    cmp = filecmp.dircmp(outputs["prod"], outputs["fast"])

    def walk(d, rel=""):
        assert not d.left_only and not d.right_only, (rel, d.left_only, d.right_only)
        diff = [f for f in d.diff_files if not f.endswith(".pdf")]
        assert not diff, (rel, diff)
        for name, sub in d.subdirs.items():
            walk(sub, os.path.join(rel, name))

    walk(cmp)
    assert os.path.exists(os.path.join(outputs["fast"], "QA", "OOD", f"QA_Report_{TID}.pdf"))
    spec_dir = os.path.join(outputs["fast"], "QA", "QA_website", "spectrum_images")
    assert [n for n in os.listdir(spec_dir) if n.endswith("-image.fits")] == []
