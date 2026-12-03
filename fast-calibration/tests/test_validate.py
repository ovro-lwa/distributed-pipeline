"""Tests for ovro_fastcal.validate on synthetic tables, images and CSVs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pytest

from ovro_fastcal import validate as v

NSPW, NANT, NCHAN, NPOL = 4, 24, 64, 2
FREQ0, DFREQ = 50e6, 24e3


def make_solutions(seed: int = 0, snr: float = 100.0, delay: bool = False) -> v.CalSolutions:
    """Smooth random gains of amplitude ~1 with PARAMERR = |g| / snr."""
    rng = np.random.default_rng(seed)
    shape = (NSPW, NANT, 1 if delay else NCHAN, NPOL)
    if delay:
        param = rng.normal(0.0, 50.0, (1, NANT, 1, NPOL)) + rng.normal(0.0, 0.3, shape)
        err = np.zeros(shape, np.float32)
    else:
        amp = 1.0 + 0.1 * rng.standard_normal((NSPW, NANT, 1, NPOL))
        phase = rng.uniform(-np.pi, np.pi, (NSPW, NANT, 1, NPOL)) + np.linspace(0, 1, NCHAN)[None, None, :, None]
        param = (amp * np.exp(1j * phase)).astype(np.complex64)
        param[:, 0] = np.abs(param[:, 0])
        err = (np.abs(param) / snr).astype(np.float32)
    snr_arr = np.where(err > 0, np.abs(param) / np.where(err > 0, err, 1), 0).astype(np.float32)
    flag = np.zeros(shape, bool)
    flag[:, 3, :, 1] = True
    chan = np.arange(shape[2])
    freqs = np.array([FREQ0 + s * NCHAN * DFREQ + chan * DFREQ for s in range(NSPW)])
    return v.CalSolutions("mem", "K Jones" if delay else "B Jones", param, err, snr_arr, flag,
                          np.ones((NSPW, NANT), bool), freqs, [f"LWA{a:03d}" for a in range(NANT)], [0],
                          [[0]] * NSPW, np.full(NSPW, 5.0e9))


def perturbed(sol: v.CalSolutions, fn: Callable[[np.ndarray], np.ndarray]) -> v.CalSolutions:
    return v.CalSolutions(sol.path, sol.vis_cal, fn(sol.param.copy()), sol.err.copy(), sol.snr.copy(),
                          sol.flag.copy(), sol.present.copy(), sol.chan_freq, sol.antenna_names, sol.refants,
                          [list(a) for a in sol.antenna2], sol.time.copy())


def bandpass_verdict(ref: v.CalSolutions, cand: v.CalSolutions) -> dict:
    diff = v.gain_differences(ref, cand)
    cmp = {"gains": v.summarize_gains(ref, cand, diff), "flags": v.compare_flags(ref, cand)}
    return {c["name"].split(".", 1)[1]: c["passed"] for c in v.bandpass_criteria("B", cmp)}


def test_identical_tables_pass() -> None:
    ref = make_solutions()
    diff = v.gain_differences(ref, ref)
    assert np.nanmax(diff.z) == pytest.approx(0.0, abs=1e-6)
    assert all(bandpass_verdict(ref, ref).values())


def test_arithmetic_noise_passes_but_paramerr_level_noise_fails() -> None:
    """The candidate solves the same data: differences must be far below PARAMERR."""
    ref = make_solutions()
    rng = np.random.default_rng(1)
    unit = (rng.standard_normal(ref.shape) + 1j * rng.standard_normal(ref.shape)) / np.sqrt(2) * ref.err
    verdict = bandpass_verdict(ref, perturbed(ref, lambda g: g + (0.05 * unit).astype(g.dtype)))
    assert all(verdict.values()), verdict
    verdict = bandpass_verdict(ref, perturbed(ref, lambda g: g + unit.astype(g.dtype)))
    assert not verdict["gain_zref_p99"]


def test_noise_well_above_paramerr_fails() -> None:
    ref = make_solutions()
    rng = np.random.default_rng(2)
    noise = (rng.standard_normal(ref.shape) + 1j * rng.standard_normal(ref.shape)) * 2 * ref.err
    verdict = bandpass_verdict(ref, perturbed(ref, lambda g: g + noise.astype(g.dtype)))
    assert not verdict["gain_z_p99"]


def test_one_percent_amplitude_error_fails() -> None:
    ref = make_solutions()
    verdict = bandpass_verdict(ref, perturbed(ref, lambda g: g * 1.01))
    assert not verdict["amp_bias"]
    assert not verdict["amp_bias_worst_spw"]


def test_per_antenna_phase_slope_fails() -> None:
    ref = make_solutions()
    sign = np.where(np.arange(NANT) % 2, 1.0, -1.0)[None, :, None, None]
    frac = (ref.chan_freq - ref.chan_freq.mean()) / np.ptp(ref.chan_freq)
    slope = np.exp(1j * np.radians(5.0) * sign * frac[:, None, :, None])
    verdict = bandpass_verdict(ref, perturbed(ref, lambda g: g * slope))
    assert not verdict["gain_block_z_p99"]


def test_common_phase_is_removed_and_reported() -> None:
    ref = make_solutions()
    common = np.radians(np.linspace(-30, 30, NCHAN))
    cand = perturbed(ref, lambda g: g * np.exp(1j * common)[None, None, :, None])
    diff = v.gain_differences(ref, cand)
    assert np.nanmax(diff.z) < 1e-3
    assert np.nanmax(np.abs(diff.common_phase_deg[0, :, 0] - np.degrees(common))) < 1e-3
    assert np.nanmax(diff.z_raw) > 10


def test_flag_disagreement_and_antpol() -> None:
    ref = make_solutions()
    cand = perturbed(ref, lambda g: g)
    cand.flag[:, 5, :, 0] = True
    flags = v.compare_flags(ref, cand)
    assert flags["cand_only"] == NSPW * NCHAN
    assert flags["antpol_full_flag_diff"] == [{"antenna": 5, "name": "LWA005", "pol": 0,
                                               "ref_fully_flagged": False, "cand_fully_flagged": True}]
    verdict = bandpass_verdict(ref, cand)
    assert not verdict["flag_disagree"] and not verdict["antpol_full_flag_diff"]


def test_missing_rows_count_as_flagged_but_not_in_total() -> None:
    ref = make_solutions()
    ref.present[1] = False
    ref.flag[1] = True
    flags = v.compare_flags(ref, ref)
    assert flags["n_solutions"] == (NSPW - 1) * NANT * NCHAN * NPOL
    assert flags["disagree_frac"] == 0.0


def test_delay_comparison_uses_spw_scatter_and_removes_offset() -> None:
    ref = make_solutions(delay=True)
    cand = perturbed(ref, lambda t: t + 7.0)
    cand.param[:, 6, 0, 0] += 10.0
    out = v.compare_delays(ref, cand)
    assert out["error_source"]["ref"] == "scatter across spectral windows"
    assert out["common_offset_ns"]["median_abs"] == pytest.approx(7.0, abs=1e-4)
    assert out["worst"][0]["antenna"] == 6
    assert out["abs_diff_ns"]["max"] == pytest.approx(10.0, abs=1e-3)


def test_distribution_and_robust_std() -> None:
    x = np.concatenate([np.zeros(990), np.full(10, 10.0), [np.nan]])
    d = v.distribution(x)
    assert d["n"] == 1000 and d["frac_gt_3"] == pytest.approx(0.01)
    assert v.robust_std(np.random.default_rng(0).normal(0, 2, 100000)) == pytest.approx(2.0, rel=0.02)


@pytest.mark.parametrize("ref,cand,err,ok", [
    (100.0, 101.9, 0.0, True), (100.0, 102.1, 0.0, False), (100.0, 110.0, 8.0, True), (math.nan, math.nan, 0, True),
    (100.0, math.nan, 1.0, False),
])
def test_flux_agrees(ref: float, cand: float, err: float, ok: bool) -> None:
    assert v.flux_agrees(ref, cand, err, err) is ok


def test_result_dir_resolution_and_name_normalisation(tmp_path: Path) -> None:
    for ts in ("20261128_022424", "20261128_050000"):
        tables = tmp_path / "22h" / "successful" / ts / "tables"
        tables.mkdir(parents=True)
        (tables / "calibration_2026-11-28_22h.B").mkdir()
    res = v.resolve_result_dir(tmp_path / "22h")
    assert res.root.name == "20261128_050000" and (res.date, res.lst) == ("2026-11-28", "22h")
    assert res.normalise("20261128_LST_22h_model.cl/QA_2026-11-28_22h-0002.fits") == \
        "<DATE>_LST_<LST>_model.cl/QA_<DATE>_<LST>-0002.fits"
    with pytest.raises(FileNotFoundError):
        v.resolve_result_dir(tmp_path / "missing")


def test_to_jsonable_drops_private_keys_and_nan() -> None:
    out = v.to_jsonable({"a": np.float32(np.nan), "_b": 1, "c": [np.int64(2), Path("/x")]})
    assert out == {"a": None, "c": [2, "/x"]}
    json.dumps(out)


# --- Images -----------------------------------------------------------------
def write_image(path: Path, flux: float = 1000.0, scale: float = 1.0, crval1: float = 299.868153,
                noise_seed: int = 0, bmaj: float = 0.35) -> None:
    from astropy.io import fits

    n, cdelt = 256, 0.02
    ra0, dec0 = v.SOURCES["CygA"]
    header = fits.Header()
    header.update({"NAXIS": 4, "CTYPE1": "RA---SIN", "CRPIX1": n / 2 + 1, "CRVAL1": crval1, "CDELT1": -cdelt,
                   "CUNIT1": "deg", "CTYPE2": "DEC--SIN", "CRPIX2": n / 2 + 1, "CRVAL2": dec0, "CDELT2": cdelt,
                   "CUNIT2": "deg", "CTYPE3": "FREQ", "CRPIX3": 1.0, "CRVAL3": 50e6, "CDELT3": 1e6, "CUNIT3": "Hz",
                   "CTYPE4": "STOKES", "CRPIX4": 1.0, "CRVAL4": 1.0, "CDELT4": 1.0, "CUNIT4": "",
                   "BMAJ": bmaj, "BMIN": bmaj, "BPA": 0.0, "BUNIT": "JY/BEAM", "EQUINOX": 2000.0})
    from astropy.wcs import WCS

    x0, y0 = WCS(header).celestial.all_world2pix([[ra0, dec0]], 0)[0]
    yy, xx = np.mgrid[0:n, 0:n]
    sigma = bmaj / cdelt / (2 * math.sqrt(2 * math.log(2)))
    img = flux * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * sigma ** 2))
    img = img + np.random.default_rng(noise_seed).normal(0.0, 1.0, img.shape)
    fits.PrimaryHDU((scale * img)[None, None].astype(np.float32), header).writeto(path, overwrite=True)


def test_measure_source_recovers_injected_flux(tmp_path: Path) -> None:
    write_image(tmp_path / "img.fits", flux=1000.0)
    data, header = v._read_image(tmp_path / "img.fits")
    m = v.measure_source(data, header, np.isfinite(data), *v.SOURCES["CygA"])
    assert m is not None
    assert m["peak"] == pytest.approx(1000.0, rel=0.01)
    assert m["integrated"] == pytest.approx(1000.0, rel=0.03)
    assert m["local_rms"] == pytest.approx(1.0, rel=0.3)


def test_compare_image_flux_and_wcs(tmp_path: Path) -> None:
    write_image(tmp_path / "ref.fits")
    write_image(tmp_path / "same.fits", noise_seed=1)
    write_image(tmp_path / "bright.fits", scale=1.05)
    write_image(tmp_path / "shifted.fits", crval1=299.868153 + 0.05)
    same = v.compare_image(tmp_path / "ref.fits", tmp_path / "same.fits")
    assert not same["wcs_issues"] and same["sources"]["CygA"]["ok"]
    assert abs(same["noise_ratio"] - 1.0) < v.NOISE_RATIO_TOL
    bright = v.compare_image(tmp_path / "ref.fits", tmp_path / "bright.fits")
    assert not bright["sources"]["CygA"]["ok"]
    assert bright["sources"]["CygA"]["peak_ratio"] == pytest.approx(1.05, rel=1e-3)
    shifted = v.compare_image(tmp_path / "ref.fits", tmp_path / "shifted.fits")
    assert any(i.startswith("CRVAL1") for i in shifted["wcs_issues"])


def write_spectrum_csv(path: Path, scale: float = 1.0) -> None:
    cols = ["channel_idx", "freq_hz", "flux_imfit", "flux_err_imfit", "fit_ra_rad", "fit_dec_rad",
            "flux_imstat", "flux_err_imstat", "rms", "flux_corrected", "flux_err_corrected"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for c in range(5):
            w.writerow([c, 20e6 + c * 5e6, 1000.0 * scale, 5.0, -1.05, 0.71, 1100.0 * scale, 20.0, 20.0,
                        1300.0 * scale, 6.0])


def test_compare_qa_csv(tmp_path: Path) -> None:
    write_spectrum_csv(tmp_path / "ref.csv")
    write_spectrum_csv(tmp_path / "ok.csv", scale=1.01)
    write_spectrum_csv(tmp_path / "bad.csv", scale=1.05)
    spec = v.CSV_SPECS[0]
    assert v.compare_qa_csv(tmp_path / "ref.csv", tmp_path / "ok.csv", spec)["flux_failures"] == []
    bad = v.compare_qa_csv(tmp_path / "ref.csv", tmp_path / "bad.csv", spec)
    assert {f["column"] for f in bad["flux_failures"]} == {"flux_imfit", "flux_imstat", "flux_corrected"}
    assert bad["rows_compared"] == 5 and bad["position_shift_arcsec_max"] == 0.0


# --- casacore round trip ----------------------------------------------------
def write_caltable(path: Path, sol: v.CalSolutions) -> None:
    """A minimal CASA-style B Jones table with SPECTRAL_WINDOW and ANTENNA subtables."""
    tables = pytest.importorskip("casacore.tables")
    nspw, nant, nchan, npol = sol.shape
    desc = tables.maketabdesc([
        tables.makescacoldesc("SPECTRAL_WINDOW_ID", 0), tables.makescacoldesc("ANTENNA1", 0),
        tables.makescacoldesc("ANTENNA2", 0), tables.makescacoldesc("TIME", 0.0),
        tables.makearrcoldesc("CPARAM", 0j, ndim=2, shape=[nchan, npol], valuetype="complex"),
        tables.makearrcoldesc("PARAMERR", 0.0, ndim=2, shape=[nchan, npol], valuetype="float"),
        tables.makearrcoldesc("FLAG", False, ndim=2, shape=[nchan, npol]),
        tables.makearrcoldesc("SNR", 0.0, ndim=2, shape=[nchan, npol], valuetype="float")])
    with tables.table(str(path), desc, nrow=nspw * nant, ack=False) as t:
        t.putcol("SPECTRAL_WINDOW_ID", np.repeat(np.arange(nspw), nant))
        t.putcol("ANTENNA1", np.tile(np.arange(nant), nspw))
        t.putcol("ANTENNA2", np.zeros(nspw * nant, int))
        t.putcol("CPARAM", sol.param.reshape(nspw * nant, nchan, npol))
        t.putcol("PARAMERR", sol.err.reshape(nspw * nant, nchan, npol))
        t.putcol("FLAG", sol.flag.reshape(nspw * nant, nchan, npol))
        t.putcol("SNR", sol.snr.reshape(nspw * nant, nchan, npol))
        t.putkeyword("ParType", "Complex")
        t.putkeyword("VisCal", "B Jones")
        t.putinfo({"type": "Calibration", "subType": "B Jones", "readme": ""})
    spw_desc = tables.maketabdesc([
        tables.makearrcoldesc("CHAN_FREQ", 0.0, ndim=1), tables.makearrcoldesc("CHAN_WIDTH", 0.0, ndim=1),
        tables.makescacoldesc("NUM_CHAN", 0), tables.makescacoldesc("REF_FREQUENCY", 0.0)])
    with tables.table(str(path / "SPECTRAL_WINDOW"), spw_desc, nrow=nspw, ack=False) as s:
        for i in range(nspw):
            s.putcell("CHAN_FREQ", i, sol.chan_freq[i])
            s.putcell("CHAN_WIDTH", i, np.full(nchan, DFREQ))
            s.putcell("NUM_CHAN", i, nchan)
            s.putcell("REF_FREQUENCY", i, sol.chan_freq[i, 0])
    ant_desc = tables.maketabdesc([tables.makescacoldesc("NAME", ""), tables.makearrcoldesc("POSITION", 0.0, ndim=1)])
    with tables.table(str(path / "ANTENNA"), ant_desc, nrow=nant, ack=False) as a:
        a.putcol("NAME", sol.antenna_names)
        a.putcol("POSITION", np.arange(nant * 3, dtype=float).reshape(nant, 3))
    with tables.table(str(path), readonly=False, ack=False) as t:
        for sub in ("SPECTRAL_WINDOW", "ANTENNA"):
            t.putkeyword(sub, "Table: " + str(path / sub))


def write_result(root: Path, sol: v.CalSolutions, image_scale: float = 1.0,
                 csv_scale: Optional[float] = 1.0) -> Path:
    tables_dir = root / "tables"
    tables_dir.mkdir(parents=True)
    for suffix in (".B", ".B.flagged"):
        write_caltable(tables_dir / f"calibration_2026-11-28_22h{suffix}", sol)
    images = root / "QA" / "QA_website" / "scintillation_images"
    images.mkdir(parents=True)
    write_image(images / "CygA_scintillation_2026-11-28_22h-t0000-MFS-image.fits", scale=image_scale)
    if csv_scale is not None:
        write_spectrum_csv(root / "QA" / "QA_plot_spectrum_CygA_2026-11-28_22h_imfit.csv", scale=csv_scale)
    return root


def test_load_caltable_round_trip(tmp_path: Path) -> None:
    sol = make_solutions()
    pytest.importorskip("casacore.tables")
    write_caltable(tmp_path / "t.B", sol)
    back = v.load_caltable(tmp_path / "t.B")
    assert back.shape == sol.shape and back.vis_cal == "B Jones"
    np.testing.assert_array_equal(back.param, sol.param)
    np.testing.assert_array_equal(back.flag, sol.flag)
    np.testing.assert_allclose(back.chan_freq, sol.chan_freq)
    assert v.check_schema(tmp_path / "t.B", tmp_path / "t.B")["ok"]


def test_validate_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("casacore.tables")
    sol = make_solutions()
    ref = write_result(tmp_path / "ref", sol)
    same = write_result(tmp_path / "same", sol)
    report = v.validate(ref, same, run_casa=False)
    assert report["verdict"] == "PASS", report["failed"]
    json.dumps(v.to_jsonable(report))
    assert "Verdict:   PASS" in v.format_report(report)

    bad = write_result(tmp_path / "bad", perturbed(sol, lambda g: g * 1.01), image_scale=1.05, csv_scale=None)
    report = v.validate(ref, bad, run_casa=False, plots=tmp_path / "plots")
    assert report["verdict"] == "FAIL"
    assert {"B.amp_bias", "B.flagged.amp_bias", "QA.inventory", "QA.image_flux"} <= set(report["failed"])
    assert (tmp_path / "plots" / "B_z_hist.png").is_file()

    report = v.validate(ref, bad, run_casa=False, only=["K", "QA"], plots=tmp_path / "plots_only")
    names = {c["name"] for c in report["criteria"]}
    assert "B" not in report and "inventory" not in report and not any(n.startswith("B") for n in names)
    assert "QA.image_flux" in report["failed"]
    with pytest.raises(ValueError):
        v.validate(ref, bad, run_casa=False, only=["X"])


def test_gsi_loader_check(tmp_path: Path) -> None:
    pytest.importorskip("casacore.tables")
    fastcal = v._import_gsi_fastcal(v._default_gsi_src())
    if fastcal is None:
        pytest.skip("gpu-subband-imaging not available")
    sol = make_solutions()
    write_caltable(tmp_path / "t.B", sol)
    out = v.check_gsi_loader(fastcal, v.load_caltable(tmp_path / "t.B"))
    assert out["ok"], out


def test_tree_inventory_flags_storage_manager_files(tmp_path):
    from ovro_fastcal import validate
    for name in ("ref", "cand"):
        d = tmp_path / name / "tables" / "calibration_2026-12-02_23h.B" / "ANTENNA"
        d.mkdir(parents=True)
        (d / "table.dat").write_text("x")
    (tmp_path / "cand" / "tables" / "calibration_2026-12-02_23h.B" / "ANTENNA" / "table.f0i").write_text("x")
    ref = validate.ResultDir(tmp_path / "ref", "2026-12-02", "23h")
    cand = validate.ResultDir(tmp_path / "cand", "2026-12-02", "23h")
    inv = validate.tree_inventory(ref, cand)
    assert inv["extra"] == ["tables/calibration_<DATE>_<LST>.B/ANTENNA/table.f0i"]
    assert not inv["missing"]


def test_array_wide_channel_offset_fails_below_per_solution_gate() -> None:
    ref = make_solutions()
    cand = perturbed(ref, lambda g: g)
    cand.param[1, :, 10] *= np.float32(1.015)             # 1.5 err_r in every antenna of one channel
    verdict = bandpass_verdict(ref, cand)
    assert verdict["gain_zref_max"] and not verdict["chan_offset_z_max"]
    diff = v.gain_differences(ref, cand)
    worst = v.summarize_gains(ref, cand, diff)["chan_offset"]["worst"][0]
    assert (worst["spw"], worst["chan"]) == (1, 10) and worst["amp_offset"] == pytest.approx(0.015, rel=1e-3)


def test_paramerr_bias_time_and_refant_are_checked() -> None:
    ref = make_solutions()
    cand = perturbed(ref, lambda g: g)
    cand.err[2] *= np.float32(1.01)
    cand.time[0] += 0.01
    cand.antenna2[3] = [5]
    verdict = bandpass_verdict(ref, cand)
    assert not verdict["paramerr_bias_worst_spw"] and not verdict["time"] and not verdict["antenna2"]


def test_flag_disagreements_only_allowed_at_the_snr_threshold() -> None:
    ref = make_solutions()
    cand = perturbed(ref, lambda g: g)
    ref.snr[0, 4, 7, 0] = 3.01
    cand.snr[0, 4, 7, 0] = 2.99
    cand.flag[0, 4, 7, 0] = True                          # SNR flip at the threshold: allowed
    assert v.compare_flags(ref, cand)["off_snr_edge"] == 0
    cand.flag[0, 6, 7, 0] = True                          # SNR 100: not a threshold flip
    flags = v.compare_flags(ref, cand)
    assert flags["off_snr_edge"] == 1 and flags["off_snr_edge_examples"][0]["antenna"] == 6


def test_unevaluated_criteria_fail_when_required_and_skip_when_optional() -> None:
    assert v._criterion("x", None, None, "t")["passed"] is False
    assert v._criterion("x", None, None, "t", required=False)["passed"] is None


def test_flagged_table_allows_a_few_off_edge_flag_differences() -> None:
    ref = make_solutions()
    cand = perturbed(ref, lambda g: g)
    cand.flag[0, 6, 7:10, 0] = True                       # 3 solutions at SNR 100
    diff = v.gain_differences(ref, cand)
    cmp = {"gains": v.summarize_gains(ref, cand, diff), "flags": v.compare_flags(ref, cand)}
    by = lambda label: {c["name"].split(".", 1)[1] if label == "B" else c["name"][len(label) + 1:]: c["passed"]
                        for c in v.bandpass_criteria(label, cmp)}
    assert not by("B")["flag_off_snr_edge"]
    assert by("B.flagged")["flag_off_snr_edge"]


def test_date_obs_is_part_of_the_image_geometry() -> None:
    from astropy.io import fits
    h = fits.Header({"NAXIS": 2, "NAXIS1": 4, "NAXIS2": 4, "CTYPE1": "RA---SIN", "CTYPE2": "DEC--SIN",
                     "CRVAL1": 10.0, "CRVAL2": 40.0, "CDELT1": -0.01, "CDELT2": 0.01, "CRPIX1": 2, "CRPIX2": 2,
                     "DATE-OBS": "2026-12-02T02:09:08.0"})
    c = h.copy()
    c["DATE-OBS"] = "2026-12-02T02:09:08.3"
    assert v.compare_wcs(h, c) == []
    c["DATE-OBS"] = "2026-12-02T02:09:09.0"
    assert any("DATE-OBS" in x for x in v.compare_wcs(h, c))


def test_flag_version_list_ignores_the_autosave_date_and_time(tmp_path):
    """Two runs on either side of midnight: the same versions, autosave stamps of different days."""
    pytest.importorskip("casacore")
    from ovro_fastcal.validate import ResultDir, compare_flagversions

    def result(name, lines):
        root = tmp_path / name
        fv = root / "ms" / "fullband_calibration_2026-12-02_23h.ms.flagversions"
        fv.mkdir(parents=True)
        (fv / "FLAG_VERSION_LIST").write_text("".join(f"{x}\n" for x in lines))
        return ResultDir(root, "2026-12-02", "23h")

    ref = result("ref", ["flagdata_1 : Flags autosave on 2026-12-02 23:53:19",
                         "applycal_1 : Flags autosave on 2026-12-02 23:55:33"])
    same = result("same", ["flagdata_1 : Flags autosave on 2026-12-03 00:02:09",
                           "applycal_1 : Flags autosave on 2026-12-03 00:03:10"])
    other = result("other", ["flagdata_1 : Flags autosave on 2026-12-02 23:54:00"])
    assert compare_flagversions(ref, same)["list_equal"]
    assert not compare_flagversions(ref, other)["list_equal"]
