"""Parallel bandpass plots (ovro_fastcal.plots) against the serial production functions."""
from __future__ import annotations

import filecmp
import os
import shutil
import subprocess

import numpy as np
import pytest

NANT, NCHAN, NSPW = 6, 16, 2
TID = "2026-12-02_23h"


def _bandpass_tables(tmp_path) -> str:
    """A small B table and its .flagged copy (extra flags) written like production's."""
    tables = pytest.importorskip("casacore.tables")
    from ovro_fastcal.caltable import Solutions, write_caltable

    ms = str(tmp_path / "t.ms")
    tables.default_ms(ms).close()
    spw = tables.table(os.path.join(ms, "SPECTRAL_WINDOW"), readonly=False, ack=False)
    spw.addrows(NSPW)
    for i in range(NSPW):
        f = 41e6 + 4.6e6 * i + 23925.78125 * np.arange(NCHAN)
        spw.putcell("CHAN_FREQ", i, f)
        for col in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
            spw.putcell(col, i, np.full(NCHAN, 23925.78125))
        spw.putcell("NUM_CHAN", i, NCHAN)
        spw.putcell("REF_FREQUENCY", i, f[0])
    spw.close()
    for sub, n in (("ANTENNA", NANT), ("FIELD", 1), ("OBSERVATION", 1)):
        t = tables.table(os.path.join(ms, sub), readonly=False, ack=False)
        t.addrows(n)
        t.close()
    tables.default_ms_subtable("HISTORY", os.path.join(ms, "HISTORY")).close()
    spw_tables = []
    for i in range(NSPW):
        sub = str(tmp_path / f"spw{i}")
        t = tables.table(os.path.join(ms, "SPECTRAL_WINDOW"), ack=False)
        t.selectrows([i]).copy(sub, deep=True).close()
        t.close()
        spw_tables.append(sub)
    rng = np.random.default_rng(0)
    shape = (NSPW, NANT, NCHAN, 2)
    gains = (rng.uniform(0.5, 2.0, shape) * np.exp(1j * rng.uniform(-3, 3, shape))).astype(np.complex64)
    flags = rng.uniform(size=shape) < 0.05
    bp = str(tmp_path / f"calibration_{TID}.B")
    for path, fl in ((bp, flags), (bp + ".flagged", flags | (rng.uniform(size=shape) < 0.1))):
        sols = Solutions(spw_ids=np.arange(NSPW), times=np.zeros(NSPW), param=gains,
                         paramerr=np.zeros(shape, np.float32), snr=np.ones(shape, np.float32), flag=fl)
        write_caltable(path, sols, ms, spw_tables, "B Jones", "t.ms")
    return bp


def _context(root: str) -> dict:
    ctx = {"qa_dir": os.path.join(root, "QA"), "ood_dir": os.path.join(root, "QA", "OOD"),
           "web_bp_dir": os.path.join(root, "QA", "web_bp"), "time_identifier": TID}
    for key in ("ood_dir", "web_bp_dir"):
        os.makedirs(ctx[key], exist_ok=True)
    return ctx


def _render_pages(pdf: str, prefix: str) -> list:
    subprocess.run(["pdftoppm", "-r", "40", "-png", pdf, prefix], check=True)
    folder = os.path.dirname(prefix)
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if f.startswith(os.path.basename(prefix)))


def test_parallel_bandpass_plots_match_production(tmp_path, monkeypatch):
    if not all(shutil.which(b) for b in ("pdfunite", "pdftoppm", "pdftotext")):
        pytest.skip("poppler utilities not available")
    bp = _bandpass_tables(tmp_path)
    from ovro_fastcal import plots, production

    bpc = production.module("bandpass_calibration")
    ref = _context(str(tmp_path / "ref"))
    gains, f0, freqs, ants = bpc.load_bandpass_data(bp)
    _, f1, _, _ = bpc.load_bandpass_data(bp + ".flagged")
    bpc.summarize_and_plot_flags(bp + ".flagged", f0, f1, freqs, ants, ref)
    ref_pdf = os.path.join(ref["ood_dir"], f"bp_solutions_per_antenna_{TID}.pdf")
    bpc.generate_per_antenna_bpplots_pdf(gains, f0, f1, freqs, ants, ref_pdf, ref["web_bp_dir"])

    monkeypatch.setattr(plots, "ANTENNAS_PER_TASK", 2)
    new = _context(str(tmp_path / "new"))
    plots.render_bandpass_plots(bp, bp + ".flagged", new, n_workers=2)

    for folder in ("qa_dir", "web_bp_dir"):
        cmp = filecmp.dircmp(ref[folder], new[folder])
        assert not cmp.left_only and not cmp.right_only and not cmp.diff_files, folder
    new_pdf = os.path.join(new["ood_dir"], f"bp_solutions_per_antenna_{TID}.pdf")
    assert os.listdir(new["ood_dir"]) == [os.path.basename(new_pdf)]
    text = [subprocess.run(["pdftotext", "-layout", p, "-"], capture_output=True, text=True,
                           check=True).stdout for p in (ref_pdf, new_pdf)]
    assert text[0] == text[1]
    pages_ref = _render_pages(ref_pdf, str(tmp_path / "ref" / "page"))
    pages_new = _render_pages(new_pdf, str(tmp_path / "new" / "page"))
    assert len(pages_ref) == len(pages_new) == NANT
    for a, b in zip(pages_ref, pages_new):
        assert filecmp.cmp(a, b, shallow=False), (a, b)
