"""Compare the direct preparation's rotated subband arrays with production's chgcentre on whole subbands.

    python compare_rephase.py <dir with the 90 calibration MSs> <work dir> [band ...]   (e.g. 18MHz 82MHz)

For each band: the MS path (prepare.build_subband_ms + chgcentre with production's RA/Dec strings, then
prepare.read_subband) against the direct path (pipeline.read_and_rephase with each UVW engine).  Prints
bitwise agreement of UVW and DATA, the largest differences, FIELD PHASE_DIR, and whether the direct
path's subband MS (first integration) equals the first integration of the chgcentre MS.  Run in the CASA
environment on a calim node; the work directory should be on a RAM disk (~6 GB per band).
"""
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np


def main(inp: str, work: str, bands) -> int:
    from casacore.tables import table
    from ovro_fastcal import pipeline, prepare, production
    utils = production.module("pipeline_utils")
    obs = utils.analyze_observation_metadata(sorted(glob.glob(os.path.join(inp, "*.ms"))))
    os.makedirs(work, exist_ok=True)
    ok = True
    for band in bands or ["18MHz", "82MHz"]:
        files = sorted(glob.glob(os.path.join(inp, f"*_{band}.ms")))
        ref_ms = os.path.join(work, f"{band}_ref.ms")
        t0 = time.time()
        prepare.build_subband_ms(files, ref_ms)
        cmd = production.chgcentre_command(obs, ref_ms)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        ref = prepare.read_subband(ref_ms)
        t_ref = time.time() - t0
        for engine in ("chgcentre", "measures"):
            out_ms = os.path.join(work, f"{band}_{engine}.ms")
            data_dir = os.path.join(work, f"{band}_{engine}_data")
            t0 = time.time()
            cols = pipeline.read_and_rephase(files, out_ms, data_dir, obs, {"uvw_engine": engine})
            t_dir = time.time() - t0
            prepare.write_first_integration_ms(files[0], out_ms, cols)
            du = np.abs(cols["uvw"] - ref["uvw"])
            same_vis = np.asarray(cols["data"]) == ref["data"]
            rel = np.abs(np.asarray(cols["data"]) - ref["data"]) / np.maximum(np.abs(ref["data"]), 1e-30)
            print(f"{band} {engine:9s}: UVW bitwise {np.mean(cols['uvw'] == ref['uvw']):.6f} max|d| {du.max():.2e} m; "
                  f"DATA bitwise {same_vis.mean():.7f} ({(~same_vis).sum()} differ, max rel {rel.max():.2e}); "
                  f"FLAG equal {np.array_equal(np.asarray(cols['flag']), ref['flag'])}; "
                  f"PHASE_DIR equal {np.array_equal(cols['phase_dir'], ref['phase_dir'])}; "
                  f"times ref {t_ref:.1f} s direct {t_dir:.1f} s")
            n1 = prepare.rows_per_file(files[0])
            with table(out_ms, ack=False) as a, table(ref_ms, ack=False) as b:
                first = {c: np.array_equal(a.getcol(c), b.getcol(c, 0, n1)) for c in a.colnames()
                         if a.iscelldefined(c, 0)}
            subs = {}
            for sub in ("ANTENNA", "FIELD", "OBSERVATION", "SPECTRAL_WINDOW", "POLARIZATION", "DATA_DESCRIPTION"):
                with table(os.path.join(out_ms, sub), ack=False) as a, table(os.path.join(ref_ms, sub), ack=False) as b:
                    subs[sub] = all(np.array_equal(np.asarray(a.getcol(c)), np.asarray(b.getcol(c)))
                                    for c in a.colnames() if a.nrows() and a.iscelldefined(c, 0))
            bad = [c for c, v in {**first, **subs}.items() if not v]
            print(f"    first-integration MS vs chgcentre MS rows 0..{n1 - 1} and subtables: "
                  f"{'identical' if not bad else 'differ in ' + ', '.join(bad)}")
            if engine == "chgcentre":
                ok &= bool(same_vis.all() and (du.max() == 0) and not bad)
            shutil.rmtree(out_ms)
            shutil.rmtree(data_dir)
        shutil.rmtree(ref_ms)
    print("chgcentre engine bit-identical:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
