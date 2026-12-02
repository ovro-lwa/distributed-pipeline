"""Build the real-data CASA bandpass fixture used by tests/test_casa_fixture.py (run once, in the CASA
environment, e.g. py38_orca_nkosogor on a calim node):

    python make_casa_fixture.py <dir with the 90 calibration MSs> <component list .cl> <out_dir>

From the six 10-s integrations of one subband it takes antennas 0-23 and 8 channels, adds a few
flags (one antenna; one channel of the first integration on some baselines), fills MODEL_DATA with
CASA `ft` from the production component list and runs CASA `bandpass` with the production parameters
twice: with the refant usable (case "refant") and with the refant flagged (case "altref", CASA picks
an alternate).  Writes <out_dir>/inputs.npz (the MS columns both solves read) and the two tables
<out_dir>/{refant,altref}.B.
"""
import glob
import os
import shutil
import sys

import numpy as np

BAND = "55MHz"
NANT = 24
CHANS = "120~127"
REFANT = 3
FLAGGED_ANT = 5
PARAMS = dict(bandtype="B", uvrange=">5lambda,<350lambda", solint="inf", combine="obs,scan,field", minsnr=3.0)


def main(inp: str, cl: str, out: str) -> None:
    from casacore.tables import table, taql
    from casatasks import bandpass, flagdata, ft, split
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, "work")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    files = sorted(glob.glob(os.path.join(inp, f"*_{BAND}.ms")))[:6]
    parts = []
    for k, f in enumerate(files):                      # antenna subset of every integration
        p = os.path.join(work, f"part{k}.ms")
        taql(f"SELECT FROM '{f}' WHERE ANTENNA1<{NANT} AND ANTENNA2<{NANT} GIVING '{p}' AS PLAIN")
        parts.append(p)
    full = os.path.join(work, "concat.ms")
    taql("SELECT FROM [" + ",".join(f"'{p}'" for p in parts) + f"] GIVING '{full}' AS PLAIN")
    with table(full, readonly=False, ack=False) as t:   # production: fix_ms_field_id
        t.putcol("FIELD_ID", np.zeros(t.nrows(), np.int32))
    small = os.path.join(work, "small.ms")
    split(vis=full, outputvis=small, spw=f"0:{CHANS}", datacolumn="data")
    flagdata(vis=small, mode="manual", antenna=str(FLAGGED_ANT), flagbackup=False)
    with table(small, readonly=False, ack=False) as t:   # one channel of the first integration
        time, a1 = t.getcol("TIME"), t.getcol("ANTENNA1")
        fl = t.getcol("FLAG")
        fl[(time == time.min()) & (a1 % 4 == 1), 2, :] = True
        t.putcol("FLAG", fl)
    ft(vis=small, complist=cl, usescratch=True)
    cols = {}
    with table(small, ack=False) as t:
        for c in ("DATA", "MODEL_DATA", "FLAG", "WEIGHT", "SIGMA", "TIME", "TIME_CENTROID", "ANTENNA1", "ANTENNA2",
                  "UVW"):
            cols[c.lower()] = t.getcol(c)
    with table(os.path.join(small, "SPECTRAL_WINDOW"), ack=False) as s:
        cols["ref_freq"] = float(s.getcol("REF_FREQUENCY")[0])
    with table(os.path.join(small, "ANTENNA"), ack=False) as a:
        cols["ant_xyz"] = a.getcol("POSITION")
    bandpass(vis=small, caltable=os.path.join(out, "refant.B"), refant=str(REFANT), **PARAMS)
    flagdata(vis=small, mode="manual", antenna=str(REFANT), flagbackup=False)
    with table(small, ack=False) as t:
        cols["flag_altref"] = t.getcol("FLAG")
    bandpass(vis=small, caltable=os.path.join(out, "altref.B"), refant=str(REFANT), **PARAMS)
    cols["model"] = cols.pop("model_data")[:, :, 0]
    cols.update(refant=REFANT, nant=NANT)
    np.savez_compressed(os.path.join(out, "inputs.npz"), **cols)
    shutil.rmtree(work)


if __name__ == "__main__":
    main(*sys.argv[1:4])
