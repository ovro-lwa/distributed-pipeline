"""Build the real-data chgcentre fixture used by tests/test_rephase_fixture.py (run once, in the CASA
environment on a calim node, with production's chgcentre in /opt/bin):

    python make_rephase_fixture.py <dir with the 90 calibration MSs> <out_dir>

From the six 10-s integrations of one subband it takes the rows of antennas 0-5 (input MSs of 21 rows,
all subtables kept), then does what production does to them: the subband MS of the six files
(prepare.build_subband_ms, equal to CASA concat's rows) rotated by chgcentre to the zenith at the
observation midpoint of the 90 files, with production's own RA/Dec strings.  Writes the six input MSs
<out_dir>/inputs/*.ms and the rotated columns and FIELD PHASE_DIR as <out_dir>/chgcentre.npz.
"""
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

BAND = "82MHz"
NANT = 6


def main(inp: str, out: str) -> None:
    from casacore.tables import table, taql
    from ovro_fastcal import prepare, production
    utils = production.module("pipeline_utils")
    all_files = sorted(glob.glob(os.path.join(inp, "*.ms")))
    obs = utils.analyze_observation_metadata(all_files)
    cmd = production.chgcentre_command(obs, "<ms>")
    files = sorted(glob.glob(os.path.join(inp, f"*_{BAND}.ms")))[:6]
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "inputs"))
    parts = []
    for f in files:
        p = os.path.join(out, "inputs", os.path.basename(f))
        taql(f"SELECT FROM '{f}' WHERE ANTENNA1<{NANT} AND ANTENNA2<{NANT} GIVING '{p}' AS PLAIN")
        parts.append(p)
    work = os.path.join(out, "work.ms")
    prepare.build_subband_ms(parts, work)
    res = subprocess.run([cmd[0], work, cmd[2], cmd[3]], stdout=subprocess.PIPE, text=True, check=True)
    with table(work, ack=False) as t:
        cols = {c.lower(): t.getcol(c) for c in ("DATA", "UVW", "FLAG", "TIME", "ANTENNA1", "ANTENNA2")}
    with table(os.path.join(work, "FIELD"), ack=False) as f:
        cols["phase_dir"] = f.getcol("PHASE_DIR")
    np.savez(os.path.join(out, "chgcentre.npz"), **cols)
    with open(os.path.join(out, "chgcentre.json"), "w") as f:
        json.dump({"command": [os.path.basename(cmd[0])] + cmd[2:], "inputs": [os.path.basename(x) for x in files],
                   "stdout_head": res.stdout.splitlines()[:6]}, f, indent=1)
    shutil.rmtree(work)
    for p in parts:                                   # no lock files in the fixture
        for lock in glob.glob(os.path.join(p, "**", "table.lock"), recursive=True):
            os.remove(lock)


if __name__ == "__main__":
    main(*sys.argv[1:3])
