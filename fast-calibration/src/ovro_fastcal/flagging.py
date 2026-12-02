"""Antenna-health and AOFlagger flagging (data_preparation.run_flagging_steps).

The bad-antenna list follows production exactly: MNC lookup (production code) combined with
pipeline_config.ADDITIONAL_BAD_ANTENNAS, FALLBACK_BAD_ANTENNAS when MNC returns nothing, and
ADDITIONAL_BAD_ANTENNAS alone when the lookup fails.  `flagdata(mode='manual', antenna=ids)`
flags the cross-correlations that involve one of the antennas (ids are antenna indices; CASA's
antenna selection does not include their autocorrelations).  AOFlagger runs the
production strategy on each subband MS; it flags each baseline and band independently, so the
result equals a run on the concatenated MS.
"""
from __future__ import annotations

import logging
import subprocess
import time
from typing import List, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)


def combine_bad_antennas(mnc: Optional[Sequence[int]], additional: Sequence[int],
                         fallback: Sequence[int]) -> List[int]:
    """Production rule (data_preparation.run_flagging_steps)."""
    if mnc is None:
        return sorted(set(additional))
    if len(mnc) == 0:
        return sorted(set(fallback))
    return sorted(set(mnc) | set(additional))


def flag_antennas(ms: str, ants: Sequence[int]) -> int:
    """Flag cross-correlation rows with ANTENNA1 or ANTENNA2 in `ants`. Returns the number of rows."""
    from casacore.tables import table
    if not len(ants):
        return 0
    t = table(ms, readonly=False, ack=False)
    a1, a2 = t.getcol("ANTENNA1"), t.getcol("ANTENNA2")
    bad = np.zeros(max(int(a1.max()), int(a2.max()), max(ants)) + 1, bool)
    bad[list(ants)] = True
    rows = np.where((bad[a1] | bad[a2]) & (a1 != a2))[0]
    if rows.size:
        fl = t.getcol("FLAG")
        fl[rows] = True
        t.putcol("FLAG", fl)
        fr = t.getcol("FLAG_ROW")
        fr[rows] = True
        t.putcol("FLAG_ROW", fr)
    t.close()
    return int(rows.size)


def run_aoflagger(ms: str, executable: str, strategy: str, threads: int = 2) -> float:
    """Run AOFlagger with the production strategy; returns wall time [s]."""
    t0 = time.time()
    cmd = [executable, "-j", str(threads), "-strategy", strategy, ms]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"AOFlagger failed on {ms} (rc={p.returncode}):\n{p.stdout[-2000:]}")
    return time.time() - t0
