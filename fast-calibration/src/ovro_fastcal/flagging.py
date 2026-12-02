"""Antenna-health and AOFlagger flagging (data_preparation.run_flagging_steps).

The bad-antenna list follows production's rule: MNC lookup (production's helper script, run with the
first of a list of interpreters whose MNC/etcd configuration answers) combined with
pipeline_config.ADDITIONAL_BAD_ANTENNAS, FALLBACK_BAD_ANTENNAS when MNC returns nothing, and
ADDITIONAL_BAD_ANTENNAS alone when the lookup fails.  `flagdata(mode='manual', antenna=ids)`
flags the cross-correlations that involve one of the antennas (ids are antenna indices; CASA's
antenna selection does not include their autocorrelations).  AOFlagger runs the production
strategy per subband; it flags each baseline and band independently, so the result equals a run on
the concatenated MS.  By default it runs through AOFlagger's Python bindings on the subband data
(aoflag_worker, same flags as the executable); run_aoflagger runs the executable on an MS.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from typing import Dict, List, Optional, Sequence, Tuple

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


_REPLAY_OUTCOMES = (
    ("MNC identification failed or skipped. Falling back to ADDITIONAL_BAD_ANTENNAS.", "additional"),
    ("MNC script returned 0 bad antennas. Applying FALLBACK_BAD_ANTENNAS.", "fallback"),
    ("Combining MNC results with ADDITIONAL_BAD_ANTENNAS.", "combined"),
    ("Skipping MNC-based antenna health flagging as requested by user.", "skipped"),
)


REPLAY_BLOCK_START = "Identifying bad antennas using MNC helper script..."


def replay_bad_antennas(log_text: str, additional: Sequence[int],
                        fallback: Sequence[int]) -> Tuple[List[int], str, str]:
    """The bad-antenna list a production run used, from its log (data_preparation.run_flagging_steps).

    Production logs the outcome of its MNC lookup and the number of antennas flagged, not the list:
    a failed lookup means ADDITIONAL_BAD_ANTENNAS, an empty answer FALLBACK_BAD_ANTENNAS, a skipped
    lookup none.  A successful lookup (MNC list combined with ADDITIONAL) cannot be reconstructed from
    the log; then ValueError asks for the list (--bad-antennas).  The last run in the log counts, and
    its "Total antennas being flagged: N" must match.  Returns (list, outcome, the production log's
    lines of the lookup up to the outcome: re-logged by the pipeline so that the QA report's run summary,
    which quotes the log's ERROR:/WARNING: lines, matches production's)."""
    import re
    found = [(log_text.rfind(msg), outcome) for msg, outcome in _REPLAY_OUTCOMES if msg in log_text]
    if not found:
        raise ValueError("no bad-antenna outcome of data_preparation.run_flagging_steps in the log")
    pos, outcome = max(found)
    if outcome == "combined":
        raise ValueError("production's MNC lookup succeeded; its log records only the number of antennas, "
                         "not the list: pass the list with --bad-antennas")
    ants = {"additional": sorted(set(additional)), "fallback": sorted(set(fallback)), "skipped": []}[outcome]
    m = re.search(r"Total antennas being flagged: (\d+)", log_text[pos:])
    if outcome != "skipped" and (m is None or int(m.group(1)) != len(ants)):
        raise ValueError(f"log reports {m.group(1) if m else 'no'} antennas flagged after the '{outcome}' outcome, "
                         f"the configuration list has {len(ants)}")
    start = log_text.rfind(REPLAY_BLOCK_START, 0, pos)
    block = log_text[log_text.rfind("\n", 0, start) + 1:pos].rstrip("\n") if start >= 0 else ""
    if block:
        block = block[:block.rfind("\n")] if "\n" in block else ""   # up to the outcome line's own prefix
    return ants, outcome, block


def antenna_flag_rows(a1: np.ndarray, a2: np.ndarray, ants: Sequence[int]) -> np.ndarray:
    """Rows that flagdata(mode='manual', antenna=ants) flags: cross-correlations with a listed antenna."""
    if not len(ants):
        return np.zeros(a1.size, bool)
    bad = np.zeros(max(int(a1.max()), int(a2.max()), max(ants)) + 1, bool)
    bad[list(ants)] = True
    return (bad[a1] | bad[a2]) & (a1 != a2)


def flag_antennas(ms: str, ants: Sequence[int]) -> int:
    """Flag cross-correlation rows with ANTENNA1 or ANTENNA2 in `ants`. Returns the number of rows."""
    from casacore.tables import table
    if not len(ants):
        return 0
    t = table(ms, readonly=False, ack=False)
    rows = np.flatnonzero(antenna_flag_rows(t.getcol("ANTENNA1"), t.getcol("ANTENNA2"), ants))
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


def run_aoflagger_python(data_dir: str, python: str, strategy: str, procs: int = 2) -> Dict:
    """AOFlagger strategy on a SubbandData directory through AOFlagger's Python bindings (aoflag_worker).

    Gives the flags of run_aoflagger on the equivalent MS (bitwise; see aoflag_worker) without the
    MS read/write and the strategy's statistics collection, and skips fully flagged baselines.
    `python` must have the aoflagger module (>= 3.2.1).  Updates flag.npy in place; returns the stats."""
    import json
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    p = subprocess.run([python, "-m", "ovro_fastcal.aoflag_worker", data_dir, strategy, str(procs)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    stats = [line for line in p.stdout.splitlines() if line.startswith("AOFLAG ")]
    if p.returncode != 0 or not stats:
        raise RuntimeError(f"AOFlagger (Python bindings) failed on {data_dir} (rc={p.returncode}):\n{p.stdout[-2000:]}")
    return json.loads(stats[-1][len("AOFLAG "):])


def mnc_bad_antennas(helper: str, mjd: float, pythons: Sequence[str], home: str,
                     timeout: float = 120.0) -> Tuple[Optional[List[int]], str, str]:
    """Run production's get_bad_antennas_mnc.py with the first interpreter that answers.

    Returns (list or None if every interpreter failed, the interpreter that answered or "", the combined
    output of the failed attempts).  HOME points to `home` for the subprocess (astropy writes its cache
    there; the user's home may be full)."""
    import json
    failures = []
    env = dict(os.environ, HOME=home, XDG_CACHE_HOME=os.path.join(home, ".cache"),
               XDG_CONFIG_HOME=os.path.join(home, ".config"))
    os.makedirs(home, exist_ok=True)
    for py in pythons:
        try:
            p = subprocess.run([py, helper, repr(float(mjd))], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, env=env, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(f"{py}: {exc}")
            continue
        found = None
        for line in p.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    found = json.loads(line).get("bad_correlator_numbers", [])
                except ValueError:
                    continue
        if p.returncode == 0 and found is not None:
            return [int(a) for a in found], py, "\n".join(failures)
        failures.append(f"{py} (exit {p.returncode}):\n{p.stdout[-3000:]}")
    return None, "", "\n".join(failures)
