"""Flag bad antennas and radio-frequency interference."""
from __future__ import annotations

import getpass
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

log = logging.getLogger("gsi.flag")

# The MNC anthealth lookup runs in a separate interpreter (pipeline.yaml env.badants_python, which needs the
# `mnc` and `lwa_antpos` packages).  A hung etcd must not hold a batch: each attempt is limited to this.
LOOKUP_TIMEOUT_S = 120.0
LOOKUP_ATTEMPTS = 2
_ERROR_TAIL_CHARS = 1500        # of a failed lookup's output, kept for the warning

_BADANT_PREFIX = "GSI_BADANTS="
_BADANT_SNIPPET = """
from mnc import anthealth
from lwa_antpos import mapping
c, bad = anthealth.get_badants('selfcorr', time={mjd})
print('{prefix}' + ','.join(str(x) for x in sorted(set(
    mapping.antname_to_correlator(b.rstrip('AB')) for b in bad))))
"""

_BADANT_REC_SNIPPET = """
from mnc import anthealth
from lwa_antpos import mapping
c, bad = anthealth.get_badants('selfcorr', time={mjd})
print('{prefix}' + str(c) + ' ' + ','.join(str(x) for x in sorted(set(
    mapping.antname_to_correlator(b.rstrip('AB')) for b in bad))))
"""


@dataclass(frozen=True)
class BadantsLookup:
    """The answer of one MNC anthealth bad-antenna lookup."""
    mjd: float                            # the time asked for
    python: str                           # the interpreter that ran the lookup
    csv: str = ""                         # bad correlator numbers ("" = none, or the lookup failed)
    record_mjd: Optional[float] = None    # MJD key of the anthealth record that answered
    error: str = ""                       # why the lookup failed ("" = it answered)

    @property
    def ok(self) -> bool:
        return not self.error

    @property
    def n(self) -> int:
        return len([x for x in self.csv.split(",") if x.strip()])

    def as_dict(self) -> Dict[str, object]:
        """For provenance.json: where the list came from and how long it is."""
        return {"source": "mnc.anthealth selfcorr", "python": self.python, "mjd": self.mjd,
                "record_mjd": self.record_mjd, "ok": self.ok, "n": self.n,
                **({"error": self.error} if self.error else {})}


def lookup_home() -> str:
    """Writable HOME for the lookup interpreter: $GSI_BADANTS_HOME, else <tmp>/gsi-badants-<user>.  astropy
    (imported by mnc) writes ~/.astropy and its cache, so a full or over-quota home makes the lookup fail."""
    explicit = os.environ.get("GSI_BADANTS_HOME")
    if explicit:
        return explicit
    try:
        user = getpass.getuser()
    except Exception:                     # no passwd entry / no USER in the environment
        user = str(os.getuid())
    return os.path.join(tempfile.gettempdir(), f"gsi-badants-{user}")


def lookup_env(home: Optional[str] = None) -> Dict[str, str]:
    """The lookup subprocess's environment: this one with HOME, XDG_CACHE_HOME and XDG_CONFIG_HOME in `home`
    (default lookup_home()).  If that directory cannot be made, the environment is left as it is."""
    home = home or lookup_home()
    try:
        for sub in (".cache", ".config"):
            os.makedirs(os.path.join(home, sub), exist_ok=True)
    except OSError as e:
        log.warning("WARNING: bad-antenna lookup home %s cannot be made (%s); using the current HOME", home, e)
        return dict(os.environ)
    return dict(os.environ, HOME=home, XDG_CACHE_HOME=os.path.join(home, ".cache"),
                XDG_CONFIG_HOME=os.path.join(home, ".config"))


def _tail(text: str) -> str:
    text = (text or "").strip()
    return text if len(text) <= _ERROR_TAIL_CHARS else "..." + text[-_ERROR_TAIL_CHARS:]


def _run_snippet(code: str, python: str, home: Optional[str], timeout: float,
                 attempts: int) -> Tuple[Optional[str], str]:
    """Run `code` with `python` up to `attempts` times.  Returns (the text after the GSI_BADANTS= marker, "")
    from the first attempt that exits 0 with a marker line, else (None, why the last attempt failed)."""
    why = "not run"
    for _ in range(max(1, attempts)):
        try:
            p = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=timeout,
                               env=lookup_env(home))
        except subprocess.TimeoutExpired:
            why = f"{python}: no answer in {timeout:.0f} s"
            continue
        except OSError as e:                  # missing or broken interpreter
            why = f"{python}: {e}"
            continue
        line = next((ln[len(_BADANT_PREFIX):].strip() for ln in (p.stdout or "").splitlines()
                     if ln.startswith(_BADANT_PREFIX)), None)
        if p.returncode == 0 and line is not None:
            return line, ""
        why = (f"{python}: exit {p.returncode}"
               f"{', no ' + _BADANT_PREFIX + ' line' if line is None else ''}; output tail:\n"
               f"{_tail(p.stderr) or _tail(p.stdout) or '(none)'}")
    return None, why


def _report(res: BadantsLookup, label: str) -> None:
    """A failed or empty lookup is never silent: the run goes on without bad antennas, so say so."""
    what = f" for {label}" if label else ""
    if not res.ok:
        log.warning("WARNING: bad-antenna lookup FAILED%s (MJD %.5f): NO antennas are flagged as bad. %s",
                    what, res.mjd, res.error)
    elif res.n == 0:
        rec = "" if res.record_mjd is None else f", record {res.record_mjd}"
        log.warning("WARNING: bad-antenna lookup%s (MJD %.5f, %s%s) answered with NO bad antennas",
                    what, res.mjd, res.python, rec)


def lookup_badants(mjd: float, python: str, home: Optional[str] = None, label: str = "",
                   timeout: float = LOOKUP_TIMEOUT_S, attempts: int = LOOKUP_ATTEMPTS) -> BadantsLookup:
    """Bad correlator numbers of the anthealth 'selfcorr' record at or before `mjd`, looked up with `python`
    (HOME in `home`, see lookup_env).  A failure, or a time with no record, gives a BadantsLookup with
    `error` set and no antennas; it and an empty answer are logged as warnings (`label` names the caller)."""
    code = _BADANT_REC_SNIPPET.format(mjd=mjd, prefix=_BADANT_PREFIX)
    line, why = _run_snippet(code, python, home, timeout, attempts)
    if line is None:
        res = BadantsLookup(mjd, python, error=why)
    else:
        key, _, csv = line.partition(" ")
        try:
            rec = float(key) if key not in ("None", "") else None
        except ValueError:
            rec = None
            why = f"{python}: unreadable answer {line[:200]!r}"
        else:
            why = "" if rec is not None else f"{python}: no anthealth record at or before MJD {mjd:.5f}"
        res = (BadantsLookup(mjd, python, csv.strip(), rec) if not why
               else BadantsLookup(mjd, python, error=why))
    _report(res, label)
    return res


def badants(mjd: float, python: str, cache: Optional[Dict[float, str]] = None,
            home: Optional[str] = None, label: str = "") -> str:
    """Return bad correlator numbers as CSV, or an empty string on failure (logged as a warning)."""
    if cache is not None and mjd in cache:
        return cache[mjd]
    code = _BADANT_SNIPPET.format(mjd=mjd, prefix=_BADANT_PREFIX)
    line, why = _run_snippet(code, python, home, LOOKUP_TIMEOUT_S, LOOKUP_ATTEMPTS)
    val = line or ""
    _report(BadantsLookup(mjd, python, val, error="" if line is not None else why), label)
    if cache is not None:
        cache[mjd] = val
    return val


def badants_record(mjd: float, python: str, home: Optional[str] = None) -> Tuple[Optional[float], str]:
    """(MJD key of the anthealth record used, bad correlator numbers as CSV) for `mjd`, or (None, "")
    on failure (an existing record with no bad antennas gives (key, "")).  The lookup returns the newest daily record keyed at or before `mjd` (records are keyed
    at ~08:00 UTC of their date and written hours later), so the answer for a night changes once that
    night's record is written: the nightly pins one list per night (scripts/run_nightly_lst.py)."""
    res = lookup_badants(mjd, python, home=home, label="the night's pinned list")
    return (res.record_mjd, res.csv) if res.ok else (None, "")


def flag_badants(ms: Path, badants_csv: str) -> None:
    if not badants_csv:
        return
    from .casarun import run_py
    run_py(f"from casatasks import flagdata\n"
           f"flagdata(vis='{ms}', mode='manual', antenna='{badants_csv}', "
           f"flagbackup=False)")


def aoflag(ms: Path, strategy: str, threads: int, aoflagger_bin: str = "aoflagger"
           ) -> None:
    subprocess.run([aoflagger_bin, "-j", str(threads), "-strategy", strategy,
                    str(ms)], check=True, capture_output=True)
