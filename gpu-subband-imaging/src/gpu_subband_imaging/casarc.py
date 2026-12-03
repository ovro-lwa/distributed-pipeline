"""Where casacore finds its measures tables (leap seconds TAI_UTC, IERS EOP).

casacore reads ``measures.directory`` from the casarc files named by ``CASARCFILES`` (':'-separated) or
``~/.casarc``, else it searches its compiled-in data path.  Without the tables it prints "Cannot read leap second
table TAI_UTC" (SEVERE) once per process and goes on with less precision: the uvw / phase-centre rotations of the
prep and of the records then differ slightly from production's (gsi v6 validation, 82 MHz: dirty 1-h images
2e-4 to 2.4e-3 of the noise rms, which CLEAN amplifies to a few sigma at the brightest sources).  Production sets
``CASARCFILES`` (deploy/nightly/gsi_env.sh).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

DEFAULT_DATA = ("/usr/share/casacore/data", "/usr/local/share/casacore/data")
NEEDED = ("geodetic/TAI_UTC", "geodetic/IERSeop97")


def casarc_files() -> List[Path]:
    """The casarc files casacore reads: CASARCFILES (':'-separated) when set, else ~/.casarc."""
    env = os.environ.get("CASARCFILES")
    if env:
        return [Path(p).expanduser() for p in env.split(":") if p]
    return [Path("~/.casarc").expanduser()]


def measures_directory() -> Optional[str]:
    """The measures data directory casacore will use, or None when it has no usable one (no casarc entry and no
    compiled-in default with the tables)."""
    dirs: List[str] = []
    for f in casarc_files():
        try:
            for line in f.read_text().splitlines():
                key, _, val = line.partition(":")
                if key.strip() == "measures.directory" and val.strip():
                    dirs.append(val.strip())
        except OSError:
            continue
    dirs += list(DEFAULT_DATA)
    for d in dirs:
        if all((Path(d) / n).exists() for n in NEEDED):
            return d
    return None
