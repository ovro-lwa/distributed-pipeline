"""Astropy without network access in worker processes, with the same IERS-A data as the main process.

astropy's default Earth orientation table (IERS_Auto) is the IERS-A file finals2000A.all from the
download cache, refreshed from the network when its predictions are more than 30 days old.  The
pipeline's main process (and production) use it that way; the chgcentre zenith string, for example,
depends on it (with astropy's bundled IERS-B, which ends in 2023, the RA/Dec string changes).  A
worker that tries a refresh or a cache write can stall where HOME is full, so the QA and plot workers
load the file the main process resolved, never refresh it and have internet access disabled.
"""
from __future__ import annotations

import logging
from typing import Optional

log = logging.getLogger(__name__)


def cached_iers_a() -> Optional[str]:
    """Path of the IERS-A file astropy's IERS_Auto uses (download cache; fetched once if missing), or None."""
    from astropy.utils import iers
    from astropy.utils.data import download_file
    for url in (iers.conf.iers_auto_url, iers.conf.iers_auto_url_mirror):
        try:
            return download_file(url, cache=True)
        except Exception as exc:  # network or cache failure: try the mirror, then give up
            log.warning("IERS-A not available from %s: %s", url, exc)
    return None


def use_offline_astropy(iers_a_path: Optional[str]) -> None:
    """In this process: IERS_Auto from `iers_a_path` (as IERS_Auto.open reads it), no refresh, no internet.

    Without a path the table is left to astropy, but downloads are still disabled (astropy then falls
    back to IERS-B with a warning)."""
    from astropy.utils import data, iers
    iers.conf.auto_max_age = None
    if iers_a_path:
        table = iers.IERS_Auto.read(file=iers_a_path)
        table.meta["data_url"] = str(iers_a_path)
        iers.IERS_Auto.iers_table = table
        iers.earth_orientation_table.set(table)
    data.conf.allow_internet = False
