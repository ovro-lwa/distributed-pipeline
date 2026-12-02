import subprocess
import sys

import pytest

astropy = pytest.importorskip("astropy")

ZENITH = """
import sys
from astropy.time import Time
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
import astropy.units as u
mode = sys.argv[1]
if mode != "default":
    from ovro_fastcal import offline
    offline.use_offline_astropy(offline.cached_iers_a())
    from astropy.utils import data
    assert data.conf.allow_internet is False
loc = EarthLocation(lat=37.2398 * u.deg, lon=-118.2817 * u.deg, height=1183 * u.m)
t = Time("2026-12-02T02:09:33", scale="utc", location=loc)
c = SkyCoord(alt=90 * u.deg, az=0 * u.deg, frame=AltAz(obstime=t, location=loc)).icrs
print(c.ra.to_string(unit=u.hourangle, sep="hms", precision=3), c.dec.to_string(unit=u.deg, sep="dms", precision=3))
"""


def _iers_a_cached() -> bool:
    from astropy.utils import iers
    from astropy.utils.data import is_url_in_cache
    return any(is_url_in_cache(u) for u in (iers.conf.iers_auto_url, iers.conf.iers_auto_url_mirror))


@pytest.mark.skipif(not _iers_a_cached(), reason="no IERS-A file in the astropy download cache")
def test_offline_astropy_gives_the_default_zenith_string():
    run = [subprocess.run([sys.executable, "-c", ZENITH, m], capture_output=True, text=True, check=True).stdout
           for m in ("default", "offline")]
    assert run[0] == run[1] and run[0].strip()
