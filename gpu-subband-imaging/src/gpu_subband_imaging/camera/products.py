"""Names and places of the camera-mode hour products.

Camera mode writes its own (causally flagged) 10-min and 1-h images under ``<band dir>/camera/`` with the main
pipeline's names, so they never mix with archive products:

  camera/I/10min/<band>MHz-I-Taper-10min-<mid>-<kind>.fits     one per 10-min interval, as soon as it is final
  camera/V/10min/<band>MHz-V-Taper-10min-<mid>-image.fits
  camera/I/deep/<band>MHz-I-Deep-...-<kind>-<mid>.fits          at the end of the LST hour
  camera/V/deep/<band>MHz-V-Taper-Deep-image-<mid>.fits

With ``camera.two_stage`` the whole-hour AOFlagger's products go where hour mode puts them (``I/deep``,
``I/10min``, ``V/...``), named by hour_lst.place_products.  ``<mid>`` is the middle of the snapshot centre
times (start + 5 s) of the interval or of the hour, as in hour mode.
"""
from __future__ import annotations

import re
import shutil
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Sequence

from .. import lst
from .schedule import mid_time

CAMERA_DIR = "camera"
TEN_MIN = ("I-Taper-10min", "V-Taper-10min")
_ONE = re.compile(r"^(?P<band>\d+MHz)-(?P<prod>[IV]-Taper-10min)-(?P<kind>image|residual|model|psf|dirty)\.fits$")


def split_products(products: Sequence[str]) -> Dict[str, List[str]]:
    """hour_imaging.products -> {"interval": the 10-min ones, "deep": the rest}."""
    return dict(interval=[p for p in products if p in TEN_MIN], deep=[p for p in products if p not in TEN_MIN])


# a V product is made together with the I product of the same weighting (ttcalx_imager bands.ORCA_V_PRODUCTS)
V_WITH_I = {"V-Taper-Deep": "I-Deep-Taper-Robust-0", "V-Taper-10min": "I-Taper-10min"}


def product_groups(products: Sequence[str]) -> List[List[str]]:
    """The products of one products-engine request each: every I product with the V product made together with
    it, a V product without its I product on its own; in the configured order.  The hour end makes its products
    one group per request, so a real-time request waits for one image product at most."""
    products = list(products)
    groups = []
    for p in products:
        if V_WITH_I.get(p) in products:
            continue                                     # comes with its I product
        groups.append([p] + [v for v, i in V_WITH_I.items() if i == p and v in products])
    return groups


def centre_times(stems: Sequence[str]):
    return sorted(lst.frame_time(s) + timedelta(seconds=5) for s in stems)


def place_interval(work: Path, dest: Path, stems: Sequence[str]) -> List[str]:
    """Move a single-interval 10-min product set (``<prefix>-I-Taper-10min-<kind>.fits``) to
    dest/{I,V}/10min/<band>MHz-<prod>-<mid>-<kind>.fits, mid = middle of the interval's snapshot centre times."""
    mid = mid_time(centre_times(stems))
    moved = []
    for f in sorted(work.glob("*.fits")):
        m = _ONE.match(f.name)
        if not m:
            continue
        pol = m["prod"][0]
        dst = dest / pol / "10min" / f"{m['band']}-{m['prod']}-{mid}-{m['kind']}.fits"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(f), str(dst))
        moved.append(str(dst))
    return moved


def place_deep(work: Path, dest: Path, stems: Sequence[str]) -> List[str]:
    """Move 1-h (and, two-stage, 6-interval 10-min) products into dest/{I,V}/{deep,10min} with hour mode's names
    (hour_lst.place_products; ``stems`` = every snapshot of the hour, rejected ones included)."""
    from ..hour_lst import place_products
    return place_products(work, dest, list(stems))
