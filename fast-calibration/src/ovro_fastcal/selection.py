"""CASA MSSelection uv-range semantics, as used by `bandpass(uvrange=...)`.

A uvrange string is a comma-separated list of ranges ('a~b', '>a', '<b', units m, km, lambda,
klambda, Mlambda); a row is selected if its uv distance sqrt(u^2 + v^2) lies in ANY of them, and
wavelength units are converted with the SPW REF_FREQUENCY (one value per row, not per channel).
Consequence for production: '>5lambda,<350lambda' is the union of '>5' and '<350', i.e. every row
(CASA log: only the autocorrelations are removed by the selection); the intended 5-350 lambda cut is
'5~350lambda'.  The fast pipeline reproduces the production selection as written.
"""
from __future__ import annotations

import re
from typing import List, Tuple

import numpy as np

C_LIGHT = 299792458.0
_UNITS = {"m": 1.0, "km": 1e3, "lambda": None, "klambda": 1e3, "mlambda": 1e6}
_PART = re.compile(r"^\s*(?P<op>[<>]?)\s*(?P<a>[0-9.eE+-]+)\s*(?:~\s*(?P<b>[0-9.eE+-]+))?\s*(?P<unit>[a-zA-Z]*)\s*$")


def parse_uvrange(expr: str) -> List[Tuple[float, float, bool]]:
    """[(lo, hi, in_wavelengths)], lo/hi in metres or wavelengths."""
    out = []
    for part in filter(None, (p.strip() for p in expr.split(","))):
        m = _PART.match(part)
        if not m:
            raise ValueError(f"cannot parse uvrange part {part!r}")
        unit = (m.group("unit") or "m").lower()
        if unit not in _UNITS:
            raise ValueError(f"unknown uvrange unit {unit!r}")
        lam = unit.endswith("lambda")
        scale = 1.0 if unit == "lambda" else _UNITS[unit]
        a = float(m.group("a")) * scale
        if m.group("b") is not None:
            lo, hi = a, float(m.group("b")) * scale
        elif m.group("op") == ">":
            lo, hi = a, np.inf
        elif m.group("op") == "<":
            lo, hi = 0.0, a
        else:
            lo = hi = a
        out.append((lo, hi, lam))
    return out


def select_rows(uvw: np.ndarray, ref_freq: float, expr: str) -> np.ndarray:
    """Boolean row mask of the uvrange selection (True = selected). Empty expression selects all."""
    uvd = np.hypot(uvw[:, 0], uvw[:, 1])
    ranges = parse_uvrange(expr) if expr else []
    if not ranges:
        return np.ones(uvd.size, bool)
    sel = np.zeros(uvd.size, bool)
    for lo, hi, lam in ranges:
        d = uvd * ref_freq / C_LIGHT if lam else uvd
        sel |= (d >= lo) & (d <= hi)
    return sel
