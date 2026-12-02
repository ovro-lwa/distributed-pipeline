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
_UNITS = {"": (1.0, False), "m": (1.0, False), "km": (1.0e3, False),
          "lambda": (1.0, True), "klambda": (1.0e3, True), "mlambda": (1.0e6, True)}
_NUM = r"([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"
_RANGE = re.compile(rf"^{_NUM}\s*~\s*{_NUM}\s*([a-zA-Z]*)$")
_BOUND = re.compile(rf"^([<>])\s*{_NUM}\s*([a-zA-Z]*)$")


def parse_uvrange(expr: str) -> List[Tuple[float, float, bool]]:
    """CASA uvrange string -> [(lo, hi, in_wavelengths)] whose union is selected.

    'a~b<unit>' is the closed range [a, b]; '<a<unit>' and '>a<unit>' are open bounds (lo = -inf or
    hi = inf); units m (default), km, lambda, klambda, Mlambda.  '' selects all rows."""
    out = []
    for term in filter(None, (p.strip() for p in expr.split(","))):
        m = _RANGE.match(term)
        if m:
            lo, hi, unit = float(m.group(1)), float(m.group(2)), m.group(3)
        else:
            m = _BOUND.match(term)
            if not m:
                raise ValueError(f"Unsupported uvrange term: {term!r}")
            value, unit = float(m.group(2)), m.group(3)
            lo, hi = (value, np.inf) if m.group(1) == ">" else (-np.inf, value)
        if unit.lower() not in _UNITS:
            raise ValueError(f"Unsupported uvrange unit: {unit!r}")
        scale, in_lambda = _UNITS[unit.lower()]
        out.append((lo * scale, hi * scale, in_lambda))
    return out


def select_rows(uvw: np.ndarray, ref_freq: float, expr: str) -> np.ndarray:
    """Boolean row mask of the uvrange selection (True = selected): sqrt(u^2 + v^2), in wavelengths at
    the SPW REF_FREQUENCY.  Closed ranges include their ends, open bounds are strict.  An empty
    expression selects all rows."""
    ranges = parse_uvrange(expr) if expr else []
    if not ranges:
        return np.ones(uvw.shape[0], bool)
    uvd = np.hypot(uvw[:, 0], uvw[:, 1])
    sel = np.zeros(uvd.size, bool)
    for lo, hi, lam in ranges:
        d = uvd * (ref_freq / C_LIGHT) if lam else uvd
        if np.isfinite(lo) and np.isfinite(hi):
            sel |= (d >= lo) & (d <= hi)
        else:
            sel |= (d > lo) & (d < hi)
    return sel
