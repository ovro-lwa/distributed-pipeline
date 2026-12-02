"""Point-source model visibilities (replaces CASA `ft` of the production component list).

Production (add_sky_model.py) builds a component list of beam-weighted point sources with
tabular spectra (tabularframe='LSRK') and runs `ft(usescratch=True)`, which fills MODEL_DATA
with XX = YY = S(nu) * exp(sign * 2 pi i (u l + v m + w (n - 1)) nu / c) and XY = YX = 0
(CASA ComponentFTMachine / SkyComponent::visibility for an unpolarised point source).

The tabular spectrum is sampled at the channel frequencies as stored in the MS (TOPO), although
the list declares tabularframe='LSRK': checked against CASA 6.5 ft MODEL_DATA on 2026-12-02 data
(median |ratio - 1| = 6e-8, max 5e-5, i.e. float32 rounding; an LSRK conversion gives 1e-3
errors at band edges).  Linear interpolation between table points, clamped at the ends.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

log = logging.getLogger(__name__)
C_LIGHT = 299792458.0


@dataclass
class PointSource:
    name: str
    ra: float              # J2000 rad (converted from the component-list frame)
    dec: float
    freqs_hz: np.ndarray   # tabular spectrum abscissa (in `frame`)
    flux_jy: np.ndarray
    frame: str = "LSRK"     # declared frame of the table (not applied, see module docstring)


def read_component_list(path: str) -> List[PointSource]:
    """Read the component list written by add_sky_model.main (point sources, tabular spectra)."""
    import casatools
    cl = casatools.componentlist()
    me = casatools.measures()
    cl.open(path)
    out = []
    for i in range(cl.length()):
        dj = me.measure(cl.getrefdir(i), "J2000")
        comp = cl.getcomponent(i)
        sp = comp["spectrum"]
        out.append(PointSource(name=cl.getlabel(i), ra=float(dj["m0"]["value"]), dec=float(dj["m1"]["value"]),
                               freqs_hz=np.asarray(sp["tabFreqVal"], float), flux_jy=np.asarray(sp["ival"], float),
                               frame=sp["freqRef"]["refer"]))
    cl.close()
    return out


def lmn(ra: float, dec: float, ra0: float, dec0: float):
    """Direction cosines of (ra, dec) relative to the phase centre (ra0, dec0)."""
    dra = ra - ra0
    l = np.cos(dec) * np.sin(dra)
    m = np.sin(dec) * np.cos(dec0) - np.cos(dec) * np.sin(dec0) * np.cos(dra)
    n = np.sqrt(max(0.0, 1.0 - l * l - m * m))
    return l, m, n


def sample_spectrum(src: PointSource, f_frame: np.ndarray) -> np.ndarray:
    """Linear interpolation of the tabulated spectrum, clamped outside the table."""
    order = np.argsort(src.freqs_hz)
    return np.interp(f_frame, src.freqs_hz[order], src.flux_jy[order])


def predict(sources: Sequence[PointSource], uvw: np.ndarray, freqs_hz: np.ndarray, ra0: float,
            dec0: float, xp=np) -> np.ndarray:
    """Stokes-I model visibility (nrow, nchan) complex64 (the XX = YY value).

    uvw: (nrow, 3) metres as stored in the MS; (ra0, dec0): J2000 phase centre [rad].
    V = S(nu) exp(+2 pi i nu/c (u l + v m + w (n - 1))), the sign CASA ft gives for these MSs.
    xp: array module (numpy, or cupy to evaluate on the GPU; inputs are then copied to the device).
    """
    uvw = xp.asarray(uvw)
    out = xp.zeros((uvw.shape[0], freqs_hz.size), xp.complex128)
    k = xp.asarray(2.0 * np.pi * freqs_hz / C_LIGHT)
    for s in sources:
        l, m, n = lmn(s.ra, s.dec, ra0, dec0)
        flux = xp.asarray(sample_spectrum(s, freqs_hz))
        delay = uvw[:, 0] * l + uvw[:, 1] * m + uvw[:, 2] * (n - 1.0)
        out += flux[None, :] * xp.exp(1j * delay[:, None] * k[None, :])
    return out.astype(xp.complex64)
