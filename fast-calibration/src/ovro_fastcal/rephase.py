"""Phase-centre change of in-memory visibilities, bit-identical to production's chgcentre call.

Production rotates the concatenated MS with ``chgcentre <ms> <RA> <Dec>`` (pipeline_utils.set_phase_center,
WSClean's chgcentre in /opt/bin).  For every row chgcentre (wsclean/chgcentre/main.cpp, processField)

* computes the J2000 UVW of every antenna at the row's TIME for the new direction (calculateUVW:
  antenna position minus the array position, an ITRF baseline converted to J2000 with casacore measures,
  then MVuvw), once per distinct TIME, and sets UVW = uvw[ANTENNA1] - uvw[ANTENNA2];
* multiplies the visibilities by exp(i phi), phi = -2 pi (w_new - w_old) / lambda_channel with
  lambda = c / nu evaluated in long double (aocommon BandData::ChannelWavelength), sin/cos in double,
  each product formed in double and rounded to single precision (rotateVisibilities);
* writes the new direction to FIELD PHASE_DIR (DELAY_DIR and REFERENCE_DIR are left alone).

This module does the same on arrays read from the raw subband MSs (prepare.read_raw_subband):

* UVW: ``uvw_engine="chgcentre"`` (default) runs the chgcentre binary itself with ``-only-uvw`` on a
  small metadata-only MS (ANTENNA1/2, TIME, UVW and the subtables, no visibilities), so the new UVW are
  chgcentre's own, bit for bit.  ``uvw_engine="measures"`` computes them with python-casacore's measures
  (same conversion chain); it agrees to ~2e-12 m but not bitwise, which changes ~2e-5 of the rotated
  visibilities in the last bit.  It needs chgcentre's measures data (site_config.MEASURES_DIRECTORY,
  through CASARCFILES; the pipeline sets it for its workers) and refuses to run with other data, which
  would put the UVW off by up to centimetres.
* The rotation (cpu_kernels.rotate_visibilities) repeats chgcentre's arithmetic operation by operation:
  given chgcentre's UVW its output is bit-identical (2026-12-02 data, verified on whole subbands).
* PHASE_DIR is written as casacore stores an MDirection made from (ra, dec): (atan2(y, x), asin(z)) of
  its direction cosines (field_direction).
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

C_LIGHT = 299792458.0
# M_PIl of glibc's math.h (the value aocommon's parser multiplies by, in long double)
_PI_L = np.longdouble("3.141592653589793238462643383279502884")
UVW_ENGINES = ("chgcentre", "measures")


def _sexagesimal(text: str, first: str) -> Tuple[bool, int, int, np.longdouble]:
    """Sign and the three fields of '<a><first><b>m<c>s' as aocommon reads them (strtol, strtol, strtold)."""
    s = text.strip()
    negative = s.startswith("-")
    a, rest = s.split(first, 1)
    b, rest = rest.split("m", 1)
    if not rest.endswith("s"):
        raise ValueError(f"cannot parse {text!r}: missing 's'")
    return negative, int(a), int(b), np.longdouble(rest[:-1])


def parse_ra(text: str) -> float:
    """RA string '00h00m00.000s' -> rad, as aocommon::RaDecCoord::ParseRA (long double, then double)."""
    neg, h, m, s = _sexagesimal(text, "h")
    L = np.longdouble
    sign = -1 if neg else 1
    # aocommon: (hrs / 24 +- mins / (24 * 60) +- secs / (24 * 60 * 60)) * 2 * M_PIl; strtol keeps the sign of hrs
    val = L(h) / L(24.0) + sign * (L(m) / (L(24.0) * L(60.0))) + sign * (s / (L(24.0) * L(60.0) * L(60.0)))
    return float(val * L(2.0) * _PI_L)


def parse_dec(text: str) -> float:
    """Dec string '+00d00m00.000s' -> rad, as aocommon::RaDecCoord::ParseDec (long double, then double)."""
    neg, d, m, s = _sexagesimal(text, "d")
    L = np.longdouble
    sign = -1 if neg else 1
    val = L(d) / L(360.0) + sign * (L(m) / (L(360.0) * L(60.0))) + sign * (s / (L(360.0) * L(60.0) * L(60.0)))
    return float(val * L(2.0) * _PI_L)


def field_direction(ra: float, dec: float) -> Tuple[float, float]:
    """(ra, dec) as casacore stores MDirection(MVDirection(ra, dec)) in a FIELD direction column."""
    x, y, z = np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)
    return float(np.arctan2(y, x)), float(np.arcsin(z))


def channel_wavelengths(freqs: np.ndarray) -> np.ndarray:
    """c / nu per channel, in long double then rounded to double (aocommon BandData::ChannelWavelength)."""
    return (np.longdouble(C_LIGHT) / np.asarray(freqs, np.float64).astype(np.longdouble)).astype(np.float64)


def phase_shift(w_new: np.ndarray, w_old: np.ndarray) -> np.ndarray:
    """chgcentre's shiftFactor per row, -2 pi (w_new - w_old) [m] (no l/m shift)."""
    return -2.0 * np.pi * (np.asarray(w_new, np.float64) - np.asarray(w_old, np.float64))


def rotate(vis: np.ndarray, uvw_new: np.ndarray, uvw_old: np.ndarray, freqs: np.ndarray, threads: int = 1) -> None:
    """In place: chgcentre's phase rotation of vis (nrow, nchan, ncorr) complex64 from uvw_old to uvw_new."""
    from .cpu_kernels import rotate_visibilities, rotate_visibilities_parallel
    shift = phase_shift(uvw_new[:, 2], uvw_old[:, 2])
    lam = channel_wavelengths(freqs)
    if threads > 1:
        import numba
        prev = numba.get_num_threads()
        numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
        try:
            rotate_visibilities_parallel(vis, shift, lam)
        finally:
            numba.set_num_threads(prev)
    else:
        rotate_visibilities(vis, shift, lam)


# ---------------------------------------------------------------- new UVW

METADATA_SUBTABLES = ("ANTENNA", "FIELD", "OBSERVATION", "SPECTRAL_WINDOW", "DATA_DESCRIPTION", "POLARIZATION")


class ChgcentreUvw:
    """New UVW of a subband's rows computed by chgcentre itself (``-only-uvw``) on a metadata-only MS.

    start() writes the MS `work_ms` (the rows' ANTENNA1, ANTENNA2, TIME and UVW, FIELD_ID = DATA_DESC_ID = 0,
    and the subtables chgcentre reads, copied from `template_ms`, one of the input MSs; no visibilities) and
    launches chgcentre on it; result() waits, reads the new UVW (nrow, 3) and removes `work_ms`.  In between
    the caller can read the visibilities: chgcentre runs in its own process."""

    def __init__(self, chgcentre: str, template_ms: str, antenna1: np.ndarray, antenna2: np.ndarray,
                 time: np.ndarray, uvw: np.ndarray, ra_str: str, dec_str: str, work_ms: str):
        self.args = (chgcentre, template_ms, antenna1, antenna2, time, uvw, ra_str, dec_str)
        self.work_ms = work_ms
        self.proc: Optional[subprocess.Popen] = None

    def start(self) -> "ChgcentreUvw":
        from casacore.tables import default_ms, table
        chgcentre, template_ms, antenna1, antenna2, time, uvw, ra_str, dec_str = self.args
        work_ms = self.work_ms
        shutil.rmtree(work_ms, ignore_errors=True)
        default_ms(work_ms).close()
        try:
            for sub in METADATA_SUBTABLES:
                shutil.rmtree(os.path.join(work_ms, sub))
                shutil.copytree(os.path.join(template_ms, sub), os.path.join(work_ms, sub))
            n = int(time.size)
            t = table(work_ms, readonly=False, ack=False)
            try:
                t.addrows(n)
                t.putcol("ANTENNA1", np.asarray(antenna1, np.int32))
                t.putcol("ANTENNA2", np.asarray(antenna2, np.int32))
                t.putcol("TIME", np.asarray(time, np.float64))
                t.putcol("UVW", np.asarray(uvw, np.float64))
                t.putcol("FIELD_ID", np.zeros(n, np.int32))
                t.putcol("DATA_DESC_ID", np.zeros(n, np.int32))
            finally:
                t.close()
            self.proc = subprocess.Popen([chgcentre, "-only-uvw", work_ms, ra_str, dec_str], stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, text=True)
        except BaseException:
            shutil.rmtree(work_ms, ignore_errors=True)
            raise
        return self

    def result(self) -> np.ndarray:
        from casacore.tables import table
        if self.proc is None:
            self.start()
        try:
            out, _ = self.proc.communicate()
            if self.proc.returncode != 0:
                raise RuntimeError(f"chgcentre -only-uvw failed (exit {self.proc.returncode}): {out[-2000:]}")
            if "WARNING" in out:
                log.warning("chgcentre: %s", out.strip().splitlines()[-1])
            with table(self.work_ms, ack=False) as t:
                return t.getcol("UVW")
        finally:
            shutil.rmtree(self.work_ms, ignore_errors=True)


def uvw_with_chgcentre(chgcentre: str, template_ms: str, antenna1: np.ndarray, antenna2: np.ndarray,
                       time: np.ndarray, uvw: np.ndarray, ra_str: str, dec_str: str, work_ms: str) -> np.ndarray:
    """New UVW of the given rows computed by chgcentre itself (ChgcentreUvw, synchronously).  Returns (nrow, 3)."""
    return ChgcentreUvw(chgcentre, template_ms, antenna1, antenna2, time, uvw, ra_str, dec_str, work_ms).start().result()


def array_position_itrf(telescope: str, antenna_xyz: np.ndarray, dm=None) -> np.ndarray:
    """chgcentre's ArrayPosition: the casacore observatory position of `telescope` in ITRF [m], else the
    first antenna."""
    from casacore.measures import measures
    dm = dm or measures()
    try:
        pos = dm.measure(dm.observatory(telescope), "ITRF")
    except RuntimeError:
        log.warning("Observatory %r unknown to casacore: using the first antenna as array position", telescope)
        return np.asarray(antenna_xyz[0], np.float64)
    lon, lat, rad = pos["m0"]["value"], pos["m1"]["value"], pos["m2"]["value"]
    return np.array([rad * np.cos(lat) * np.cos(lon), rad * np.cos(lat) * np.sin(lon), rad * np.sin(lat)])


def configured_measures_directory() -> Optional[str]:
    """measures.directory of the casarc files casacore reads (CASARCFILES, else ~/.casarc), last one wins;
    None if none sets it (python-casacore then uses its own, possibly stale, data)."""
    files = [f for f in os.environ.get("CASARCFILES", "").replace(":", " ").split() if f]
    if not files:
        files = [os.path.expanduser("~/.casarc")]
    found = None
    for path in files:
        try:
            with open(path) as f:
                for line in f:
                    key, _, value = line.partition(":")
                    if key.strip() == "measures.directory" and value.strip():
                        found = value.strip()
        except OSError:
            continue
    return found


def check_measures_directory(expected: Optional[str] = None) -> None:
    """Raise unless casacore in this process reads the measures data chgcentre uses (site_config.MEASURES_DIRECTORY):
    with other data (e.g. the CASA environment's casadata, IERS ending 2023-11) the measures UVW are off by up
    to centimetres.  CASARCFILES must be set before casacore is first used in the process."""
    from . import site_config
    expected = expected or site_config.MEASURES_DIRECTORY
    found = configured_measures_directory()
    if found is None or os.path.realpath(found) != os.path.realpath(expected):
        raise RuntimeError(f"the measures UVW engine needs casacore's measures data {expected} (that of chgcentre); "
                           f"this process reads {found or 'the python-casacore default'}: start it with CASARCFILES "
                           f"naming a casarc with 'measures.directory: {expected}', or use the chgcentre engine")


def uvw_with_measures(antenna_xyz: np.ndarray, telescope: str, antenna1: np.ndarray, antenna2: np.ndarray,
                      time: np.ndarray, ra: float, dec: float, check_data: bool = True) -> np.ndarray:
    """New UVW of the given rows with python-casacore's measures (chgcentre's calculateUVW per antenna and
    distinct TIME).  Agrees with chgcentre to ~1e-12 m when both use the same measures data; check_data
    (default) raises unless they do (check_measures_directory)."""
    from casacore.measures import measures
    from casacore.quanta import quantity
    if check_data:
        check_measures_directory()
    dm = measures()
    ref = array_position_itrf(telescope, antenna_xyz, dm)
    rel = np.asarray(antenna_xyz, np.float64) - ref
    direction = dm.direction("J2000", quantity(ra, "rad"), quantity(dec, "rad"))
    position = dm.position("ITRF", *(quantity(float(v), "m") for v in ref))
    out = np.empty((time.size, 3))
    for t in np.unique(time):
        dm.do_frame(dm.epoch("UTC", quantity(float(t), "s")))
        dm.do_frame(position)
        dm.do_frame(direction)
        bl = dm.baseline("ITRF", quantity(rel[:, 0], "m"), quantity(rel[:, 1], "m"), quantity(rel[:, 2], "m"))
        per_ant = np.asarray(dm.to_uvw(bl)["xyz"].get_value("m")).reshape(-1, 3)
        rows = time == t
        out[rows] = per_ant[antenna1[rows]] - per_ant[antenna2[rows]]
    return out


def new_uvw(cols: Dict[str, np.ndarray], ra_str: str, dec_str: str, template_ms: str, *, engine: str = "chgcentre",
            chgcentre: Optional[str] = None, work_ms: Optional[str] = None, telescope: str = "",
            antenna_xyz: Optional[np.ndarray] = None, check_data: bool = True) -> np.ndarray:
    """chgcentre's new UVW of the rows of `cols` (antenna1, antenna2, time, uvw) for the phase centre
    (ra_str, dec_str): by the chgcentre binary on a metadata-only MS (engine "chgcentre") or by
    python-casacore measures (engine "measures", needs telescope and antenna_xyz)."""
    if engine not in UVW_ENGINES:
        raise ValueError(f"unknown UVW engine {engine!r} (one of {UVW_ENGINES})")
    if engine == "chgcentre":
        if not chgcentre or not work_ms:
            raise ValueError("the chgcentre UVW engine needs the chgcentre binary and a work MS path")
        return uvw_with_chgcentre(chgcentre, template_ms, cols["antenna1"], cols["antenna2"], cols["time"],
                                  cols["uvw"], ra_str, dec_str, work_ms)
    return uvw_with_measures(antenna_xyz, telescope, cols["antenna1"], cols["antenna2"], cols["time"],
                             parse_ra(ra_str), parse_dec(dec_str), check_data=check_data)


def apply_rephase(cols: Dict[str, np.ndarray], uvw: np.ndarray, ra_str: str, dec_str: str, threads: int = 1) -> None:
    """In place: rotate cols["data"] from cols["uvw"] to `uvw` and set uvw and phase_dir as chgcentre leaves them."""
    rotate(cols["data"], uvw, cols["uvw"], cols["freqs"], threads=threads)
    cols["uvw"] = uvw
    cols["phase_dir"] = np.array(field_direction(parse_ra(ra_str), parse_dec(dec_str)))


def rephase_columns(cols: Dict[str, np.ndarray], ra_str: str, dec_str: str, template_ms: str, *,
                    engine: str = "chgcentre", chgcentre: Optional[str] = None, work_ms: Optional[str] = None,
                    telescope: str = "", antenna_xyz: Optional[np.ndarray] = None, threads: int = 1,
                    check_data: bool = True) -> Dict[str, float]:
    """chgcentre on the columns of one subband, in place: new UVW (new_uvw), rotated DATA and new phase_dir
    (apply_rephase).  cols: prepare.read_raw_subband output.  Returns the seconds of the two parts."""
    import time as _time
    t0 = _time.time()
    uvw = new_uvw(cols, ra_str, dec_str, template_ms, engine=engine, chgcentre=chgcentre, work_ms=work_ms,
                  telescope=telescope, antenna_xyz=antenna_xyz, check_data=check_data)
    t1 = _time.time()
    apply_rephase(cols, uvw, ra_str, dec_str, threads=threads)
    return {"uvw": t1 - t0, "rotate": _time.time() - t1}
