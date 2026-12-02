"""Step 5 (imaging) of the fast calibration pipeline: production's QA images made on the GPU.

Production (imaging.py of the calibration pipeline) runs seven WSClean 3.4 jobs one after the other
on the concatenated calibrated MS: for each modelled source (Cyg A, Cas A) a chgcentre to the
source, a 512 x 512 "spectrum" run (one joined channel per live SPW) and a "scintillation" run
(one image per integration and live SPW); then a chgcentre to zenith at the observation midpoint
and three 4096 x 4096 full-sky runs (18-41, 41-64, 64-82 MHz, one joined channel per live SPW).

Here the same products are made by the GPU imager (``_gpu_imager``) directly from the calibrated
per-subband MSs, in subprocesses of the GPU environment's Python (``ImagingConfig.gpu_python``),
one per configured GPU, the seven runs shared between them.  The WSClean parameters are read from
production's pipeline_config (``ImagingConfig.from_production``); the output directories and FITS
names are those production writes and QA reads.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

SPECTRUM_DIR = "spectrum_images"
SCINTILLATION_DIR = "scintillation_images"
ALLSKY_DIR = "all_sky_images"
# production _determine_channel_ranges: nominal subband MHz 18 <= f < 41, 41 <= f < 64, 64 <= f <= 82
FULLSKY_BANDS: Tuple[Tuple[str, int, int], ...] = (("18-41MHz", 18, 40), ("41-64MHz", 41, 63), ("64-82MHz", 64, 82))
# GPU seconds of one product (15 subbands, one hour, RTX A4000), to share the products between GPUs
PRODUCT_COST = {"spectrum": 24.0, "scintillation": 31.0, "fullsky": 34.0}
FULLSKY_COST = {"41-64MHz": 51.0}

# WSClean options set per run by the pipeline or without effect on the images
_IGNORED_OPTIONS = {"pol", "no-update-model-required", "data-column", "mem", "abs-mem", "parallel-reordering",
                    "quiet", "j", "channels-out", "intervals-out", "spws", "channel-range"}


@dataclass(frozen=True)
class CleanSpec:
    """The WSClean options of one production imaging run that the GPU imager emulates."""

    size: int
    scale_deg: float
    robust: float
    taper_inner_tukey: float = 0.0
    niter: int = 0
    gain: float = 0.1
    mgain: float = 1.0
    threshold: float = 0.0
    auto_mask: float = 0.0
    auto_threshold: float = 0.0
    local_rms: bool = False
    local_rms_window: float = 25.0
    horizon_deg: Optional[float] = None
    join_channels: bool = False
    fit_spectral_pol: int = 0

    @classmethod
    def from_wsclean(cls, params: Mapping[str, object]) -> "CleanSpec":
        """Parse a production WSClean parameter dict (WSCLEAN_BASE_PARAMS updated with a product's).

        Options the emulation does not implement raise ValueError, so that a production parameter
        change cannot silently give different images."""
        p = dict(params)
        if str(p.get("pol", "I")) != "I":
            raise ValueError(f"only -pol I is emulated, not {p['pol']}")
        size = str(p.pop("size")).split()
        if len(size) != 2 or size[0] != size[1]:
            raise ValueError(f"only square images are emulated, not -size {size}")
        weight = str(p.pop("weight")).split()
        if weight[0] != "briggs" or len(weight) != 2:
            raise ValueError(f"only -weight briggs <robust> is emulated, not {weight}")
        kw: Dict[str, object] = dict(size=int(size[0]), scale_deg=float(p.pop("scale")), robust=float(weight[1]))
        horizon = p.pop("horizon-mask", None)
        if horizon is not None:
            kw["horizon_deg"] = float(str(horizon).replace("deg", ""))
        conv = {"taper-inner-tukey": ("taper_inner_tukey", float), "niter": ("niter", int), "gain": ("gain", float),
                "mgain": ("mgain", float), "threshold": ("threshold", float), "auto-mask": ("auto_mask", float),
                "auto-threshold": ("auto_threshold", float), "local-rms": ("local_rms", bool),
                "local-rms-window": ("local_rms_window", float), "join-channels": ("join_channels", bool),
                "fit-spectral-pol": ("fit_spectral_pol", int)}
        for key, value in p.items():
            if key in conv:
                name, typ = conv[key]
                kw[name] = typ(value)
            elif key not in _IGNORED_OPTIONS:
                raise ValueError(f"WSClean option -{key} is not emulated by the GPU imager")
        return cls(**kw)


@dataclass
class ProductRequest:
    """One WSClean run: output prefix, options, subband range and whether it has -intervals-out."""

    prefix: str
    kind: str                     # spectrum, scintillation or fullsky
    spec: CleanSpec
    min_mhz: int = 0
    max_mhz: int = 1000
    per_interval: bool = False
    chan_avg: int = 1             # channels averaged before gridding (bandwidth smearing; small fields only)
    accuracy: float = 1e-4        # gridding accuracy (NUFFT and w-term factorisation)
    cost: float = 1.0             # expected GPU time (seconds), for sharing products between GPUs


@dataclass
class TargetRequest:
    """A phase centre (chgcentre "RA Dec" string; kind 'source' or 'zenith') and its products."""

    name: str
    kind: str
    radec: str
    products: List[ProductRequest] = field(default_factory=list)


@dataclass
class ImagingRequest:
    """Everything one GPU imager process needs (written as JSON)."""

    set_dir: str                  # Stokes-I set (_msread), complete once <set_dir>/READY exists
    targets: List[TargetRequest]
    gpu_cache_gb: float = 6.0
    nufft_pruned: bool = True
    wait_seconds: float = 1800.0

    def to_json(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: Mapping) -> "ImagingRequest":
        d = dict(d)
        d["targets"] = [TargetRequest(**dict(t, products=[ProductRequest(**dict(p, spec=CleanSpec(**p["spec"])))
                                                           for p in t["products"]]))
                        for t in d["targets"]]
        return cls(**d)


@dataclass
class ImagingConfig:
    """Production imaging parameters plus how the GPU imager is run."""

    spectrum: CleanSpec
    scintillation: CleanSpec
    fullsky: CleanSpec
    sources: Dict[str, str]                    # name -> chgcentre "RA Dec" (production PRIMARY_SOURCES)
    site: Dict[str, float]                     # lat_deg, lon_deg, height_m (production OVRO_LOCATION)
    gpu_python: str = sys.executable           # Python of the environment with CuPy, cuFINUFFT, ttcalx_imager
    gpus: Tuple[int, ...] = (0,)               # one imager process per GPU
    data_column: str = "DATA"                  # calibrated column of MS inputs
    read_procs: int = 8                        # MS reader processes
    gpu_cache_gb: float = 6.0                  # GPU memory for samples kept across major cycles (at most)
    nufft_pruned: bool = True                  # ttcalx_imager's pruned-FFT NUFFT (same transform, faster)
    source_chan_avg: int = 4                   # channels averaged for the 512 x 512 source images (1: none)
    # gridding accuracy: the source images need 1e-5 for CLEAN to pick WSClean's components around a
    # 30 kJy source (at 1e-4 the residual peak after the first major cycle is off by ~0.5 %, which changes
    # the later minor cycles); the full-sky images match WSClean at 1e-4
    source_accuracy: float = 1e-5
    fullsky_accuracy: float = 1e-4
    shm_dir: Optional[str] = "/dev/shm"        # RAM disk for the shared Stokes-I set (None: system temp)
    cpu_affinity: Optional[str] = None         # taskset -c list for the imager processes
    nice: int = 0
    scratch_dir: Optional[str] = None          # request/summary files and the CuPy kernel cache
    extra_env: Dict[str, str] = field(default_factory=dict)   # e.g. CASARCFILES (casacore measures data)

    @classmethod
    def from_production(cls, **overrides) -> "ImagingConfig":
        """WSClean parameters, sources and site from the vendored production pipeline_config."""
        from . import production
        cfg = production.module("pipeline_config")

        def spec(params: Mapping[str, object]) -> CleanSpec:
            p = dict(cfg.WSCLEAN_BASE_PARAMS)
            p.update(params)
            return CleanSpec.from_wsclean(p)

        sources = {name: d["skycoord"].to_string("hmsdms") for name, d in cfg.PRIMARY_SOURCES.items()
                   if "skycoord" in d}
        loc = cfg.OVRO_LOCATION
        site = dict(lat_deg=float(loc.lat.deg), lon_deg=float(loc.lon.deg), height_m=float(loc.height.value))
        base = cls(spectrum=spec(cfg.WSCLEAN_SPECTRUM_PARAMS), scintillation=spec(cfg.WSCLEAN_SCINTILLATION_PARAMS),
                   fullsky=spec(cfg.WSCLEAN_FULLSKY_PARAMS), sources=sources, site=site)
        return replace(base, **overrides)


def product_dirs(out_dir: Path) -> Dict[str, Path]:
    """Production's QA_website subdirectories (pipeline_utils.initialize_context)."""
    return {"spectrum": out_dir / SPECTRUM_DIR, "scintillation": out_dir / SCINTILLATION_DIR,
            "allsky": out_dir / ALLSKY_DIR}


def zenith_phase_centre(times: Sequence[float], site: Mapping[str, float]) -> str:
    """Zenith at the observation midpoint, as the RA/Dec string production passes to chgcentre.

    Production takes the midpoint of the input file time stamps (pipeline_utils.analyze_observation_metadata),
    which are the integration TIME [MJD s] truncated to whole seconds, and formats
    SkyCoord(alt=90, az=0).transform_to('icrs') with to_string('hmsdms') (imaging.change_phase_center)."""
    import numpy as np
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, SkyCoord
    from astropy.time import Time
    stamps = np.floor(np.asarray(times, float))
    mid = Time(0.5 * (stamps.min() + stamps.max()) / 86400.0, format="mjd", scale="utc")
    loc = EarthLocation(lat=site["lat_deg"] * u.deg, lon=site["lon_deg"] * u.deg, height=site["height_m"] * u.m)
    zenith = SkyCoord(alt=90 * u.deg, az=0 * u.deg, frame=AltAz(obstime=mid, location=loc))
    return zenith.transform_to("icrs").to_string("hmsdms")


def _inputs(calibrated: Sequence[Any], metadata_ms: Optional[str]) -> Tuple[List[Any], List[float], Any]:
    """Inputs as MS paths or in-memory subbands (``data.SubbandData``, also given as its saved directory),
    their integration times, and the array metadata (antenna positions and names from a subband MS: the MS
    inputs, ``metadata_ms`` or the subbands' ``extra['ms']``)."""
    import numpy as np
    from . import _msread
    items, times = [], []
    for x in calibrated:
        if isinstance(x, (str, os.PathLike)) and os.path.exists(os.path.join(str(x), "meta.json")):
            from .data import SubbandData
            x = SubbandData.load(str(x))
        if isinstance(x, (str, os.PathLike)):
            from casacore.tables import taql
            t = taql(f"select distinct TIME from '{x}'")
            times.extend(t.getcol("TIME").tolist())
            t.close()
            items.append(str(x))
        else:
            times.extend(np.unique(np.asarray(x.time)).tolist())
            items.append(x)
    ms = metadata_ms or next((x for x in items if isinstance(x, str)), None) or \
        next((x.extra.get("ms") for x in items if not isinstance(x, str) and x.extra.get("ms")), None)
    if ms is None:
        raise ValueError("antenna positions are needed: pass MS inputs, metadata_ms or SubbandData.extra['ms']")
    first = items[0]
    info = _msread.read_array_info(ms, None if isinstance(first, str) else tuple(first.phase_centre))
    return items, times, info


def plan_targets(dirs: Mapping[str, Path], time_identifier: str, sources: Sequence[str],
                 config: ImagingConfig, zenith: str) -> List[TargetRequest]:
    """Production's imaging runs: per source spectrum + scintillation, then the three full-sky bands."""
    targets = []
    for name in sources:
        if name not in config.sources:
            log.warning("Coordinates not found for %s; not imaged", name)
            continue
        targets.append(TargetRequest(name=name, kind="source", radec=config.sources[name], products=[
            ProductRequest(str(dirs["spectrum"] / f"{name}_spectrum_{time_identifier}"), "spectrum", config.spectrum,
                           chan_avg=config.source_chan_avg, accuracy=config.source_accuracy,
                           cost=PRODUCT_COST["spectrum"]),
            ProductRequest(str(dirs["scintillation"] / f"{name}_scintillation_{time_identifier}"), "scintillation",
                           config.scintillation, per_interval=True, chan_avg=config.source_chan_avg,
                           accuracy=config.source_accuracy, cost=PRODUCT_COST["scintillation"])]))
    targets.append(TargetRequest(name="Zenith", kind="zenith", radec=zenith, products=[
        ProductRequest(str(dirs["allsky"] / f"FullSky_zenith_{band}_{time_identifier}"), "fullsky", config.fullsky,
                       lo, hi, accuracy=config.fullsky_accuracy,
                       cost=FULLSKY_COST.get(band, PRODUCT_COST["fullsky"]))
        for band, lo, hi in FULLSKY_BANDS]))
    return targets


def split_targets(targets: Sequence[TargetRequest], n: int) -> List[List[TargetRequest]]:
    """Share the products between n imager processes (largest first, each to the least loaded process);
    each process gets the targets of its products, in the original order."""
    units = [(ti, p) for ti, t in enumerate(targets) for p in t.products]
    groups: List[List[Tuple[int, ProductRequest]]] = [[] for _ in range(max(1, min(n, len(units))))]
    load = [0.0] * len(groups)
    for ti, p in sorted(units, key=lambda u: -u[1].cost):
        i = load.index(min(load))
        groups[i].append((ti, p))
        load[i] += p.cost
    out = []
    for g in groups:
        mine = [replace(t, products=[p for p in t.products if any(p is q for _, q in g)])
                for t in targets]
        out.append([t for t in mine if t.products])
    return [g for g in out if g]


def _imager_command(config: ImagingConfig, request: str, summary: str) -> List[str]:
    cmd = [config.gpu_python, "-m", "ovro_fastcal._gpu_imager", request, summary]
    if config.nice:
        cmd = ["nice", "-n", str(config.nice)] + cmd
    if config.cpu_affinity:
        cmd = ["taskset", "-c", config.cpu_affinity] + cmd
    return cmd


def _imager_env(config: ImagingConfig, gpu: int, scratch: str) -> Dict[str, str]:
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([src] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("CUPY_CACHE_DIR", os.path.join(scratch, "cupy_cache"))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "4")
    env.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    env.update(config.extra_env)
    return env


def _forward(stream, prefix: str) -> None:
    for line in stream:
        line = line.rstrip()
        if line:
            log.info("%s %s", prefix, line)


def _start_imager(config: ImagingConfig, gpu: int, targets: List[TargetRequest], set_dir: str, tmp: str):
    req = ImagingRequest(set_dir=set_dir, targets=targets, gpu_cache_gb=config.gpu_cache_gb,
                         nufft_pruned=config.nufft_pruned)
    req_path = os.path.join(tmp, f"request_gpu{gpu}.json")
    sum_path = os.path.join(tmp, f"summary_gpu{gpu}.json")
    with open(req_path, "w") as f:
        json.dump(req.to_json(), f, indent=1)
    cmd = _imager_command(config, req_path, sum_path)
    log.info("GPU %d imaging %s: %s", gpu, ", ".join(os.path.basename(p.prefix) for t in targets for p in t.products),
             " ".join(cmd))
    proc = subprocess.Popen(cmd, env=_imager_env(config, gpu, config.scratch_dir or tmp),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    th = threading.Thread(target=_forward, args=(proc.stdout, f"[gpu{gpu}]"), daemon=True)
    th.start()
    return proc, th, sum_path


def run_imaging(calibrated: Sequence[Any], out_dir: Path, *, date_str: str, lst_str: str,
                config: ImagingConfig, sources: Optional[Sequence[str]] = None,
                metadata_ms: Optional[str] = None) -> Dict:
    """Make production's imaging products from the calibrated subbands.

    calibrated: per-subband calibrated data, preferably in memory as ``data.SubbandData`` (or its saved
    directory), else subband MS paths (DATA column, config.data_column).  They are converted once into a
    Stokes-I set on the RAM disk, shared by one imager process per GPU (started at once, so their CUDA
    start-up overlaps the conversion).  out_dir: the run's QA_website directory (production
    context['website_dir']); the products go to its spectrum_images, scintillation_images and
    all_sky_images subdirectories with production's names (time identifier <date_str>_<lst_str>).
    sources: the modelled sources to image (production context['model_sources']), default all of
    config.sources.  metadata_ms: a subband MS for antenna positions and names when the subbands carry
    no extra['ms'].  Returns the product directories, the files per WSClean-equivalent run
    ('files': {prefix: [paths]}), per-run imaging details ('products'), 'success' and 'timings'
    (per GPU and per stage)."""
    t0 = time.time()
    from . import _msread
    out_dir = Path(out_dir)
    dirs = product_dirs(out_dir)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    tid = f"{date_str}_{lst_str}"
    names = list(config.sources) if sources is None else list(sources)
    items, times, info = _inputs(calibrated, metadata_ms)
    log.info("Imaging %d subbands; sources %s", len(items), ", ".join(names) or "none")
    zenith = zenith_phase_centre(times, config.site)
    groups = split_targets(plan_targets(dirs, tid, names, config, zenith), len(config.gpus))
    result: Dict = {f"{k}_dir": str(v) for k, v in dirs.items()}
    result.update(files={}, products={}, timings={}, success=True)
    for d in (config.scratch_dir, config.shm_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fastcal_imaging_", dir=config.scratch_dir) as tmp, \
            tempfile.TemporaryDirectory(prefix="fastcal_stokes_i_", dir=config.shm_dir) as set_dir:
        procs = [(gpu, targets) + _start_imager(config, gpu, targets, set_dir, tmp)
                 for gpu, targets in zip(config.gpus, groups)]
        t1 = time.time()
        try:
            _msread.prepare_stokes_i(items, set_dir, info, config.data_column, config.read_procs)
            open(os.path.join(set_dir, "READY"), "w").close()
        except Exception:
            log.exception("Could not prepare the calibrated visibilities for imaging")
            for _, _, proc, _, _ in procs:
                proc.kill()
            raise
        result["timings"]["prepare Stokes I (read / convert)"] = time.time() - t1
        log.info("Stokes-I set of %d subbands ready in %.1f s", len(items), time.time() - t1)
        for gpu, targets, proc, th, sum_path in procs:
            rc = proc.wait()
            th.join()
            if rc != 0 or not os.path.exists(sum_path):
                log.error("GPU imager on GPU %d failed (exit %d)", gpu, rc)
                result["success"] = False
                continue
            with open(sum_path) as f:
                summary = json.load(f)
            result["files"].update(summary["files"])
            result["products"].update(summary["products"])
            result["timings"][f"gpu{gpu}"] = summary["timings"]
            expected = [prod.prefix for t in targets for prod in t.products]
            missing = [os.path.basename(x) for x in expected if x not in summary["files"]]
            if missing:
                log.warning("Not imaged: %s", ", ".join(missing))
    result["timings"]["total"] = time.time() - t0
    log.info("Imaging finished in %.1f s (%s)", result["timings"]["total"], "ok" if result["success"] else "FAILED")
    return result
