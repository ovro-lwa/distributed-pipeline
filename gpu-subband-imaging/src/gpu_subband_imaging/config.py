"""Load and validate the three YAML configuration files."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import yaml

DEFAULT_LUSTRE_WRITE_ROOT = "/lustre/pipeline/snapshots_gpu_pipeline"


def _allowed_lustre_write_roots() -> List[Path]:
    """Allowed Lustre write roots (GSI_ALLOWED_LUSTRE_WRITE_ROOT, ':'-separated)."""
    env = os.environ.get("GSI_ALLOWED_LUSTRE_WRITE_ROOT", DEFAULT_LUSTRE_WRITE_ROOT)
    return [Path(p) for p in env.split(os.pathsep) if p]


class ConfigError(ValueError):
    pass


def _require(d: dict, key: str, where: str):
    if key not in d:
        raise ConfigError(f"missing '{key}' in {where}")
    return d[key]


def _under(parent: Path, child: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _validate_lustre_write_path(label: str, path: Union[str, Path]) -> None:
    p = Path(path)
    allowed = _allowed_lustre_write_roots()
    if p.is_absolute() and p.parts[:2] == ("/", "lustre"):
        if not any(_under(root, p) for root in allowed):
            raise ConfigError(
                f"{label}={p} is a Lustre write path outside "
                f"{os.pathsep.join(str(r) for r in allowed)}"
            )


def _validate_lustre_write_roots(cluster: "ClusterConfig",
                                 pipeline: "PipelineConfig") -> None:
    """Keep configured Lustre writes inside the allowed output tree."""
    _validate_lustre_write_path("pipeline.output_root", pipeline.output_root)
    _validate_lustre_write_path("cluster.state_dir", cluster.state_dir)
    _validate_lustre_write_path("cluster.work_root", cluster.work_root)
    if pipeline.keep_ms_root:
        _validate_lustre_write_path("pipeline.keep_ms_root", pipeline.keep_ms_root)
    if pipeline.v3.archive_root:
        _validate_lustre_write_path("pipeline.v3.archive_root", Path(pipeline.v3.archive_root).resolve())


# ---- cluster ---------------------------------------------------------------

@dataclass(frozen=True)
class NodeSpec:
    alias: str
    gpus: List[int]
    disabled_gpus: List[int] = field(default_factory=list)
    skip: bool = False

    def usable_gpus(self) -> List[int]:
        return [g for g in self.gpus if g not in self.disabled_gpus]


@dataclass(frozen=True)
class ClusterConfig:
    state_dir: str
    max_feeders: int
    wsclean_threads: int
    aoflagger_threads: int
    free_core_budget: int
    work_root: str
    nodes: List[NodeSpec]
    archive_workers: int = 1          # parallel image+archive threads per GPU slot
    zest_recycle_files: int = 25      # restart the zest daemon after this many files (0 = never)

    def slots(self) -> List["Slot"]:
        return [Slot(n.alias, g) for n in self.nodes if not n.skip
                for g in n.usable_gpus()]


@dataclass(frozen=True)
class Slot:
    node: str
    gpu: int

    def __str__(self) -> str:
        return f"{self.node}:gpu{self.gpu}"


def load_cluster(path: Union[str, Path]) -> ClusterConfig:
    d = yaml.safe_load(Path(path).read_text())
    dfl = d.get("defaults", {})
    nodes = [NodeSpec(alias=_require(n, "alias", "node"),
                      gpus=list(_require(n, "gpus", "node")),
                      disabled_gpus=list(n.get("disabled_gpus", [])),
                      skip=bool(n.get("skip", False)))
             for n in _require(d, "nodes", "cluster.yaml")]
    return ClusterConfig(
        state_dir=_require(d.get("control", {}), "state_dir", "control"),
        max_feeders=int(dfl.get("max_feeders", 3)),
        wsclean_threads=int(dfl.get("wsclean_threads", 3)),
        aoflagger_threads=int(dfl.get("aoflagger_threads", 2)),
        free_core_budget=int(dfl.get("free_core_budget", 12)),
        work_root=dfl.get("work_root", "/fast/pipeline/gpu_peel"),
        nodes=nodes,
        archive_workers=int(dfl.get("archive_workers", 1)),
        zest_recycle_files=int(dfl.get("zest_recycle_files", 25)),
    )


# ---- subbands --------------------------------------------------------------

@dataclass(frozen=True)
class ImagingGeom:
    pixels: int
    scale: float          # deg/px


@dataclass(frozen=True)
class SubbandConfig:
    geom_by_band: Dict[int, ImagingGeom]

    def geom(self, band: int) -> ImagingGeom:
        if band not in self.geom_by_band:
            raise ConfigError(f"no imaging geometry for band {band}MHz")
        return self.geom_by_band[band]


def load_subbands(path: Union[str, Path]) -> SubbandConfig:
    d = yaml.safe_load(Path(path).read_text())
    tiers = {name: ImagingGeom(int(t["pixels"]), float(t["scale"]))
             for name, t in _require(d, "tiers", "subbands.yaml").items()}
    geom = {}
    for band, tier in _require(d, "bands", "subbands.yaml").items():
        if tier not in tiers:
            raise ConfigError(f"band {band} references unknown tier '{tier}'")
        geom[int(band)] = tiers[tier]
    return SubbandConfig(geom)


# ---- pipeline --------------------------------------------------------------

@dataclass(frozen=True)
class PeelParams:
    """Zest settings, passed to the TTCalX daemon as ZEST_<FIELD> variables.

    The defaults reproduce the original GPU peeling.  The CPU-TTCal-matched
    configuration (same result as the main pipeline's ttcal.jl zest) is
    solver=rk4, maxiter=5, tolerance=1e-4, minuvw=5, min_source_elevation_deg=0,
    require_convergence=false, model=exact, uvw=geometric, flag_model=true,
    resubtract=true; rfi=true adds the RFI zest after the sky (cal.rfi_sources).
    solver=rk4, model=exact, uvw=geometric, fast_io and device=cpu need a TTCalX
    with solve_gains! (TTCalX gsi-v2 = 748884a and later).
    """
    maxiter: int = 30
    tolerance: float = 1e-2
    minuvw: float = 10.0
    peeliter: int = 3
    min_source_elevation_deg: float = 15.0
    require_convergence: bool = True
    max_gain_amplitude: float = 100.0
    quality_sample_rows: int = 1024
    min_visibility_amplitude: float = 1e-12
    min_visibility_nonzero_fraction: float = 0.01
    solver: str = "damped"            # damped (gpu_stefcal!) | rk4 (CPU TTCal's solve!)
    model: str = "kernels"            # kernels (TTCalX genvis) | exact (CPU TTCal's model)
    uvw: str = "ms"                   # ms | geometric (precessed ITRF baselines)
    flag_model: bool = False          # give each model the data's flags
    resubtract: bool = False          # re-subtract a rejected source with its last accepted gains
    guard: bool = False               # undo a source update that raises the residual power
    rfi: bool = False                 # zest cal.rfi_sources (near-field RFI emitters)
    rfi_mode: str = "after"           # after (separate pass after the sky) | joint
    fast_io: bool = False             # read_ms_fast / write_ms_fast! (same results)
    device: str = "gpu"               # gpu | cpu (TTCalX on CPU threads)
    reg_max_offset_deg: float = 0.0   # > 0: Tukey phase prior (Regularized Peeling)
    reg_taper_deg: float = 1.0
    reg_lambda: float = 1.0
    flag_zero: bool = False           # flag XX == YY == 0 samples before peeling
    residual_guard: bool = False      # TTCalX guarded_zest!: keep an update only if it lowers the residual
    backstop: bool = False            # undo a whole sky/RFI pass that raises the residual
    # engine=sky_rfi: TTCalX.zest_sky_rfi! (TTCalX gsi-v2 and later)
    # with the options below; the settings above that it shares (solver, maxiter, tolerance,
    # minuvw, peeliter, max_gain_amplitude, min_source_elevation_deg, rfi_mode, flag_zero) apply
    engine: str = "daemon"            # daemon (the daemon's own guarded_zest! loop) | sky_rfi
    smooth_flux: float = 0.0          # Jy; > 0 ties faint directions' per-channel gains to a band gain
    # Only on the subbands where it helps (docs/peel_config.md): smooth_below_mhz > 0 applies
    # smooth_flux (and rfi_smooth_flux) only when the subband centre frequency is below it;
    # smooth_exempt_flux > 0 keeps per-channel gains for sky sources whose catalog flux at the
    # subband centre is >= it (TTCalX smooth_exempt_flux); rfi_smooth_flux (None = smooth_flux)
    # is the RFI emitters' value; smooth_exempt_below_el_deg > 0 keeps per-channel gains for sky
    # sources below that elevation in each snapshot (robust across LST; needs TTCalX with
    # zest_sky_rfi!(...; smooth_exempt_names), TTCalX v0.3.0).
    # The defaults (0, 0, None, 0) leave smoothing as before.
    smooth_below_mhz: float = 0.0
    smooth_exempt_flux: float = 0.0
    rfi_smooth_flux: Optional[float] = None
    smooth_exempt_below_el_deg: float = 0.0
    restore: str = ""                 # point sources given back after peeling (TTCal JSON, e.g. Jupiter)
    restore_below_mhz: float = 41.0
    restore_offset_deg: float = 0.0   # Stokes V position search radius (0.5 for Jupiter)
    precision: str = "double"         # double | mixed (normal equations in single precision)
    warm_start: bool = False          # start from the previous snapshot's gains (same channels, <= 60 s)
    workspace: bool = False           # sky_rfi: reuse TTCalX PeelWorkspace buffers (same results, less GC)
    # TTCalX 0.3.0 GPU kernels (tiled normal equations, device RFI fringes, fused corrupt-subtract;
    # TTCalX.fast_kernels!): off = 748884a's kernels (bitwise), on = equal to rounding.  v3 prodlike: true
    fast_kernels: bool = False
    # gsi v3 shm slots: gather / scatter the slot on the GPU (ZEST_SLOT_GPU_IO; bitwise the same slot as the
    # host loops, ~0.2 s less per snapshot in the daemon); needs workspace
    slot_gpu_io: bool = False
    # TTCalX zest_sky_rfi!(...; peel_fast=true) (ZEST_PEEL_FAST; TTCalX with peel_fast): the same peel rearranged on the
    # GPU, ~2.6x faster (0.38x the peel time); another rounding of the default (float32 level at 55 / 82 MHz,
    # up to ~1e-3 relative at 23 MHz where an RFI guard decision occasionally flips, as with fast_kernels on vs
    # off); the daemon then keeps the visibilities in ComplexF32.  Needs engine=sky_rfi, workspace, fast_kernels,
    # device=gpu, solver=rk4, precision=mixed, rfi_mode=after, no warm_start / smoothing / restore / phase prior,
    # maxiter <= 63.  Off: the peel is bitwise as before.
    # Not part of NEW_DEFAULTS: off = no ZEST_PEEL_FAST and no provenance key.
    peel_fast: bool = False
    # comma list of passes ("sky", "sky,rfi") whose final gains the daemon writes per snapshot
    # (stages/peel_solutions.py), merged per band-hour into <band dir>/peeling_solutions/.
    # Not part of NEW_DEFAULTS: empty = no ZEST_SAVE_SOLUTIONS and no provenance key, either engine.
    save_solutions: str = ""

    def __post_init__(self) -> None:
        if any(p not in ("sky", "rfi") for p in self.solution_passes):
            raise ConfigError(f"peel.save_solutions must list sky and/or rfi, got {self.save_solutions!r}")
        choices = {"solver": ("damped", "rk4"), "model": ("kernels", "exact"),
                   "uvw": ("ms", "geometric"), "rfi_mode": ("after", "joint"),
                   "device": ("gpu", "cpu"), "engine": ("daemon", "sky_rfi"),
                   "precision": ("double", "mixed")}
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ConfigError(f"peel.{name} must be one of {allowed}, "
                                  f"got {getattr(self, name)!r}")
        if self.device == "cpu" and self.model != "exact":
            raise ConfigError("peel.device=cpu needs peel.model=exact")
        if self.workspace and self.engine != "sky_rfi":
            raise ConfigError("peel.workspace needs peel.engine=sky_rfi")
        if self.slot_gpu_io and not (self.workspace and self.device == "gpu"):
            raise ConfigError("peel.slot_gpu_io needs peel.workspace and peel.device=gpu")
        if self.maxiter < 1 or self.peeliter < 1:
            raise ConfigError("peel.maxiter and peel.peeliter must be >= 1")
        if not isinstance(self.peel_fast, bool):
            raise ConfigError(f"peel.peel_fast must be true or false, not {self.peel_fast!r}")
        if self.peel_fast:
            need = [k for k, ok in (("engine=sky_rfi", self.engine == "sky_rfi"), ("workspace", self.workspace),
                                    ("fast_kernels", self.fast_kernels), ("device=gpu", self.device == "gpu"),
                                    ("solver=rk4", self.solver == "rk4"), ("precision=mixed", self.precision == "mixed"),
                                    ("maxiter <= 63", self.maxiter <= 63),
                                    ("reg_max_offset_deg=0", self.reg_max_offset_deg == 0),
                                    ("smooth_flux=0", self.smooth_flux == 0 and not self.rfi_smooth_flux),
                                    ("restore unset", not self.restore),
                                    ("rfi_mode=after", self.rfi_mode == "after"),
                                    ("warm_start=false", not self.warm_start)) if not ok]
            if need:
                raise ConfigError("peel.peel_fast needs " + ", ".join(need))
        for name in ("smooth_flux", "smooth_below_mhz", "smooth_exempt_flux", "rfi_smooth_flux",
                     "smooth_exempt_below_el_deg"):
            value = getattr(self, name)
            if value is None and name == "rfi_smooth_flux":
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
                raise ConfigError(f"peel.{name} must be >= 0, got {value!r}")

    # The fields added after 13405ce (engine .. fast_kernels) with their defaults.  While every one of them
    # is at its default, neither the ZEST_* environment nor the provenance "peel" block has them, so
    # both are exactly 13405ce's; once one is set, all of them are given (as the sky_rfi tests ran).
    NEW_DEFAULTS = {"engine": "daemon", "smooth_flux": 0.0, "smooth_below_mhz": 0.0,
                    "smooth_exempt_flux": 0.0, "rfi_smooth_flux": None,
                    "smooth_exempt_below_el_deg": 0.0, "restore": "", "restore_below_mhz": 41.0,
                    "restore_offset_deg": 0.0, "precision": "double", "warm_start": False,
                    "workspace": False, "fast_kernels": False, "slot_gpu_io": False}
    # with the new fields in use: these are still never sent at their defaults
    _UNSET = {"smooth_below_mhz": 0.0, "smooth_exempt_flux": 0.0, "rfi_smooth_flux": None,
              "smooth_exempt_below_el_deg": 0.0, "workspace": False, "fast_kernels": False, "slot_gpu_io": False,
              "peel_fast": False,
              "save_solutions": ""}

    @property
    def solution_passes(self) -> List[str]:
        return [p.strip() for p in self.save_solutions.split(",") if p.strip()]

    def new_fields_default(self) -> bool:
        return all(getattr(self, k) == v for k, v in self.NEW_DEFAULTS.items())

    def as_dict(self) -> Dict[str, object]:
        """The settings for provenance.json: 13405ce's keys while the new fields are at their defaults."""
        d = dict(vars(self))
        if self.new_fields_default():
            for k in self.NEW_DEFAULTS:
                d.pop(k, None)
        if not self.save_solutions:
            d.pop("save_solutions", None)
        if not self.peel_fast:              # provenance as before while the fast peel is off
            d.pop("peel_fast", None)
        return d

    def daemon_env(self, rfi_sources: Optional[str]) -> Dict[str, str]:
        """ZEST_* environment for the zest daemon."""
        legacy = self.new_fields_default()
        opts = {k: v for k, v in vars(self).items()
                if k != "rfi" and not (legacy and k in self.NEW_DEFAULTS)
                and not (k in self._UNSET and v == self._UNSET[k])}
        if self.rfi:
            if not rfi_sources:
                raise ConfigError("peel.rfi is true but cal.rfi_sources is not set")
            opts["rfi_sources"] = rfi_sources
        return {f"ZEST_{k.upper()}": str(v) for k, v in opts.items()}


@dataclass(frozen=True)
class ImagingParams:
    """Snapshot imaging.

    mode=dirty: one WSClean run, dirty Stokes I and V (``-pol IV -niter 0``).
    mode=clean: Stokes I CLEAN with the main pipeline's SNAPSHOT_CLEAN_I_PARAMS
    (clean_* fields; -size/-scale from the band tier) plus a dirty Stokes V run
    (the main pipeline's pilot SNAPSHOT_PARAMS with -pol V).  Both modes write
    <prefix>-I-image.fits and <prefix>-V-image.fits.
    """
    weight: str = "briggs"
    robust: float = 0.0
    taper_inner_tukey: float = 30.0
    mode: str = "dirty"                 # dirty | clean
    clean_niter: int = 50000
    clean_mgain: float = 0.9999
    clean_auto_mask: float = 5.0
    clean_auto_threshold: float = 1.0
    clean_local_rms: bool = True
    clean_horizon_mask: str = "10deg"
    clean_mem: int = 50
    dirty_mem: int = 20
    abs_mem: Optional[float] = None     # WSClean -abs-mem [GB] (caps -mem on busy nodes)
    retries: int = 0                    # re-run a failed WSClean call this many times
    # wsclean: CPU WSClean runs; ttcalx: the same CLEAN I + dirty V on the worker's GPU
    # (stages/gpu_image.py, needs mode=clean) with the ttcalx_imager venv's python
    # (default: beside hour_imaging.ttcalx_image)
    imager: str = "wsclean"
    gpu_python: Optional[str] = None
    gpu_env: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("dirty", "clean"):
            raise ConfigError(f"imaging.mode must be 'dirty' or 'clean', got {self.mode!r}")
        if self.imager not in ("wsclean", "ttcalx"):
            raise ConfigError(f"imaging.imager must be 'wsclean' or 'ttcalx', got {self.imager!r}")
        if self.imager == "ttcalx" and self.mode != "clean":
            raise ConfigError("imaging.imager=ttcalx needs imaging.mode=clean")


@dataclass(frozen=True)
class HourImagingParams:
    """1-h / 10-min products from the kept peeled MSes with ``ttcalx-image hour``.

    products are main-pipeline names (I-Deep-Taper-Robust-0, I-Deep-Taper-Robust-0.75,
    I-Deep-NoTaper-Robust-0.75, I-Deep-NoTaper-Robust-0, I-Taper-10min; V-Taper-Deep and
    V-Taper-10min come with the Robust-0 tapered products).
    """
    ttcalx_image: str = "ttcalx-image"
    products: List[str] = field(default_factory=lambda: [
        "I-Deep-Taper-Robust-0", "I-Deep-Taper-Robust-0.75",
        "I-Deep-NoTaper-Robust-0.75", "I-Deep-NoTaper-Robust-0",
        "I-Taper-10min", "V-Taper-Deep", "V-Taper-10min"])
    nproc: int = 8                      # MS reader processes
    qa: str = "compute"                 # ttcalx-image --qa
    extra_args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    timeout_seconds: Optional[int] = None
    delete_kept_ms: bool = False        # remove a band-hour's kept MSes after it imaged successfully
    # false: the snapshots the pilot Stokes V QA rejects stay in the hour products (the QA table
    # is still written); true (default) leaves them out
    qa_exclude: bool = True


@dataclass(frozen=True)
class MovieParams:
    enabled: bool = True
    max_px: int = 512
    fps: int = 20
    crf: int = 28
    scale_mode: str = "adaptive_i"
    fixed_vmax: float = 20.0
    rms_scale: float = 10.0
    horizon_mask: bool = True
    horizon_radius_fraction: float = 0.49
    keep_frames: bool = True          # if False, delete PNG frames after stitch


@dataclass(frozen=True)
class V3Params:
    """gsi v3 (in-memory band-hour pipeline, design: docs/v3_design.md).

    Every default reproduces v2; each switch turns on one step of the plan.
    """
    untar_to: str = ""                # "" = work_root as v2; e.g. /dev/shm/gsi3 (tar streamed from Lustre)
    prep_inmem: str = "off"           # off | shadow (compute both, log diffs, use v2) | on
    peel_io: str = "ms"               # ms | shm
    snapshot_io: str = "ms"           # ms | shm
    hour_source: str = "kept_ms"      # kept_ms | archive | memory
    # keep writing kept MSes (the v2 hour job, comparisons); None = True except with hour_source=memory
    # (the batch makes the hour from its records: kept MSes would be ~39 GB written and deleted per band-hour)
    write_kept_ms: Optional[bool] = None
    archive: str = "none"             # none | iv | full
    archive_root: str = ""            # Lustre directory for the per-band-hour archive files
    archive_python: str = ""          # imager-venv python of the archive writer (default: imaging.gpu_python,
    #                                   else the python beside hour_imaging.ttcalx_image)
    store: str = "auto"               # ram | spill | auto
    spill_dirs: List[str] = field(default_factory=lambda: ["/fast/pipeline/gsi3_spill", "/tmp/gsi3_spill"])
    ram_reserve_gb: float = 16.0
    checkpoint: str = "local"         # none | local | archive (only when hour_source != kept_ms)
    delete_checkpoint: bool = True
    lookahead: int = 8
    # prep processes keep the band-hour's per-row gain products (same values; ~0.8 GB RAM per process)
    prep_gain_cache: bool = False
    # AOFlagger after peeling (as the main pipeline): "hour" = every peeled slot is copied to aoflag_dir, the
    # band-hour's cross-correlations are flagged with cal.aoflagger_strategy (time x frequency per baseline,
    # v3/aoflag_hour.py) and the snapshots are then imaged / recorded from the flagged copies; "off" = v4
    aoflag: str = "off"
    aoflag_procs: int = 10            # flagging processes (one band-hour)
    aoflag_python: str = ""           # a Python with AOFlagger's bindings; "" = <env.dev_env>/bin/python
    aoflag_dir: str = ""              # slot copies (~110 MB per snapshot at 48 channels); "" = the batch work dir
    aoflag_timeout_s: float = 1800.0  # the flagging subprocess is killed (batch fails) after this long
    aoflag_min_snaps: int = 60        # fewer snapshots in one attempt (retries, replays): flagged, but V3_AOFLAG_SMALL
    # aoflag=hour on the GPU (v3/aoflag_gpu_path.py): "gpu" = pass 1 fills a compact flag buffer in /dev/shm (|V| of
    # the 4 correlations + the OR of their flags, 17 B per sample), the band's imaging engine runs TTCalX's bit-exact
    # GPU AOFlagger on it (no flagging process, no read of the slot copies), pass 2 ORs the mask into each slot as
    # it is imaged.  Any GPU failure falls back to the CPU flagger on the kept slots (same flags; the reason is
    # logged and recorded as aoflag.stats.gpu_fallback).  "cpu" (default) = v5.1.
    aoflag_engine: str = "cpu"
    # the GPU flagger: "" = ttcalx_imager.aoflag_gpu of the imager environment (TTCalX with the GPU AOFlagger);
    # a path = that module file (e.g. an unreleased TTCalX checkout)
    aoflag_gpu_module: str = ""
    # pin: a prefix (>= 7 hex digits) of the kernels' aoflag_gpu.source_sha256() or of their clean TTCalX git
    # commit; other kernels are refused (CPU flagger).  "" = any.  The kernels' provenance is recorded either way.
    aoflag_gpu_pin: str = ""
    aoflag_gpu_mem_gb: float = 6.0    # its work memory (AOFLAG_GPU_MEM_GB)
    aoflag_gpu_fill_threads: int = 2  # keep shm: background threads filling the flag buffer from the kept slots
    # where pass 1 keeps the peeled slots for pass 2 with aoflag_engine gpu: "shm" = the ring slot file itself is
    # moved out of the ring (rename, no copy) and imaged from there; "disk" = copied to aoflag_dir as v5.1;
    # "auto" = shm when /dev/shm holds the band-hour's slots + flag buffer + what other gsi processes on the node
    # reserved + ram_reserve_gb, else disk
    aoflag_gpu_keep: str = "auto"
    peel_timeout_s: float = 600.0     # peel_io=shm: kill + restart the zest daemon after this
    peel_start_timeout_s: float = 600.0   # peel_io=shm: deadline for the daemon's DAEMON_READY
    prep_procs: int = 4
    prep_timeout_s: float = 900.0     # per in-memory prep task (as the v2 CASA subprocess)
    peel_backend: str = "daemon"      # daemon | juliacall
    # snapshot_io=shm: workers/gsi_v3_engine.py (imaging.gpu_python), v3/engine_client.py
    engine_timeout_s: float = 900.0   # per snapshot (image + record): kill + restart the engine after this
    engine_start_timeout_s: float = 600.0
    engine_max_restarts: int = 5      # engine restarts per batch; then the batch is aborted
    mem_check_every: int = 2          # MemAvailable checked every N snapshots (spill, then less lookahead / no tmpfs)
    # snapshot_io=shm: true = the engine images snapshot i while the daemon peels i+1 (both on the GPU,
    # time-sliced); false = the next peel waits until the previous snapshot is imaged (no GPU overlap)
    image_overlap: bool = True
    # the zest daemon's JULIA_CUDA_SOFT_MEMORY_LIMIT: "" = as v2 (4GiB when the GPU imager shares the GPU),
    # "none" = no limit, else the value (e.g. "8GiB").  With the shm hand-off there is no MS I/O between
    # peels for Julia's GC to run in, and the 4 GiB limit forces a GC inside each peel (+0.3 s at 23 MHz)
    zest_soft_memory_limit: str = ""
    zest_hard_memory_limit: str = ""  # the daemon's JULIA_CUDA_HARD_MEMORY_LIMIT ("" = unset, as v2)
    zest_gc_between: str = ""         # "" (v2) | young | full: Julia GC in the daemon after each snapshot's reply
    profile_no_image: bool = False    # profiling only: peel + record without the engine's imaging (no FITS, no hour)
    budget_margin_s: float = 300.0    # hour_source=memory: the worker stops itself this long before batch_timeout_seconds
    # hour_source=memory: an input that failed in this many batch attempts (0 = max_retries + 1) is given
    # up, and the hour is made from the rest (V3_HOUR_REDUCED, provenance hour.failed_inputs); a tar that
    # vanished is given up at once
    max_input_failures: int = 0
    # hour_source=memory: no hour products when more than this fraction of the band-hour's inputs (no-data
    # skips not counted) is given up (V3_TOO_MANY_GIVEN_UP; 1 = no cap)
    max_given_up_fraction: float = 0.1
    # hour_source=memory: local checkpoints in spill_dirs not modified for this long (a run that failed for
    # good and was never resumed) are deleted at the next batch start on the node (0 = never)
    stale_checkpoint_hours: float = 48.0
    # copy + extract attempts per tar on the v2 staging path (None: 1 as v2, 3 in v3 mode; the untar_to
    # stream path always makes 3)
    stage_attempts: Optional[int] = None
    # hour_source=memory, checkpoint=local: a band-hour's first retry waits for the node with its checkpoint (only
    # the missing snapshots + the hour are redone there, not the whole batch elsewhere); off = any node, as before
    retry_on_checkpoint_node: bool = False
    # retry_on_checkpoint_node: a pinned retry waits at most this long (from the first slot elsewhere it was kept
    # from) for its node, then goes to any node (a node that keeps failing the free-core check or does not answer)
    retry_pin_max_wait_s: float = 1800.0
    # peel_io=shm: keep one zest daemon per GPU alive across batches (v3/zest_server.py), so only the first
    # batch on a GPU pays the Julia JIT (~40 s of the first peel).  A batch attaches at its start and detaches
    # at the end of its snapshot loop (aoflag=hour: after pass 1) with a RELEASE that frees the daemon's GPU
    # memory before the GPU-heavy stages (the idle daemon keeps only its CUDA context, ~0.27 GB, also through the
    # hour stage); the server exits after zest_persistent_idle_s without a batch.
    # Needs cluster.yaml defaults.zest_recycle_files: 0 (a recycle would only detach and re-attach to the same
    # daemon, not restart it).  Default off (a daemon per batch, as v4)
    zest_persistent: bool = False
    zest_persistent_idle_s: float = 1800.0
    # aoflag=hour: pass 1 writes the peeled slot copies in a background thread (the next peel does not wait
    # for the copy; a ring slot is released once its copy is written) and pass 2 reads them back in
    # aoflag_load_threads threads ahead of the engine; the same bytes.  Default off (serial copies, as v4)
    aoflag_async_io: bool = False
    aoflag_load_threads: int = 2
    # prep processes calibrate + average this many rows at a time (cache-sized passes; every value comes from the
    # same per-row operations, so the slot is bitwise the same; ~-0.5 s CPU per 55 MHz snapshot); 0 = whole arrays
    prep_block_rows: int = 0
    # hour_source=memory + streaming: the orchestrator gives a slot its next batch as soon as the slot's batch starts
    # its hour stage (marker <state_dir>/prefetch/<run_key>/<band>MHz_b<batch>.hour).  Every batch takes a per-GPU
    # flock (/tmp/gsi_v3gpu_<uid>_gpu<n>.lock); a batch that finds it held (prefetched) does its setup (store plan,
    # calibration tables, bad antennas) and stages and preps its first lookahead + 1 snapshots (Lustre read, untar,
    # prep into its slot ring: the same calls and slots as the snapshot loop's first top-up) while the GPU is busy,
    # and starts the zest daemon, the engine and the peels only once the previous batch has exited.  No prefetch
    # staging for a retry with FITS already there (its work list needs the store) or with too little RAM.
    # Default off (one batch per slot)
    prefetch: bool = False

    @property
    def active(self) -> bool:
        """Any v3 step switched on ("v3 mode").  The v3-only extras follow it: QA row times, the per-row QA
        append, newest-row QA semantics, the v3 worker environment, the staging retry."""
        return bool(self.untar_to or self.prep_inmem != "off" or self.peel_io != "ms" or
                    self.snapshot_io != "ms" or self.hour_source != "kept_ms" or self.archive != "none")

    def __post_init__(self) -> None:
        if self.stage_attempts is None:
            object.__setattr__(self, "stage_attempts", 3 if self.active else 1)
        if self.write_kept_ms is None:
            object.__setattr__(self, "write_kept_ms", self.hour_source != "memory")
        for name, allowed in (("prep_inmem", ("off", "shadow", "on")), ("peel_io", ("ms", "shm")),
                              ("snapshot_io", ("ms", "shm")),
                              ("hour_source", ("kept_ms", "archive", "memory")),
                              ("archive", ("none", "iv", "full")), ("store", ("ram", "spill", "auto")),
                              ("checkpoint", ("none", "local", "archive")),
                              ("peel_backend", ("daemon", "juliacall"))):
            if getattr(self, name) not in allowed:
                raise ConfigError(f"v3.{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if self.untar_to and Path(self.untar_to).parts[:2] == ("/", "lustre"):
            raise ConfigError("v3.untar_to must be node-local (tmpfs or NVMe), not Lustre")
        if self.peel_io == "shm" and self.prep_inmem != "on":
            raise ConfigError("v3.peel_io=shm needs v3.prep_inmem=on")
        if self.snapshot_io == "shm" and self.peel_io != "shm":
            raise ConfigError("v3.snapshot_io=shm needs v3.peel_io=shm")
        if self.hour_source == "memory" and self.snapshot_io != "shm":
            raise ConfigError("v3.hour_source=memory needs v3.snapshot_io=shm")
        if self.archive != "none" and not self.archive_root:
            raise ConfigError("v3.archive needs v3.archive_root")
        if self.archive_root:          # absolute, so the Lustre write check sees the real path
            object.__setattr__(self, "archive_root", os.path.abspath(self.archive_root))
        if self.archive == "full":
            raise ConfigError("v3.archive=full is not implemented yet (use iv)")
        if self.hour_source == "archive" and self.archive == "none":
            raise ConfigError("v3.hour_source=archive needs v3.archive (iv)")
        if self.hour_source == "kept_ms" and not self.write_kept_ms:
            raise ConfigError("v3.hour_source=kept_ms needs v3.write_kept_ms")
        if self.hour_source == "archive" and not self.write_kept_ms and self.snapshot_io != "shm":
            # the v2 worker moves a snapshot's FITS (the snapshot is done) before its archive record is
            # written and has no replay: a lost record would leave neither a record nor a kept MS to image
            raise ConfigError("v3.hour_source=archive with v3.write_kept_ms=false needs v3.snapshot_io=shm "
                              "(the v2 worker cannot replay a lost archive record)")
        if self.lookahead < 1 or self.prep_procs < 1:
            raise ConfigError("v3.lookahead and v3.prep_procs must be >= 1")
        if isinstance(self.aoflag, bool):              # YAML reads an unquoted off / on as a boolean
            object.__setattr__(self, "aoflag", "hour" if self.aoflag else "off")
        if self.aoflag not in ("off", "hour"):
            raise ConfigError(f"v3.aoflag must be off or hour, not {self.aoflag!r}")
        if isinstance(self.aoflag_procs, bool) or not isinstance(self.aoflag_procs, int) or self.aoflag_procs < 1:
            raise ConfigError(f"v3.aoflag_procs must be an integer >= 1, not {self.aoflag_procs!r}")
        if self.aoflag == "hour" and (self.hour_source != "memory" or self.write_kept_ms):
            # pass 1 drops the raw MS the kept-MS writer needs, so kept MSes would silently not be written
            raise ConfigError("v3.aoflag=hour needs v3.hour_source=memory and v3.write_kept_ms=false")
        if not self.prep_timeout_s > 0:
            raise ConfigError("v3.prep_timeout_s must be > 0")
        if self.peel_timeout_s <= 0 or self.peel_start_timeout_s <= 0:
            raise ConfigError("v3.peel_timeout_s and v3.peel_start_timeout_s must be > 0")
        if self.engine_timeout_s <= 0 or self.engine_start_timeout_s <= 0:
            raise ConfigError("v3.engine_timeout_s and v3.engine_start_timeout_s must be > 0")
        if self.hour_source == "memory" and self.checkpoint == "none":
            raise ConfigError("v3.hour_source=memory needs v3.checkpoint (local | archive): without a record file "
                              "an engine restart loses the band-hour's records")
        if self.zest_gc_between not in ("", "young", "full"):
            raise ConfigError("v3.zest_gc_between must be '', 'young' or 'full'")
        if self.max_input_failures < 0:
            raise ConfigError("v3.max_input_failures must be >= 0 (0 = max_retries + 1)")
        if self.engine_max_restarts < 0 or self.mem_check_every < 1 or self.budget_margin_s < 0:
            raise ConfigError("v3.engine_max_restarts >= 0, v3.mem_check_every >= 1, v3.budget_margin_s >= 0")
        if self.checkpoint == "archive" and self.archive == "none":
            raise ConfigError("v3.checkpoint=archive needs v3.archive (iv)")
        if self.stage_attempts < 1:
            raise ConfigError("v3.stage_attempts must be >= 1")
        if self.zest_persistent and self.peel_io != "shm":
            raise ConfigError("v3.zest_persistent needs v3.peel_io=shm")
        if self.zest_persistent_idle_s <= 0:
            raise ConfigError("v3.zest_persistent_idle_s must be > 0")
        if self.aoflag_load_threads < 1:
            raise ConfigError("v3.aoflag_load_threads must be >= 1")
        if self.aoflag_engine not in ("cpu", "gpu"):
            raise ConfigError(f"v3.aoflag_engine must be cpu or gpu, not {self.aoflag_engine!r}")
        if self.aoflag_engine == "gpu" and self.aoflag != "hour":
            raise ConfigError("v3.aoflag_engine gpu needs v3.aoflag=hour")
        pin = str(self.aoflag_gpu_pin or "")
        if pin and (len(pin) < 7 or any(c not in "0123456789abcdefABCDEF" for c in pin)):
            raise ConfigError(f"v3.aoflag_gpu_pin must be empty or >= 7 hex digits, not {pin!r}")
        if self.aoflag_gpu_fill_threads < 1:
            raise ConfigError("v3.aoflag_gpu_fill_threads must be >= 1")
        if self.aoflag_gpu_keep not in ("auto", "shm", "disk"):
            raise ConfigError(f"v3.aoflag_gpu_keep must be auto, shm or disk, not {self.aoflag_gpu_keep!r}")
        if self.aoflag_async_io and self.aoflag != "hour":
            raise ConfigError("v3.aoflag_async_io needs v3.aoflag=hour (it only acts in the aoflag passes)")
        if self.prefetch and self.hour_source != "memory":
            raise ConfigError("v3.prefetch needs v3.hour_source=memory (the batch makes its hour products)")
        if isinstance(self.prep_block_rows, bool) or not isinstance(self.prep_block_rows, int) or self.prep_block_rows < 0:
            raise ConfigError(f"v3.prep_block_rows must be an integer >= 0, not {self.prep_block_rows!r}")
        if not 0 <= self.max_given_up_fraction <= 1 or self.stale_checkpoint_hours < 0:
            raise ConfigError("v3.max_given_up_fraction must be in [0, 1] and v3.stale_checkpoint_hours >= 0")
        for d in self.spill_dirs:
            if Path(d).parts[:2] == ("/", "lustre"):
                raise ConfigError("v3.spill_dirs must be node-local (the archive is the Lustre copy)")
        if not isinstance(self.retry_on_checkpoint_node, bool):
            raise ConfigError(f"v3.retry_on_checkpoint_node must be true or false, not {self.retry_on_checkpoint_node!r}")
        if (isinstance(self.retry_pin_max_wait_s, bool) or not isinstance(self.retry_pin_max_wait_s, (int, float))
                or not self.retry_pin_max_wait_s >= 0):
            raise ConfigError(f"v3.retry_pin_max_wait_s must be >= 0, not {self.retry_pin_max_wait_s!r}")
        if self.retry_on_checkpoint_node and not (self.hour_source == "memory" and self.checkpoint == "local"
                                                  and self.archive == "none"):
            import logging
            logging.getLogger("gsi.config").warning(
                "v3.retry_on_checkpoint_node only acts with hour_source: memory, checkpoint: local and archive: none "
                "(here %s, %s, %s); ignored", self.hour_source, self.checkpoint, self.archive)


PIPELINE_MODES = ("hour", "camera")
CAMERA_LANES = ("full", "binned", "off")
CAMERA_STORES = ("float16", "float32")
CAMERA_SOURCES = ("replay", "stream")
CAMERA_MOVIE_SCALES = ("trailing", "frame")
CAMERA_BUDGET_CHECKS = ("refuse", "warn", "off")
CAMERA_TWO_STAGE_QA = ("exact", "camera")
CAMERA_LANE_CAPACITY = 400        # ttcalx_imager.camera_flag.CameraFlagConfig.lane_capacity (default)


def _pin_ok(pin: str) -> bool:
    return not pin or (len(pin) >= 7 and all(c in "0123456789abcdefABCDEF" for c in pin))


@dataclass(frozen=True)
class CameraParams:
    """``mode: camera`` (gsi v6 radio camera, docs/v6_camera.md): one streaming worker per band images every
    snapshot minutes after it arrives instead of after the whole band-hour.

    The streaming flagger (TTCalX ``ttcalx_imager.camera_flag``) replaces the whole-hour AOFlagger; its defaults
    are the UNIFORM configuration of the camera study (one setting for every band): 1-min blocks, a 20-min
    window ending 2 min after the block preceded by 10 1-min bins of the past, the timestep test over the
    trailing 359 snapshots, self-persistent cells >= 90 %, the hour-so-far lane >= 95 %, float16 storage.
    The snapshots' pilot V QA and the movie colour scale are causal (trailing references); the 10-min and 1-h
    products leave out hour mode's hour-relative QA rejections; see the docs for every difference from hour
    mode."""

    # -- streaming flagger (ttcalx_imager.camera_flag.CameraFlagConfig; validated again by the engine)
    block: int = 6                  # snapshots per decision block (1 min)
    window: int = 120               # full-resolution window (20 min)
    lookahead: int = 12             # snapshots after the block in its window (2 min)
    past_bins: int = 10             # 1-min bins of the past before the window
    history: int = 359              # timestep-RMS history / persistence span (snapshots)
    persist_frac: float = 0.90      # self-persistent cells (0 = off)
    lane: str = "full"              # hour-so-far lane: full (host ring) | binned (1-min bins, GPU only) | off
    lane_frac: float = 0.95
    store: str = "float16"          # amplitude storage: float16 | float32
    # snapshots in the stream's first block (0 = a full block).  A replay that starts one hour before the hour of
    # interest sets it to that previous hour's snapshot count modulo `block`, so that the blocks fall where an
    # emulation aligned to the hour of interest puts them (camB2: the first block of the past hour is short)
    first_block: int = 0
    flagger_mem_gb: float = 1.0     # window strategy work memory
    # memory knobs only (the masks do not depend on them): rows per device gather of the window / lane steps and
    # the lane strategy's work; 1024 / 1.0 keep the lane step at 1.8 GB (3.6 GB with 2048 / 2.0, docs section 7)
    row_batch: int = 1024
    lane_mem_gb: float = 1.0        # lane strategy work memory
    kernels_module: str = ""        # "" = ttcalx_imager.aoflag_gpu of the imager environment; or a module file
    kernels_pin: str = ""           # prefix of the kernels' source_sha256 or clean TTCalX commit ("" = any)
    # -- input (gsi camera --source / --manifest / --cadence override these)
    source: str = "replay"          # replay (tars or a manifest) | stream (direct recorder feed; not implemented)
    manifest: str = ""              # replay: file with one input per line ("" = the inputs of date / lst_hours)
    cadence: str = "realtime"       # replay pacing: realtime | asap | a speed factor (e.g. "4": 4x real time)
    # -- products
    interval_products: bool = True  # 10-min I + V images as soon as each 10 min of an LST hour is final
    hour_products: bool = True      # the 1-h images (hour_imaging.products without the 10-min ones) per hour
    products_gpu: int = -1          # GPU of the products engine (-1 = the stream's GPU)
    # both engines on one GPU (products_gpu -1 or the stream's): refused unless allowed (a 16 GB A4000 cannot hold
    # the stream engine's pool, the zest daemon and the products engine's pool)
    allow_shared_gpu: bool = False
    products_device_cache: bool = False   # the products engine's device chunk cache (TTCALX_CACHE_DEVICE)
    engine_pool_gb: float = 13.0    # the stream engine's CuPy pool limit (flagger state + snapshot imaging)
    products_pool_gb: float = 10.0  # the products engine's CuPy pool limit
    # -- GPU budget, checked by the stream engine at the first snapshot (camera/budget.py, docs section 7):
    # refuse = stop when the flagger + imaging_gpu_gb do not fit engine_pool_gb (warn: log only; off)
    budget_check: str = "refuse"
    imaging_gpu_gb: float = 0.0     # snapshot imaging's GPU peak; 0 = from the band's image size (budget.py)
    zest_gpu_gb: float = 2.5        # the zest daemon's typical GPU use (measured ~2.3 GB beside the stream engine)
    # -- causal QA (snapshots, movie, 10-min intervals made before the hour ends) and movie
    qa_window: int = 360            # pilot V QA: trailing snapshots of the reference (the current one included)
    qa_min_history: int = 30        # fewer pilot V values in the reference: no QA rejection
    movie_scale: str = "trailing"   # trailing: k x median frame rms of the last movie_window frames; frame: hour mode
    movie_window: int = 60
    # -- two-stage: the whole-hour GPU AOFlagger at each hour end and archive-identical 10-min / 1-h products
    two_stage: bool = False
    # their pilot V QA: exact = hour mode's statistic of every snapshot with the whole-hour flags (from its record,
    # ~1-3 GPU-min per band-hour on the products engine), as hour mode's pass 2; camera = the camera snapshots'
    # (camera flags), the camera products' hour-relative decision (no extra GPU time)
    two_stage_qa: str = "exact"
    # -- record store (node-local GSIV file per band-hour)
    store_dir: str = ""             # "" = the first v3.spill_dirs entry
    keep_store: bool = False        # keep the band-hour's record file after its products

    def __post_init__(self) -> None:
        def int_at_least(name: str, lo: int) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ConfigError(f"camera.{name} must be an integer >= {lo}, not {v!r}")

        def frac(name: str) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                raise ConfigError(f"camera.{name} must be a number in [0, 1], not {v!r}")

        for name in ("block", "window", "history", "qa_window", "qa_min_history", "movie_window", "row_batch"):
            int_at_least(name, 1)
        for name in ("lookahead", "past_bins", "first_block"):
            int_at_least(name, 0)
        if self.first_block >= self.block:
            raise ConfigError(f"camera.first_block must be smaller than camera.block ({self.block}), "
                              f"not {self.first_block}")
        int_at_least("products_gpu", -1)
        frac("persist_frac")
        frac("lane_frac")
        if self.window < self.block + self.lookahead:
            raise ConfigError(f"camera.window ({self.window}) must cover camera.block + camera.lookahead "
                              f"({self.block} + {self.lookahead})")
        for name, allowed in (("lane", CAMERA_LANES), ("store", CAMERA_STORES), ("source", CAMERA_SOURCES),
                              ("movie_scale", CAMERA_MOVIE_SCALES), ("budget_check", CAMERA_BUDGET_CHECKS),
                              ("two_stage_qa", CAMERA_TWO_STAGE_QA)):
            if getattr(self, name) not in allowed:
                raise ConfigError(f"camera.{name} must be one of {allowed}, not {getattr(self, name)!r}")
        for name in ("flagger_mem_gb", "lane_mem_gb", "engine_pool_gb", "products_pool_gb"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ConfigError(f"camera.{name} must be > 0, not {v!r}")
        for name in ("imaging_gpu_gb", "zest_gpu_gb"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v >= 0:
                raise ConfigError(f"camera.{name} must be >= 0, not {v!r}")
        if self.lane == "full" and self.history + self.lookahead + 2 * self.block > CAMERA_LANE_CAPACITY:
            raise ConfigError(f"camera: the full lane's host ring holds {CAMERA_LANE_CAPACITY} snapshots, history + "
                              f"lookahead + 2 blocks need {self.history + self.lookahead + 2 * self.block}")
        if self.qa_min_history > self.qa_window:
            raise ConfigError("camera.qa_min_history must not exceed camera.qa_window")
        object.__setattr__(self, "cadence", str(self.cadence))
        cadence_speed(self.cadence)                        # raises ConfigError
        if not _pin_ok(str(self.kernels_pin or "")):
            raise ConfigError(f"camera.kernels_pin must be empty or >= 7 hex digits, not {self.kernels_pin!r}")
        for name in ("interval_products", "hour_products", "products_device_cache", "two_stage", "keep_store",
                     "allow_shared_gpu"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"camera.{name} must be true or false, not {getattr(self, name)!r}")
        if self.store_dir and Path(self.store_dir).parts[:2] == ("/", "lustre"):
            raise ConfigError("camera.store_dir must be node-local (the band-hour record file is rewritten often)")

    def flagger_config(self) -> Dict[str, object]:
        """The keyword arguments of ttcalx_imager.camera_flag.CameraFlagConfig."""
        return dict(block=self.block, window=self.window, lookahead=self.lookahead, past_bins=self.past_bins,
                    history=self.history, persist_frac=float(self.persist_frac), lane=self.lane,
                    lane_frac=float(self.lane_frac), store=self.store, row_batch=int(self.row_batch),
                    window_mem_gb=float(self.flagger_mem_gb), lane_mem_gb=float(self.lane_mem_gb))


def cadence_speed(cadence: str) -> Optional[float]:
    """Replay pacing: None = as fast as possible, else the speed factor (1 = real time)."""
    c = str(cadence).strip().lower()
    if c == "asap":
        return None
    if c == "realtime":
        return 1.0
    try:
        v = float(c)
    except ValueError:
        raise ConfigError(f"camera.cadence must be realtime, asap or a speed factor > 0, not {cadence!r}") from None
    if not v > 0 or v != v or v == float("inf"):
        raise ConfigError(f"camera.cadence speed factor must be > 0 and finite, not {cadence!r}")
    return v


def v3_params(pipeline) -> V3Params:
    """pipeline.v3, or the v2 defaults for a pipeline object without it (tests, old pickles)."""
    v = getattr(pipeline, "v3", None)
    return v if v is not None else V3Params()


@dataclass(frozen=True)
class CalTables:
    bp: str
    xy: str
    sources: str
    aoflagger_strategy: str
    rfi_sources: Optional[str] = None     # RFI model for peel.rfi (TTCal JSON)
    # fixed bad correlator numbers (CSV, {band: CSV} or {"<LST>h/<band>": CSV}) instead of the
    # live MNC anthealth lookup, which answers with the current list (backlog re-runs use the
    # list the original run flagged); as feature/gsi-streaming
    badants: Optional[Union[str, Dict[Union[int, str], str]]] = None

    def badants_for(self, band: int, group: Optional[str] = None) -> Optional[str]:
        if isinstance(self.badants, dict):
            if group is not None and f"{group}/{band}" in self.badants:
                return self.badants[f"{group}/{band}"]
            return self.badants.get(band)
        return self.badants


@dataclass(frozen=True)
class RuntimeEnv:
    conda_env: str
    dev_env: str
    julia_bin: str
    ttcalx: str
    shared_depot: str
    # Python with `mnc` and `lwa_antpos` for the MNC anthealth bad-antenna lookup; "" = <dev_env>/bin/python
    badants_python: str = ""

    @property
    def badants_lookup_python(self) -> str:
        return resolve_badants_python(self.dev_env, self.badants_python)


def resolve_badants_python(dev_env: str, badants_python: Optional[str] = "") -> str:
    """The interpreter for the bad-antenna lookup: env.badants_python, else <env.dev_env>/bin/python."""
    return badants_python or f"{dev_env}/bin/python"


FIX_UVW_MODES = ("off", "centroid", "time")

# Scaife & Heald (2012) flux-scale calibrators: never peeled.  A sky or RFI model with a source
# of that name, or within PROTECTED_RADIUS_DEG of one, is refused when the config loads.
PROTECTED_SOURCES = {"3C 48": ("01h37m41.3s", "+33d09m35s"), "3C 147": ("05h42m36.1s", "+49d51m07s"),
                     "3C 196": ("08h13m36.0s", "+48d13m03s"), "3C 286": ("13h31m08.3s", "+30d30m33s"),
                     "3C 295": ("14h11m20.5s", "+52d12m10s"), "3C 380": ("18h29m31.8s", "+48d44m46s")}
PROTECTED_RADIUS_DEG = 1.0


def _model_entries(path: Optional[str]) -> List[dict]:
    import json
    if not path or not Path(path).is_file():
        return []
    d = json.loads(Path(path).read_text())
    return d if isinstance(d, list) else d.get("sources", [])


def model_source_names(path: Optional[str]) -> List[str]:
    """Source names of a TTCal JSON model (empty if the file is missing)."""
    return [str(s.get("name", "?")) for s in _model_entries(path)]


def check_protected(path: Optional[str]) -> None:
    """ConfigError if the model would peel a Scaife & Heald calibrator (by name or position)."""
    entries = _model_entries(path)
    if not entries:
        return
    norm = lambda n: str(n).replace(" ", "").upper()      # noqa: E731
    names = {norm(k) for k in PROTECTED_SOURCES}
    coords = []
    for s in entries:
        if norm(s.get("name", "")) in names:
            raise ConfigError(f"{path}: peels {s['name']}, a Scaife & Heald calibrator")
        for c in [s] + list(s.get("components", []) or []):
            if c.get("ra") and c.get("dec"):
                coords.append((s.get("name", "?"), c["ra"], c["dec"]))
    if not coords:
        return
    from astropy.coordinates import SkyCoord
    prot = SkyCoord([v[0] for v in PROTECTED_SOURCES.values()], [v[1] for v in PROTECTED_SOURCES.values()])
    for name, ra, dec in coords:
        try:
            c = SkyCoord(ra, dec)
        except Exception:
            continue                       # TTCalX-only formats; the name check still applies
        sep = c.separation(prot).deg
        if sep.min() < PROTECTED_RADIUS_DEG:
            raise ConfigError(f"{path}: {name} is {sep.min():.2f} deg from "
                              f"{list(PROTECTED_SOURCES)[int(sep.argmin())]} (Scaife & Heald calibrator)")


def _fix_uvw_mode(v) -> str:
    # YAML reads a bare `off` as False.
    return "off" if v is False or v is None else str(v)


@dataclass(frozen=True)
class PipelineConfig:
    date: str
    hours: Union[str, List[str]]
    bands: List[int]
    batch_size: int
    batch_timeout_seconds: Optional[int]
    max_retries: int
    data_root: str
    output_root: str
    chanbin: int
    cal: CalTables
    peel: PeelParams
    peel_overrides: Dict[int, PeelParams]
    imaging: ImagingParams
    movie: MovieParams
    do_aoflag: bool
    do_badants: bool
    env: RuntimeEnv
    keep_ms_root: Optional[str] = None  # move peeled MSes here instead of deleting them
    hour_imaging: HourImagingParams = field(default_factory=HourImagingParams)
    # Recompute UVW in J2000 after averaging (stages/uvw.py): the raw MS (u, v) are
    # rotated ~0.34 deg about w, which rotates every snapshot image.  centroid: at
    # TIME_CENTROID (exact phase centre); time: at TIME like chgcentre (5 s early,
    # matches the main pipeline); off: keep the stored UVW.
    fix_uvw: str = "centroid"
    # layout=utc: <output_root>/<band>MHz/<date>/<UTC hour>/{fits,images} (original).
    # layout=lst: main-pipeline layout <output_root>/<LST>h/<date>/<run_label>/<band>MHz/
    # (lst.py); only the LST hours in lst_hours, with the main pipeline's Sun cut.
    layout: str = "utc"
    lst_hours: List[int] = field(default_factory=list)
    run_label: str = ""
    sun_cut: bool = True
    # zenith: image each snapshot at its own phase centre; lst: chgcentre a copy to the
    # LST-hour centre <LST>h30m00s 37d12m57.057s first (as the main pipeline's snapshots)
    snapshot_phase_centre: str = "zenith"
    chgcentre: str = "/opt/bin/chgcentre"
    # Node-local (NVMe) keep root: peeled MSes stay on the node that made them and the
    # band-hour's hour job runs there (needs stream_hour_images).  Below
    # keep_ms_local_min_free_gb free a snapshot falls back to keep_ms_root.
    keep_ms_local: Optional[str] = None
    keep_ms_local_min_free_gb: float = 100.0
    # layout=lst: start each band-hour's hour job as soon as its batches are done instead
    # of after every batch of the run; wideband_per_hour runs pipeline/wideband_summary.py
    # for an LST hour once all its band-hours are imaged.
    stream_hour_images: bool = False
    wideband_per_hour: bool = False
    # run: remove the node calibration caches at the end of each run; none: keep them
    # (scripts/run_nightly_lst.py removes them with `gsi cleanup-nodes` after the night).
    calcache_cleanup: str = "run"
    # casa: flagdata + applycal + mstransform; numpy: the same in one casacore pass
    # (stages/fastcal.py), without writing CORRECTED_DATA.
    prep: str = "casa"
    max_files_per_hour: Optional[int] = None    # testing: first N snapshots of each hour
    description: str = ""               # free text for provenance.json (what this run is); "" = no key
    # streaming dispatch inside one LST hour: these bands first, in this order (e.g. the slowest first, so the
    # night's last hour does not end on a long band-hour); the others after them by band.  [] = by band
    dispatch_band_order: List[int] = field(default_factory=list)
    # snapshot FITS compression: false = `fpack -v` (dither seed from the clock: every rerun's .fz pixels differ
    # by the quantization dither); true = `fpack -qt 4 -v` (the same level 4, seed from the first tile's checksum:
    # the same image gives the same compressed pixels).  Default off (as v5)
    fpack_deterministic: bool = False
    v3: V3Params = field(default_factory=V3Params)
    # hour: the band-hour pipeline (every snapshot of the hour peeled, the whole hour AOFlagger, then imaged);
    # camera: one streaming worker per band (gsi camera, docs/v6_camera.md, settings in `camera`)
    mode: str = "hour"
    camera: CameraParams = field(default_factory=CameraParams)

    def __post_init__(self) -> None:
        if self.chanbin < 1:
            raise ConfigError("chanbin must be >= 1 (1 = inputs already averaged)")
        if self.chanbin == 1 and self.do_aoflag:
            raise ConfigError("chanbin 1 (no averaging) needs do_aoflag false")
        peels = [self.peel, *(self.peel_overrides or {}).values()]
        if any(getattr(p, "solution_passes", None) for p in peels) and self.layout != "lst":
            raise ConfigError("peel.save_solutions needs layout=lst (merged per band-hour by the hour step)")
        if self.fix_uvw not in FIX_UVW_MODES:
            raise ConfigError(f"fix_uvw must be one of {FIX_UVW_MODES}, got {self.fix_uvw!r}")
        if self.layout not in ("utc", "lst"):
            raise ConfigError(f"layout must be 'utc' or 'lst', got {self.layout!r}")
        if self.snapshot_phase_centre not in ("zenith", "lst"):
            raise ConfigError("snapshot_phase_centre must be 'zenith' or 'lst'")
        if self.layout == "lst" and not self.run_label:
            raise ConfigError("layout=lst needs run_label (e.g. Run_20261026_031500)")
        if self.snapshot_phase_centre == "lst" and self.layout != "lst":
            raise ConfigError("snapshot_phase_centre=lst needs layout=lst")
        if self.stream_hour_images and self.layout != "lst":
            raise ConfigError("stream_hour_images needs layout=lst")
        if self.keep_ms_local:
            if not self.stream_hour_images:
                raise ConfigError("keep_ms_local needs stream_hour_images (hour jobs on the node)")
            if Path(self.keep_ms_local).parts[:2] == ("/", "lustre"):
                raise ConfigError("keep_ms_local must be node-local storage, not Lustre")
        if self.calcache_cleanup not in ("run", "none"):
            raise ConfigError("calcache_cleanup must be 'run' or 'none'")
        if self.prep not in ("casa", "numpy"):
            raise ConfigError("prep must be 'casa' or 'numpy'")
        if self.v3.prep_inmem != "off" and self.prep != "numpy":
            raise ConfigError("v3.prep_inmem needs prep=numpy")
        if self.v3.prep_inmem != "off" and self.do_aoflag:
            raise ConfigError("v3.prep_inmem needs do_aoflag: false (the numpy prep path)")
        if self.v3.snapshot_io == "shm" and self.imaging.imager != "ttcalx":
            raise ConfigError("v3.snapshot_io=shm needs imaging.imager=ttcalx")
        if self.v3.hour_source == "memory" and not (self.layout == "lst" and self.stream_hour_images):
            raise ConfigError("v3.hour_source=memory needs layout=lst and stream_hour_images")
        if self.v3.hour_source == "archive" and self.layout != "lst":
            raise ConfigError("v3.hour_source=archive needs layout=lst (hour_lst.run_band)")
        if self.v3.hour_source == "memory" and self.batch_timeout_seconds and \
                self.v3.budget_margin_s >= self.batch_timeout_seconds:
            raise ConfigError("v3.budget_margin_s must be smaller than batch_timeout_seconds")
        if self.v3.profile_no_image and not os.environ.get("GSI_V3_ALLOW_PROFILE"):
            # profiling only: the batch then always fails (no FITS, no hour), so it can never look done
            raise ConfigError("v3.profile_no_image is a profiling switch: set GSI_V3_ALLOW_PROFILE=1 to use it")
        if self.v3.hour_source == "memory" and self.batch_timeout_seconds and \
                self.hour_imaging.timeout_seconds and \
                self.batch_timeout_seconds < self.hour_imaging.timeout_seconds + 1800 + self.v3.budget_margin_s:
            raise ConfigError(
                f"v3.hour_source=memory: the batch makes the hour products, so batch_timeout_seconds "
                f"({self.batch_timeout_seconds}) must cover the snapshots (>= 1800 s), the hour "
                f"(hour_imaging.timeout_seconds {self.hour_imaging.timeout_seconds}) and v3.budget_margin_s")
        if self.v3.snapshot_io == "shm" and self.v3.archive != "none" and self.layout != "lst":
            raise ConfigError("v3.snapshot_io=shm with v3.archive needs layout=lst (one record file per batch)")
        if self.mode not in PIPELINE_MODES:
            raise ConfigError(f"mode must be one of {PIPELINE_MODES}, not {self.mode!r}")
        if self.mode == "camera":
            _check_camera(self)

    @property
    def run_key(self) -> str:
        """Ledger/manifest key: the date, plus the LST hours for layout=lst (one run per set)."""
        if self.layout != "lst":
            return self.date
        key = f"{self.date}_{self.run_label}_lst" + "-".join(f"{h:02d}" for h in self.lst_hours)
        # hour_source=memory has another batch layout (one batch per band-hour, no hour-job rows): its own
        # ledger, so a v2 ledger of the same run is never reused (INSERT OR IGNORE on (band, batch))
        return key + "_v3mem" if self.v3.hour_source == "memory" else key

    def peel_for_band(self, band: int) -> PeelParams:
        return self.peel_overrides.get(band, self.peel)


def _check_camera(p: "PipelineConfig") -> None:
    """mode: camera runs on the gsi v3 in-memory path (shared-memory slots, the engine, hour records)."""
    v3 = p.v3
    need = []
    if p.layout != "lst":
        need.append("layout: lst")
    if p.snapshot_phase_centre != "lst":
        need.append("snapshot_phase_centre: lst")
    if p.imaging.imager != "ttcalx":
        need.append("imaging.imager: ttcalx")
    if v3.peel_io != "shm" or v3.snapshot_io != "shm":
        need.append("v3.peel_io: shm and v3.snapshot_io: shm")
    if v3.hour_source != "memory":
        need.append("v3.hour_source: memory")
    if v3.aoflag != "off":
        need.append("v3.aoflag: off (the camera flagger replaces the whole-hour AOFlagger; camera.two_stage adds "
                    "it back at each hour end)")
    if v3.archive != "none":
        need.append("v3.archive: none (camera mode keeps its own record store)")
    if need:
        raise ConfigError("mode: camera needs " + "; ".join(need))
    if not (p.camera.store_dir or [d for d in v3.spill_dirs if d]):
        raise ConfigError("mode: camera needs camera.store_dir or a v3.spill_dirs entry (node-local record store)")


def _badants(v):
    if v is None:
        return None
    if isinstance(v, dict):
        return {(int(k) if str(k).isdigit() else str(k)): str(csv) for k, csv in v.items()}
    return str(v)


def load_pipeline(path: Union[str, Path]) -> PipelineConfig:
    d = yaml.safe_load(Path(path).read_text())
    cal = _require(d, "cal", "pipeline.yaml")
    env = _require(d, "env", "pipeline.yaml")
    peel = PeelParams(**d.get("peel", {}))
    peel_overrides = {
        int(band): PeelParams(**{**vars(peel), **params})
        for band, params in d.get("peel_overrides", {}).items()
    }
    return PipelineConfig(
        date=_date(_require(d, "date", "pipeline.yaml")),
        hours=d.get("hours", "all"),
        bands=[int(b) for b in _require(d, "bands", "pipeline.yaml")],
        batch_size=int(d.get("batch_size", 50)),
        batch_timeout_seconds=(int(d["batch_timeout_seconds"])
                               if d.get("batch_timeout_seconds") else None),
        max_retries=int(d.get("max_retries", 1)),
        data_root=_require(d, "data_root", "pipeline.yaml"),
        output_root=_require(d, "output_root", "pipeline.yaml"),
        chanbin=int(d.get("chanbin", 4)),
        cal=CalTables(bp=_require(cal, "bp", "cal"), xy=_require(cal, "xy", "cal"),
                      sources=_require(cal, "sources", "cal"),
                      aoflagger_strategy=_require(cal, "aoflagger_strategy", "cal"),
                      rfi_sources=cal.get("rfi_sources"),
                      badants=_badants(cal.get("badants"))),
        peel=peel,
        peel_overrides=peel_overrides,
        imaging=ImagingParams(**d.get("imaging", {})),
        movie=MovieParams(**d.get("movie", {})),
        do_aoflag=bool(d.get("do_aoflag", True)),
        do_badants=bool(d.get("do_badants", True)),
        env=RuntimeEnv(**env),
        keep_ms_root=d.get("keep_ms_root") or None,
        hour_imaging=HourImagingParams(**d.get("hour_imaging", {})),
        fix_uvw=_fix_uvw_mode(d.get("fix_uvw", "centroid")),
        layout=str(d.get("layout", "utc")),
        lst_hours=[int(h) for h in d.get("lst_hours", [])],
        run_label=str(d.get("run_label", "")),
        sun_cut=bool(d.get("sun_cut", True)),
        snapshot_phase_centre=str(d.get("snapshot_phase_centre", "zenith")),
        chgcentre=str(d.get("chgcentre", "/opt/bin/chgcentre")),
        keep_ms_local=d.get("keep_ms_local") or None,
        keep_ms_local_min_free_gb=float(d.get("keep_ms_local_min_free_gb", 100.0)),
        stream_hour_images=bool(d.get("stream_hour_images", False)),
        wideband_per_hour=bool(d.get("wideband_per_hour", False)),
        calcache_cleanup=str(d.get("calcache_cleanup", "run")),
        prep=str(d.get("prep", "casa")),
        max_files_per_hour=(int(d["max_files_per_hour"])
                            if d.get("max_files_per_hour") else None),
        description=str(d.get("description") or ""),
        dispatch_band_order=_band_order(d.get("dispatch_band_order"), d["bands"]),
        fpack_deterministic=_bool_key(d.get("fpack_deterministic", False), "fpack_deterministic"),
        v3=V3Params(**(d.get("v3") or {})),
        mode=str(d.get("mode", "hour")),
        camera=_camera_params(d.get("camera")),
    )


def _camera_params(d) -> CameraParams:
    """pipeline.yaml camera: (a mapping; unknown keys are an error, as in every other block)."""
    if d is None:
        return CameraParams()
    if not isinstance(d, dict):
        raise ConfigError(f"camera must be a mapping, not {d!r}")
    known = set(CameraParams.__dataclass_fields__)
    unknown = sorted(set(d) - known)
    if unknown:
        raise ConfigError(f"unknown camera key(s) {unknown}; known: {sorted(known)}")
    return CameraParams(**d)


def _bool_key(value, name: str) -> bool:
    """A pipeline.yaml true / false key (a quoted 'false' would be truthy as bool())."""
    if not isinstance(value, bool):
        raise ConfigError(f"{name} must be true or false, not {value!r}")
    return value


def _band_order(value, bands) -> List[int]:
    """pipeline.yaml dispatch_band_order: a list of distinct integer bands, each one of `bands` (None / [] = [])."""
    if value is None:
        return []
    if not isinstance(value, list) or any(isinstance(b, bool) or not isinstance(b, int) for b in value):
        raise ConfigError(f"dispatch_band_order must be a list of integer bands (MHz), got {value!r}")
    configured = {int(b) for b in bands}
    unknown = [b for b in value if b not in configured]
    if unknown:
        raise ConfigError(f"dispatch_band_order has bands that are not in bands: {unknown}")
    if len(set(value)) != len(value):
        raise ConfigError(f"dispatch_band_order lists a band twice: {value}")
    return list(value)


def _date(value) -> str:
    """pipeline.yaml date: YYYY-MM-DD (it names directories, and node cleanup removes */<date>)."""
    s = str(value)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        raise ConfigError(f"pipeline.yaml date must be YYYY-MM-DD, got {s!r}")
    return s


def _warn_noop(pipeline: PipelineConfig) -> List[str]:
    """Warn about speed switches that are set but do nothing with the rest of the config."""
    import logging
    v3 = getattr(pipeline, "v3", None)
    msgs = []
    if v3 is not None and v3.prep_gain_cache and v3.prep_inmem not in ("on", "shadow"):
        msgs.append("v3.prep_gain_cache only acts in the v3 prep processes (v3.prep_inmem: on); ignored")
    if pipeline.peel.slot_gpu_io and (v3 is None or v3.peel_io != "shm"):
        msgs.append("peel.slot_gpu_io only acts on shared-memory slots (v3.peel_io: shm); ignored")
    if v3 is not None and getattr(v3, "aoflag", "off") != "off" and v3.snapshot_io != "shm":
        msgs.append("v3.aoflag only acts in the shared-memory snapshot path (v3.snapshot_io: shm); ignored")
    if v3 is not None and getattr(v3, "prefetch", False) and not (
            getattr(pipeline, "stream_hour_images", False) and getattr(pipeline, "layout", "utc") == "lst"):
        msgs.append("v3.prefetch only acts in streaming runs (stream_hour_images: true, layout: lst); ignored")
    for m in msgs:
        logging.getLogger("gsi.config").warning(m)
    return msgs


def _check_zest_persistent(cluster: ClusterConfig, pipeline: PipelineConfig) -> None:
    """v3.zest_persistent keeps one daemon per GPU across batches: zest_recycle_files would only RELEASE and
    re-attach to that same daemon every N files (no new process, the warm-start gains dropped), not the
    restart the setting asks for."""
    v3 = getattr(pipeline, "v3", None)
    if v3 is not None and getattr(v3, "zest_persistent", False) and cluster.zest_recycle_files > 0:
        raise ConfigError(f"v3.zest_persistent needs cluster.yaml defaults.zest_recycle_files: 0 (not "
                          f"{cluster.zest_recycle_files}): the persistent daemon is never recycled")


def _warn_feeders(cluster: ClusterConfig, pipeline: PipelineConfig) -> Optional[str]:
    """Warn (no error) when the v3 in-memory prep has fewer feeder threads than prep processes: a feeder untars
    its tar and then waits for its prep task, so with max_feeders < prep_procs some prep processes never get
    work, and even max_feeders = prep_procs leaves them idle during every untar (the snapshot stage is
    prep-bound at 18-32 MHz); max_feeders = prep_procs + 2 keeps them busy.  Returns the message (tests)."""
    v3 = getattr(pipeline, "v3", None)
    if v3 is None or v3.prep_inmem not in ("on", "shadow") or cluster.max_feeders >= v3.prep_procs:
        return None
    msg = (f"cluster.yaml defaults.max_feeders={cluster.max_feeders} < v3.prep_procs={v3.prep_procs}: "
           f"{v3.prep_procs - cluster.max_feeders} prep process(es) never get work and the rest idle while the "
           f"feeders untar (set max_feeders: {v3.prep_procs + 2})")
    import logging
    logging.getLogger("gsi.config").warning(msg)
    return msg


@dataclass(frozen=True)
class Config:
    cluster: ClusterConfig
    subbands: SubbandConfig
    pipeline: PipelineConfig

    @staticmethod
    def load(config_dir: Union[str, Path]) -> "Config":
        d = Path(config_dir)
        cluster = load_cluster(d / "cluster.yaml")
        pipeline = load_pipeline(d / "pipeline.yaml")
        _validate_lustre_write_roots(cluster, pipeline)
        check_protected(pipeline.cal.sources)
        check_protected(pipeline.cal.rfi_sources)
        _check_zest_persistent(cluster, pipeline)
        _warn_feeders(cluster, pipeline)
        _warn_noop(pipeline)
        return Config(cluster, load_subbands(d / "subbands.yaml"), pipeline)
