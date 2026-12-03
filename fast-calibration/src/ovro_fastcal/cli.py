"""Command-line entry point (mirrors calibration_master.py options)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import List, Optional

from . import pipeline, site_config


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OVRO-LWA fast calibration pipeline (CASA-equivalent bandpass)")
    ap.add_argument("data_folder", help="directory with the 10-s calibration MSs (with --watch: the staging "
                                        "directory the archive files are extracted into)")
    ap.add_argument("--output-dir", required=True, help="parent output directory (production: PARENT_OUTPUT_DIR)")
    ap.add_argument("--scratch-dir", default=site_config.SCRATCH_DIR, help="RAM-disk directory for subband MSs")
    ap.add_argument("--nproc", type=int, default=15, help="parallel subband workers")
    ap.add_argument("--bad-antennas", default=None,
                    help="comma-separated antenna indices to flag instead of the MNC lookup (reproducible reruns)")
    ap.add_argument("--skip_mnc_flagging", action="store_true", help="no antenna-health flagging")
    ap.add_argument("--badants-python", default=None,
                    help="comma-separated interpreters for the MNC bad-antenna helper, tried in order (default: "
                         f"{','.join(site_config.BADANTS_PYTHONS)}); production's own lookup is "
                         f"{site_config.DEVELOPMENT_PYTHON} alone")
    ap.add_argument("--replay-production-badants", default=None, metavar="LOG",
                    help="use the bad antennas of the production run whose log is LOG (its lookup outcome: "
                         "failed -> ADDITIONAL list, empty -> FALLBACK list), to reproduce its products; a "
                         "successful production lookup is not in its log: use --bad-antennas then")
    ap.add_argument("--single_source", default=None, help="restrict the sky model to one source")
    ap.add_argument("--aoflagger-threads", type=int, default=2,
                    help="AOFlagger threads (executable -j) or processes (Python bindings) per subband")
    ap.add_argument("--aoflagger-python", default=site_config.AOFLAGGER_PYTHON,
                    help="Python with AOFlagger's bindings (>= 3.2.1) for the strategy run; '' runs the "
                         "aoflagger executable on each subband MS instead (same flags, slower)")
    ap.add_argument("--aoflagger-engine", default="auto", choices=["auto", "cpu", "gpu"],
                    help="gpu: run the strategy on the GPU (bit-exact port of AOFlagger 3.2.1, one flagging server "
                         "per --aoflag-gpus device during the preparation; CPU bindings as fallback); auto "
                         "(default): gpu when a GPU environment is given (--gpu-python and --aoflag-gpu-path), "
                         "cpu otherwise")
    ap.add_argument("--aoflag-gpus", default=None, help="GPU ids of the GPU flagging servers (default: --gpu-device)")
    ap.add_argument("--aoflag-gpu-path", default=site_config.AOFLAG_GPU_PATH,
                    help="directory with the ttcalx_imager package that has aoflag_gpu (TTCalX python/ttcalx_imager/src; "
                         "'' = the GPU Python's own ttcalx_imager)")
    ap.add_argument("--aoflag-gpu-pin", default=site_config.AOFLAG_GPU_PIN,
                    help="accept only these GPU AOFlagger kernels: a prefix (>= 7 hex digits) of their "
                         "aoflag_gpu.source_sha256() or clean TTCalX git commit; others -> CPU AOFlagger")
    ap.add_argument("--aoflag-gpu-timeout", type=float, default=600.0,
                    help="seconds a subband waits for a GPU flagging server (starting servers included) before "
                         "it runs on the CPU")
    ap.add_argument("--aoflag-start-timeout", type=float, default=None,
                    help="seconds a subband waits for GPU flagging servers that are still warming up before it "
                         "runs on the CPU (default 300, or OVRO_FASTCAL_AOFLAG_START_TIMEOUT)")
    ap.add_argument("--prepare", dest="prepare_mode", default="direct", choices=["direct", "ms"],
                    help="preparation: 'direct' reads the input MSs straight into the subband arrays and applies "
                         "chgcentre's rotation there (no concatenated subband MS; default); 'ms' builds each subband "
                         "MS, runs chgcentre on it and reads it (the earlier path, same products)")
    ap.add_argument("--uvw-engine", default="chgcentre", choices=["chgcentre", "measures"],
                    help="--prepare direct: new UVW from the chgcentre binary (-only-uvw on a metadata-only MS: "
                         "bit-identical) or from python-casacore measures (agrees to ~1e-12 m)")
    ap.add_argument("--read-threads", type=int, default=1,
                    help="--prepare direct: input MSs of a subband read concurrently")
    ap.add_argument("--rotate-threads", type=int, default=1,
                    help="--prepare direct: numba threads of the phase rotation of a subband")
    ap.add_argument("--keep-scratch", action="store_true", help="keep subband MSs and arrays")
    ap.add_argument("--write-calibrated-ms", action="store_true",
                    help="also write per-subband calibrated MSs (<subband>_cal.ms, DATA calibrated)")
    ap.add_argument("--skip_delay_calibration", action="store_true")
    ap.add_argument("--skip_imaging", action="store_true")
    ap.add_argument("--skip_qa", action="store_true")
    ap.add_argument("--skip_cleanup", "--keep_intermediate_ms", dest="skip_cleanup", action="store_true",
                    help="keep intermediate images (production --skip_cleanup)")
    ap.add_argument("--no_move_results", action="store_true")
    ap.add_argument("--gpus", default="0", help="comma-separated GPU ids for the imager")
    ap.add_argument("--cpus", default="0-23", help="cores of the run (pools and imager), e.g. 0-23")
    ap.add_argument("--imager-cpus", default=None,
                    help="imager's share of --cpus during imaging (e.g. 0-15); the delay step, QA and plots "
                         "then use the remaining cores")
    ap.add_argument("--fullsky-w-bins", type=int, default=None,
                    help="w bins of the full-sky images' w-term factorisation (default 6; 1: one factorisation "
                         "over the whole w range, the imager before release 2026-12)")
    ap.add_argument("--gpu-cache-dir", default=None,
                    help="persistent directory for the imager's request files and CuPy kernel cache")
    ap.add_argument("--casarc", default=None,
                    help="CASARCFILES for the imager environment (default: a casarc written to the scratch "
                         f"directory with measures.directory {site_config.MEASURES_DIRECTORY}, the measures data "
                         "of production's WSClean)")
    ap.add_argument("--gpu-python", default=None, help="Python of the GPU imaging environment")
    ap.add_argument("--qa-workers", type=int, default=16)
    ap.add_argument("--side-nice", type=int, default=9,
                    help="niceness added to the delay step, QA and plot workers, which overlap imaging")
    ap.add_argument("--solver", default="gpu", choices=["gpu", "cpu"],
                    help="where the CASA-replica bandpass solve runs: gpu (gpu_worker, --gpu-python) or cpu "
                         "(numba, one worker per subband)")
    ap.add_argument("--gpu-device", default="0", help="GPU id(s) for the bandpass solver, e.g. 0,1 (one solver process per GPU)")
    ap.add_argument("--gpu-workers", type=int, default=1, help="concurrent GPU solver processes")
    ap.add_argument("--watch", action="store_true",
                    help="start on arrival: poll the archive for the scheduler's file choice (--date, --t0) and "
                         "stage and prepare each subband as soon as its files are complete")
    ap.add_argument("--slow-dir", default=site_config.SLOW_DIR, help="archive root polled with --watch")
    ap.add_argument("--date", default=None, help="archive date directory (YYYY-MM-DD) for --watch")
    ap.add_argument("--t0", default=None,
                    help="scheduler target time for --watch, UTC (HH:MM:SS on --date, or YYYY-MM-DDTHH:MM:SS)")
    ap.add_argument("--poll-seconds", type=float, default=2.0, help="archive poll interval with --watch")
    ap.add_argument("--stable-polls", type=int, default=2,
                    help="polls without a size change before a file counts as complete (--watch)")
    ap.add_argument("--arrival-timeout", type=float, default=3600.0,
                    help="seconds to wait for missing subbands before continuing without them (--watch)")
    ap.add_argument("--from-stage", default="prepare", choices=["prepare", "solve"],
                    help="solve: reuse the preparation of a --keep-scratch run (--resume-scratch) and rerun "
                         "everything after it")
    ap.add_argument("--resume-scratch", default=None,
                    help="scratch run directory (<scratch-dir>/<stamp>) of a --keep-scratch run, for --from-stage")
    ap.add_argument("--run-record", default=None,
                    help="JSON file for the run record (code commit, step timings, bad antennas and their source); "
                         "default: <scratch-dir>/<run>_fastcal_run.json, outside the result tree")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def parse_cpus(spec: str) -> List[int]:
    """taskset-style CPU list ('0-15,20,22-23') as a list of core ids."""
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def replay_badants(log_path: str):
    """Bad antennas of a production run from its log (flagging.replay_bad_antennas)."""
    from . import flagging, production
    cfg = production.module("pipeline_config")
    with open(log_path, errors="replace") as f:
        text = f.read()
    try:
        return flagging.replay_bad_antennas(text, cfg.ADDITIONAL_BAD_ANTENNAS, cfg.FALLBACK_BAD_ANTENNAS)
    except ValueError as exc:
        raise SystemExit(f"--replay-production-badants {log_path}: {exc}")


def write_casarc(directory: str, measures: str = site_config.MEASURES_DIRECTORY) -> str:
    """A casarc in `directory` that points casacore at `measures` (read-only use); returns its path."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "casarc")
    tmp = path + f".{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(f"measures.directory: {measures}\n")
    os.replace(tmp, path)
    return path


def arrival_options(a: argparse.Namespace) -> pipeline.ArrivalOptions:
    """ArrivalOptions from --watch arguments (--date and --t0 required)."""
    if not a.date or not a.t0:
        raise SystemExit("--watch needs --date and --t0")
    t0 = datetime.fromisoformat(a.t0 if "T" in a.t0 else f"{a.date}T{a.t0}")
    return pipeline.ArrivalOptions(slow_dir=a.slow_dir, date=a.date, t0=t0, poll_seconds=a.poll_seconds,
                                   stable_polls=a.stable_polls, timeout_seconds=a.arrival_timeout)


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    logging.getLogger("ovro_fastcal").setLevel(logging.DEBUG if a.verbose else logging.INFO)
    if a.watch and not logging.getLogger().handlers:
        # the production log file is set up once all files are staged; log the arrival phase to the console
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    bad = None if a.bad_antennas is None else [int(x) for x in a.bad_antennas.split(",") if x.strip()]
    imaging_overrides = {"gpus": tuple(int(g) for g in a.gpus.split(",") if g.strip()),
                         "scratch_dir": a.gpu_cache_dir or os.path.join(a.scratch_dir, "imaging"), "nice": 10}
    cpus = parse_cpus(a.cpus)
    imager_cpus = parse_cpus(a.imager_cpus) if a.imager_cpus else None
    imaging_overrides["cpu_affinity"] = a.imager_cpus or a.cpus
    imaging_overrides["extra_env"] = {"CASARCFILES": a.casarc or write_casarc(a.scratch_dir)}
    if a.gpu_python:
        imaging_overrides["gpu_python"] = a.gpu_python
    if a.fullsky_w_bins is not None:
        if a.fullsky_w_bins < 1:
            raise SystemExit("--fullsky-w-bins must be at least 1")
        imaging_overrides["fullsky_w_bins"] = a.fullsky_w_bins
    run_opts = {"solver": a.solver, "gpu_device": a.gpu_device, "gpu_workers": a.gpu_workers}
    if a.replay_production_badants and (a.badants_python or bad is not None):
        raise SystemExit("--replay-production-badants cannot be combined with --badants-python or --bad-antennas")
    if a.replay_production_badants:
        bad, outcome, block = replay_badants(a.replay_production_badants)
        run_opts["bad_antennas_source"] = f"production log {os.path.abspath(a.replay_production_badants)} ({outcome})"
        run_opts["bad_antennas_log"] = block
    elif bad is not None:
        run_opts["bad_antennas_source"] = "--bad-antennas"
    if a.badants_python:
        run_opts["badants_pythons"] = tuple(p for p in a.badants_python.split(",") if p.strip())
    if a.gpu_python:
        run_opts["gpu_python"] = a.gpu_python
    engine, engine_reason = pipeline.resolve_aoflagger_engine(a.aoflagger_engine, a.gpu_python, a.aoflag_gpu_path,
                                                              a.aoflagger_python or None)
    opts = pipeline.Options(input_dir=os.path.abspath(a.data_folder), output_base=os.path.abspath(a.output_dir),
                            scratch_dir=a.scratch_dir, nproc=a.nproc, bad_antennas=bad,
                            skip_mnc_flagging=a.skip_mnc_flagging, single_source=a.single_source,
                            aoflagger_threads=a.aoflagger_threads,
                            aoflagger_python=a.aoflagger_python or None, keep_scratch=a.keep_scratch,
                            aoflagger_engine=engine, aoflagger_engine_reason=engine_reason, aoflag_gpus=a.aoflag_gpus,
                            aoflag_gpu_path=a.aoflag_gpu_path, aoflag_gpu_pin=a.aoflag_gpu_pin,
                            aoflag_gpu_timeout=a.aoflag_gpu_timeout, aoflag_start_timeout=a.aoflag_start_timeout,
                            prepare_mode=a.prepare_mode,
                            uvw_engine=a.uvw_engine, read_threads=a.read_threads, rotate_threads=a.rotate_threads,
                            skip_delay=a.skip_delay_calibration, skip_imaging=a.skip_imaging, skip_qa=a.skip_qa,
                            no_move_results=a.no_move_results, skip_cleanup=a.skip_cleanup,
                            qa_workers=a.qa_workers, side_nice=a.side_nice,
                            write_calibrated_ms=a.write_calibrated_ms, cpus=cpus, imager_cpus=imager_cpus,
                            imaging_overrides=imaging_overrides, run_record=a.run_record, **run_opts)
    if a.watch:
        opts.arrival = arrival_options(a)
    if a.from_stage != "prepare":
        if a.watch or not a.resume_scratch:
            raise SystemExit("--from-stage solve needs --resume-scratch and cannot be combined with --watch")
        opts.from_stage, opts.resume_scratch = a.from_stage, os.path.abspath(a.resume_scratch)
    ctx = pipeline.run(opts)
    return 0 if ctx.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
