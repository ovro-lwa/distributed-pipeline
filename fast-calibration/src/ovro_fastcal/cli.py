"""Command-line entry point (mirrors calibration_master.py options)."""
from __future__ import annotations

import argparse
import logging
import os
import sys
from typing import List, Optional

from . import pipeline


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OVRO-LWA fast calibration pipeline (CASA-equivalent bandpass)")
    ap.add_argument("data_folder", help="directory with the 10-s calibration MSs")
    ap.add_argument("--output-dir", required=True, help="parent output directory (production: PARENT_OUTPUT_DIR)")
    ap.add_argument("--scratch-dir", default="/dev/shm/fastcal", help="RAM-disk directory for subband MSs")
    ap.add_argument("--nproc", type=int, default=15, help="parallel subband workers")
    ap.add_argument("--bad-antennas", default=None,
                    help="comma-separated antenna indices to flag instead of the MNC lookup (reproducible reruns)")
    ap.add_argument("--skip_mnc_flagging", action="store_true", help="no antenna-health flagging")
    ap.add_argument("--badants-python", default=None,
                    help="comma-separated interpreters for the MNC bad-antenna helper, tried in order")
    ap.add_argument("--single_source", default=None, help="restrict the sky model to one source")
    ap.add_argument("--aoflagger-threads", type=int, default=2)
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
    ap.add_argument("--cpus", default=None, help="taskset CPU list for the imager processes (e.g. 0-23)")
    ap.add_argument("--gpu-cache-dir", default=None,
                    help="persistent directory for the imager's request files and CuPy kernel cache")
    ap.add_argument("--casarc", default=None, help="CASARCFILES for the imager environment")
    ap.add_argument("--gpu-python", default=None, help="Python of the GPU imaging environment")
    ap.add_argument("--qa-workers", type=int, default=24)
    ap.add_argument("--solver", default="gpu", choices=["gpu", "cpu"],
                    help="gpu: converged solve on the GPU; cpu: replica of CASA's iteration scheme")
    ap.add_argument("--gpu-device", default="0", help="GPU id(s) for the bandpass solver, e.g. 0,1 (one solver process per GPU)")
    ap.add_argument("--gpu-workers", type=int, default=1, help="concurrent GPU solver processes")
    ap.add_argument("--gpu-mode", default="casa", choices=["casa", "converged"],
                    help="casa: CASA's iteration scheme (matches production); converged: chi2 minimum (StefCal)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    logging.getLogger("ovro_fastcal").setLevel(logging.DEBUG if a.verbose else logging.INFO)
    bad = None if a.bad_antennas is None else [int(x) for x in a.bad_antennas.split(",") if x.strip()]
    imaging_overrides = {"gpus": tuple(int(g) for g in a.gpus.split(",") if g.strip()),
                         "scratch_dir": a.gpu_cache_dir or os.path.join(a.scratch_dir, "imaging"), "nice": 10}
    if a.cpus:
        imaging_overrides["cpu_affinity"] = a.cpus
    if a.casarc:
        imaging_overrides["extra_env"] = {"CASARCFILES": a.casarc}
    if a.gpu_python:
        imaging_overrides["gpu_python"] = a.gpu_python
    run_opts = {"solver": a.solver, "gpu_device": a.gpu_device, "gpu_mode": a.gpu_mode, "gpu_workers": a.gpu_workers}
    if a.badants_python:
        run_opts["badants_pythons"] = tuple(p for p in a.badants_python.split(",") if p.strip())
    if a.gpu_python:
        run_opts["gpu_python"] = a.gpu_python
    opts = pipeline.Options(input_dir=os.path.abspath(a.data_folder), output_base=os.path.abspath(a.output_dir),
                            scratch_dir=a.scratch_dir, nproc=a.nproc, bad_antennas=bad,
                            skip_mnc_flagging=a.skip_mnc_flagging, single_source=a.single_source,
                            aoflagger_threads=a.aoflagger_threads, keep_scratch=a.keep_scratch,
                            skip_delay=a.skip_delay_calibration, skip_imaging=a.skip_imaging, skip_qa=a.skip_qa,
                            no_move_results=a.no_move_results, skip_cleanup=a.skip_cleanup,
                            qa_workers=a.qa_workers, write_calibrated_ms=a.write_calibrated_ms, imaging_overrides=imaging_overrides, **run_opts)
    ctx = pipeline.run(opts)
    return 0 if ctx.get("success") else 1


if __name__ == "__main__":
    sys.exit(main())
