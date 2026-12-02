"""Site defaults (OVRO-LWA calim nodes): interpreters and directories the pipeline uses unless the
command line names others.  Each can also be set with the environment variable in brackets."""
from __future__ import annotations

import os

# production's pipeline environments
DEVELOPMENT_PYTHON = os.environ.get("OVRO_FASTCAL_DEVELOPMENT_PYTHON",
                                    "/opt/devel/pipeline/envs/development/bin/python")
DEPLOYMENT_PYTHON = os.environ.get("OVRO_FASTCAL_DEPLOYMENT_PYTHON",
                                   "/opt/devel/pipeline/envs/deployment/bin/python")

# bad-antenna (MNC anthealth) lookup: interpreters tried in order, first answer used.  The deployment
# env reaches the current etcd; production's development env does not (README, "Running").
BADANTS_PYTHONS = (DEPLOYMENT_PYTHON, DEVELOPMENT_PYTHON)

# Python with AOFlagger's bindings (>= 3.2.1); None runs the aoflagger executable
AOFLAGGER_PYTHON = DEVELOPMENT_PYTHON

# --aoflagger-engine gpu: directory to put on the GPU Python's path for the bit-exact GPU AOFlagger
# (``ttcalx_imager.aoflag_gpu``, TTCalX >= v0.5.0 + feature/aoflag-gpu, python/ttcalx_imager/src);
# "" = the GPU Python's own ttcalx_imager.  AOFLAG_GPU_PIN: the kernels accepted (source-hash or commit prefix)
AOFLAG_GPU_PATH = os.environ.get("OVRO_FASTCAL_AOFLAG_GPU_PATH", "")
AOFLAG_GPU_PIN = os.environ.get("OVRO_FASTCAL_AOFLAG_GPU_PIN", "")

# RAM-disk scratch directory and the archive polled with --watch
SCRATCH_DIR = os.environ.get("OVRO_FASTCAL_SCRATCH_DIR", "/dev/shm/fastcal")
SLOW_DIR = os.environ.get("OVRO_FASTCAL_SLOW_DIR", "/lustre/pipeline/slow")

# casacore measures data (IERS, leap seconds, observatories) for the GPU imager: the directory production's
# WSClean and chgcentre (/opt/bin, casacore 3.5 in /opt/lib) use, their compiled-in default (no casarc in
# production's environment).  The CASA environment's own casadata (IERS ending 2023-11) is stale.
MEASURES_DIRECTORY = os.environ.get("OVRO_FASTCAL_MEASURES_DIRECTORY", "/opt/measures")
