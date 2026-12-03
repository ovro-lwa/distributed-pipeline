#!/usr/bin/env bash
# Launch one band's camera-mode worker (pipeline.yaml mode: camera; docs/v6_camera.md) on this node, in the site
# runtime environment, as run_worker.sh does for an hour-mode batch.
# Args: <gpu> <config_dir> <band> [--products-gpu N] [--source replay|stream] [--manifest FILE]
#       [--cadence realtime|asap|<speed>] [--summary FILE]
set -eo pipefail
GPU=$1; CONFIG_DIR=$2; BAND=$3; shift 3

# Cores 24-47 run the data recorders: pin to 0-23 unless GSI_TASKSET_CPUS says otherwise ("" = no pinning)
GSI_TASKSET_CPUS=${GSI_TASKSET_CPUS-0-23}
if [[ -n ${GSI_TASKSET_CPUS:-} ]]; then
    taskset -cp "$GSI_TASKSET_CPUS" $$ >/dev/null
fi

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)

CONDA_SH=${GSI_CONDA_SH:-/opt/miniconda3/etc/profile.d/conda.sh}
GSI_RUNTIME_ENV=${GSI_RUNTIME_ENV:-/opt/devel/pipeline/envs/py38_orca_nkosogor}

source "$CONDA_SH"
conda activate "$GSI_RUNTIME_ENV"

mapfile -t CONFIG_ENV < <(python - "$CONFIG_DIR" <<'PY'
import sys
from pathlib import Path
import yaml

env = yaml.safe_load((Path(sys.argv[1]) / "pipeline.yaml").read_text())["env"]
for key in ("dev_env", "julia_bin", "shared_depot", "ttcalx"):
    print(env[key])
PY
)
GSI_DEV_ENV=${GSI_DEV_ENV:-${CONFIG_ENV[0]}}
GSI_JULIA_BIN=${GSI_JULIA_BIN:-${CONFIG_ENV[1]}}
GSI_SHARED_DEPOT=${GSI_SHARED_DEPOT:-${CONFIG_ENV[2]}}
GSI_TTCALX_DIR=${GSI_TTCALX_DIR:-${CONFIG_ENV[3]}}

export OPENBLAS_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=${NUMPY_MADVISE_HUGEPAGE:-0}
export CUDA_VISIBLE_DEVICES=$GPU      # the zest daemon's GPU; the engines get theirs explicitly
export JULIA_CUDA_USE_COMPAT=false
export JULIA_CUDA_NONBLOCKING_SYNCHRONIZATION=false
export JULIA_DEPOT_PATH="/tmp/gsi_depot_${USER}:$GSI_SHARED_DEPOT"
export PATH="$GSI_JULIA_BIN:/opt/bin:$PATH"
export TTCALX_DIR="$GSI_TTCALX_DIR"
export FPACK_BIN="$GSI_DEV_ENV/bin/fpack"
export GSI_WORKERS="$HERE"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

LOG_ROOT=$(python - "$CONFIG_DIR" "$BAND" <<'PY'
import sys
from pathlib import Path
import yaml

config_dir, band = sys.argv[1], sys.argv[2]
p = yaml.safe_load((Path(config_dir) / "pipeline.yaml").read_text())
print(Path(p["output_root"]) / "_logs" / str(p["date"]) / str(p["run_label"]) / f"{band}MHz")
PY
)
mkdir -p "$LOG_ROOT"
LOG="$LOG_ROOT/camera-${BAND}-$(hostname -s)-gpu${GPU}-$(date -u +%Y%m%dT%H%M%S).log"
WRAP=()
[[ -n ${GSI_TASKSET_CPUS:-} ]] && WRAP+=(taskset -c "$GSI_TASKSET_CPUS")
[[ -n ${GSI_NICE:-} ]] && WRAP+=(nice -n "$GSI_NICE")
[[ -n ${GSI_IONICE:-} ]] && WRAP+=(ionice $GSI_IONICE)
# Signals: the worker replaces this shell (exec), so a SIGTERM to this pid is the worker's graceful stop (before,
# the shell died and left the worker running). Its output goes to the log through tee, which ignores TERM, INT and
# HUP: a signal to the whole process group does not cut the log (or the worker's output) while the worker finishes.
exec > >(trap '' TERM INT HUP; exec tee "$LOG") 2>&1
exec "${WRAP[@]}" python -m gpu_subband_imaging.camera.worker "$CONFIG_DIR" "$BAND" --gpu "$GPU" "$@"
