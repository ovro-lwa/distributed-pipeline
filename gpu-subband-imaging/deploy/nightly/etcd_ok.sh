#!/bin/bash
# exit 0 when the MNC etcd anthealth service answers with a non-empty bad-antenna list (2026-11-21: etcd down,
# calibration and the bad-antenna lookups failed); the real-time stream and the nightly wait for this.
# usage: etcd_ok.sh [python]
#   python  the interpreter with mnc (the same one as pipeline.yaml env.badants_python): the argument, else
#           $GSI_BADANTS_PYTHON, else the deployment env (2026-12-03: the development env's etcd3 client no
#           longer connects)
# HOME and the XDG dirs point to a writable directory ($GSI_BADANTS_HOME, else <tmp>/gsi-badants-<user>), as in the
# pipeline's lookup: astropy writes ~/.astropy and fails in a full home.
PY=${1:-${GSI_BADANTS_PYTHON:-/opt/devel/pipeline/envs/deployment/bin/python}}
H=${GSI_BADANTS_HOME:-${TMPDIR:-/tmp}/gsi-badants-$(id -un)}
mkdir -p "$H/.cache" "$H/.config" 2>/dev/null
HOME=$H XDG_CACHE_HOME=$H/.cache XDG_CONFIG_HOME=$H/.config timeout 120 "$PY" -c "
import sys
from astropy.time import Time
from mnc import anthealth
c, bad = anthealth.get_badants(\"selfcorr\", time=Time.now().mjd)
sys.exit(0 if c is not None and len(bad) > 0 else 1)" > /dev/null 2>&1
