# Deployment

A deployment is one checkout of this repository plus the TTCalX tree and the imager venv its
config points at. Every node must see it at the same absolute path (shared mount), together
with the config snapshot, manifests, inputs, calibration tables and the output tree. The
control host needs passwordless SSH to every worker in `cluster.yaml`.

| piece | where it is set | v2 production |
|---|---|---|
| gsi code | `GSI_HOME` (in the env script) | `<deploy>/distributed-pipeline/gpu-subband-imaging` at tag `gsi-v2` |
| worker launcher | `GSI_WORKER_SH` (default: `workers/run_worker.sh` beside the config dir) | `$GSI_HOME/workers/run_worker.sh` |
| pipeline conda env | `GSI_RUNTIME_ENV` (`run_worker.sh`, `setup_node.sh`), `GSI_CONDA_SH` | python-casacore, CASA, PyYAML |
| TTCalX (Julia) | `env.ttcalx`, `env.julia_bin`, `env.shared_depot` in `pipeline.yaml` (`GSI_TTCALX_DIR`, `GSI_JULIA_BIN`, `GSI_SHARED_DEPOT` override) | TTCalX `gsi-v2` (748884a) |
| imager venv | `hour_imaging.ttcalx_image` (`<venv>/bin/ttcalx-image`); its `python` runs the snapshot imager unless `imaging.gpu_python` is set | `ttcalx_imager` of TTCalX `gsi-v2` |
| fpack | `env.dev_env` (`<dev_env>/bin/fpack`) | |
| bad-antenna lookup (MNC anthealth) | `env.badants_python` (default `<dev_env>/bin/python`); `deploy/nightly/etcd_ok.sh`: argument or `GSI_BADANTS_PYTHON` | `/opt/devel/pipeline/envs/deployment/bin/python` (since 2026-12-03) |

The env script (`/opt/devel/pipeline/gsi-v2/gsi_env.sh` in production) activates the conda env and
exports `GSI_HOME`, `PYTHONPATH=$GSI_HOME/src`, `GSI_WORKER_SH`, the worker pinning
(`GSI_TASKSET_CPUS`, `GSI_NICE`, `GSI_IONICE`), `NUMPY_MADVISE_HUGEPAGE=0` and `CASARCFILES`
(casacore measures data for `fix_uvw`). Source it before `gsi` or `run_nightly_lst.py` (README).

The imager venv: `pip install -e '<TTCalX tree>/python/ttcalx_imager[gpu]'`
(see the [TTCalX install notes](https://nkosogor.github.io/TTCalX/)).

## Node setup

Run once per GPU node (precompiles TTCalX into the shared depot, probes each GPU):

```bash
ssh <node> 'bash <GSI_HOME>/deploy/setup_node.sh'
```

It writes `/tmp/gsi_caps_$USER.txt`; put failed GPUs in `cluster.yaml` `disabled_gpus`.

### CuPy kernel cache (new imager release)

The snapshot / hour imager compiles each new CuPy kernel once per GPU architecture into `CUPY_CACHE_DIR`
(`hour_imaging.env` of the config; node-local, e.g. `/fast/pipeline/gsi_v5/cupy_cache`). Without a warm cache the
first snapshot of every batch on a node compiles them (v5 e2e test: ~36 s, ~220 kernels, although the cache had
been seeded from v4's). Pre-warm it on each GPU node after the imager venv is built, as the user that runs the
pipeline (the cache files must be readable and writable by it):

```bash
ssh <node> 'GSI_WARM_CUPY=1 GSI_IMAGER_PYTHON=/opt/devel/pipeline/gsi-v5/venv/bin/python \
    GSI_CUPY_CACHE_DIR=/fast/pipeline/gsi_v5/cupy_cache bash <GSI_HOME>/deploy/setup_node.sh'
```

On the calim nodes `setup_node.sh`'s defaults (`/opt/gsi/...`) do not exist; also pass
`GSI_RUNTIME_ENV=/opt/devel/pipeline/envs/py38_orca_nkosogor GSI_JULIA_BIN=/opt/devel/nkosogor/nkosogor/julia-1.10.4/bin
GSI_SHARED_DEPOT=/opt/devel/nkosogor/nkosogor/julia_depot` (as the gsi-v4 / gsi-v5 deploys were built). The warm step
is CPU-bound: ~1.5-2 min on an idle node, up to ~8 min on a heavily loaded one (2026-11-24, calim00); a handful of
small hour-stage kernels (< 1 s) still compile on the first real run.

or the warm step alone (one GPU of each model on the node):

```bash
CUPY_CACHE_DIR=/fast/pipeline/gsi_v5/cupy_cache CUDA_VISIBLE_DEVICES=0 taskset -c 0-23 nice -n 10 \
    /opt/devel/pipeline/gsi-v5/venv/bin/python <GSI_HOME>/deploy/warm_cupy_cache.py
```

`warm_cupy_cache.py` needs no data: it images synthetic visibilities at each band-geometry tier (18-36, 41-59,
64-82 MHz) through the engine's snapshot path (GPU re-phase, `gpu_select` with the stored-frame UVW, the zenith and
the production gridding, DFT and degridding major cycles) and one small hour stage per tier, with `TTCALX_V5=1`
(`--no-v5` for the v4 settings, `--no-hour` for snapshots only); ~1.5 min on an empty cache (216 kernel files on
an A4000), ~40 s on a warm one. It ends with "N kernel file(s) added"; a second run adds none, and real 32 / 82 MHz
snapshots (zenith and production path) imaged after it added none either (2026-11-24, calim07). Do it while no
pipeline runs on the node (it uses up to 10 GB of the GPU, and the whole GPU in the hour stage).

## Updating a copy

`deploy/sync_to_server.sh <host> <dest>` rsyncs the committed subproject (not `config*/`) and
writes `<dest>/.gsi-version`; each run records that revision in its metadata. A git checkout at
a tag works as well, but then remove any old `.gsi-version`: the marker takes precedence over git
in the recorded revision.

## Switching to v3

1. Deploy TTCalX `v0.3.0` as a separate tree next to the `gsi-v2` one, and precompile it
   (`GSI_TTCALX_DIR=<new TTCalX> setup_node.sh` on each node).
2. Build a new imager venv from that tree's `python/ttcalx_imager`.
3. Check out gsi `main` as a separate copy with its own env script (`GSI_HOME`, `GSI_WORKER_SH`).
4. Copy the production config and point it at the new pieces: `env.ttcalx`,
   `hour_imaging.ttcalx_image`; add the `peel:` and `v3:` lines from the README ("v3: in-memory
   band-hour"). With `hour_source: memory`, `batch_timeout_seconds` must be at least
   `hour_imaging.timeout_seconds` + 1800 + `v3.budget_margin_s` (`gsi dry-run` checks it).
5. Shadow run: the new copy on one night into a separate `output_root` (and `state_dir`), compared
   with the v2 products, before the nightly job is switched. Lustre writes outside
   `/lustre/pipeline/snapshots_gpu_pipeline` need `GSI_ALLOWED_LUSTRE_WRITE_ROOT`.
6. Switch the nightly job to the new env script and config.

Rollback: point the nightly job back at the `gsi-v2` deploy (env script, config, TTCalX tree and
venv are unchanged).

## Switching to v5

As v4: a new `/opt/devel/pipeline/gsi-v5` (`$G` below) next to `gsi-v4`, which stays the rollback. The nightly is
`deploy/nightly/daily_guarded.sh` + `night_guarded.sh` (gsi-v4's `daily_guarded_v4.sh` / `night_guarded_v4.sh`
with the deploy dir as `G`; `bp_ramp.py` and `etcd_ok.sh` beside them). They run on calim02 as `pipeline`, source
`$G/gsi_env.sh`, read the template `$G/config-lst-v5-template` and write `$G/config-lst-v5-auto`, the logs
(`night_guard_<date>.log`, `nightly_<date>.log`), `run_label_<date>.txt` and `last_good_bp.txt` in `$G`.

Run every git step in the deploy trees as the `pipeline` user (`sudo -iu pipeline`): the trees belong to it, and
git run by another user stops with "detected dubious ownership" (do not add a global `safe.directory`).

1. TTCalX. The tag `v0.5.0` must be pushed to https://github.com/nkosogor/TTCalX.git first (the release branch
   `release/v0.5.0` is not on GitHub); the deploy trees have no git remote, so fetch the tag by URL:

   ```bash
   G=/opt/devel/pipeline/gsi-v5
   git clone https://github.com/nkosogor/TTCalX.git $G/TTCalX      # or copy the gsi-v4 tree, then:
   git -C $G/TTCalX fetch https://github.com/nkosogor/TTCalX.git tag v0.5.0
   git -C $G/TTCalX checkout --detach v0.5.0
   git -C $G/TTCalX log --oneline -1          # the reviewed v0.5.0 commit (README "Versions" row)
   ```

   (Before a push, a `git bundle` works the same way; give `git -C <repo> fetch` an absolute bundle path, since a
   relative one is resolved inside `<repo>`.)

   Copy `Manifest.toml` from the v4 tree (no new Julia dependencies) and precompile
   (`GSI_TTCALX_DIR=$G/TTCalX setup_node.sh` on each node).
2. Imager venv, built as v4's (`/opt/devel/pipeline/gsi-v4/venv`: a plain venv of `py310_orca`, the imager
   installed editable from its TTCalX tree, the other packages at v4's versions):

   ```bash
   /opt/devel/pipeline/envs/py310_orca/bin/python -m venv $G/venv
   /opt/devel/pipeline/gsi-v4/venv/bin/pip freeze --exclude-editable > $G/venv_pins.txt
   $G/venv/bin/pip install -c $G/venv_pins.txt -e "$G/TTCalX/python/ttcalx_imager[gpu]"
   $G/venv/bin/python -c 'import ttcalx_imager as t; print(t.__version__, t.__file__)'   # 0.5.0, under $G/TTCalX
   ```
3. gsi: the tag `gsi-v5` checked out as `$G/distributed-pipeline`, and `$G/gsi_env.sh` =
   `deploy/nightly/gsi_env.sh` (gsi-v4's with `gsi-v4` -> `gsi-v5`).
   Then pre-warm the CuPy kernel cache on every GPU node ("CuPy kernel cache" above:
   `GSI_WARM_CUPY=1 GSI_IMAGER_PYTHON=$G/venv/bin/python GSI_CUPY_CACHE_DIR=/fast/pipeline/gsi_v5/cupy_cache`).
4. Template: `cp -r $G/distributed-pipeline/gpu-subband-imaging/deploy/config-lst-v5-template
   $G/config-lst-v5-template` (the v4 nightly template + the v5 keys; `git log -p` of the directory shows the
   change). Its paths assume `$G` and `/fast/pipeline/gsi_v5`.
5. Shadow / comparison run on hours v4 already made, never overlapping a nightly (a test's `cleanup-nodes`
   deletes the nightly's node caches).
6. Switch the nightly (calim02, as `pipeline`), between two nights: never run the v4 and v5 loops at once. Both
   use the same `state_dir` and `output_root`, and each keeps its own run labels in its `$G`, so two loops would
   run the same date twice into one tree under two run labels.

   ```bash
   N=/opt/devel/pipeline/gsi-v5/distributed-pipeline/gpu-subband-imaging/deploy/nightly
   # a. wait until v4's current night has finished: its night_guard_<date>.log ends with "night <date> finished",
   #    and nothing of it runs any more
   pgrep -af 'run_nightly_lst|gpu_subband_imaging.cli'          # empty (a test run's --config is not the nightly)
   # b. stop the v4 loop (it is then only waiting for the next date's calibration)
   screen -ls                                                   # daily_v4
   screen -S daily_v4 -X quit
   pgrep -af daily_guarded_v4                                   # empty
   # c. the reference bandpass table carries over
   cp /opt/devel/pipeline/gsi-v4/last_good_bp.txt /opt/devel/pipeline/gsi-v5/last_good_bp.txt
   # d. the first v5 date: the next date v4 has not started (no "starting night" in gsi-v4/night_guard_<date>.log)
   D=2026-MM-DD
   CHECK_ONLY=1 G=/opt/devel/pipeline/gsi-v5 bash $N/night_guarded.sh $D     # optional: calibration check only
   screen -dmS daily_v5 bash -c "G=/opt/devel/pipeline/gsi-v5 bash $N/daily_guarded.sh $D 2>&1 | tee -a /opt/devel/pipeline/gsi-v5/daily_v5.log; exec bash"
   ```

   The loop logs "starting night <date> on gsi-v5" to `$G/night_guard_<date>.log`.

Rollback to v4 (its deploy, template, TTCalX tree and venv are unchanged): the same steps the other way round.
Wait for (or stop) the running v5 night, `screen -S daily_v5 -X quit`, check `pgrep -af daily_guarded` is empty,
`cp /opt/devel/pipeline/gsi-v5/last_good_bp.txt /opt/devel/pipeline/gsi-v4/` (the tables v5 accepted), and start
`screen -dmS daily_v4 bash -c "bash /opt/devel/pipeline/gsi-v4/daily_guarded_v4.sh <next date> 2>&1 | tee -a
/opt/devel/pipeline/gsi-v4/daily_v4.log; exec bash"`. A night v5 stopped in the middle is redone on v4 with
`night_guarded_v4.sh <date>`: v4 writes it under its own run label (v4 has no `run_label_<date>.txt` for it); the
partial v5 run directory stays under the v5 label.

## Switching to v5.1

A new `/opt/devel/pipeline/gsi-v5.1` (`$G`) next to `gsi-v5`, which stays the rollback. Only the gsi code, the env
script, the template and the logs are new; v5.1 has no TTCalX change, so it uses gsi-v5's TTCalX v0.5.0 tree, imager
venv and CuPy kernel cache (the template points there). That is safe because:

- TTCalX is the same tag (v0.5.0) and v5.1 adds no TTCalX code: the daemon's new `RELEASE` command lives in gsi's
  `workers/zest_daemon.jl` (from the v5.1 checkout) and calls only TTCalX v0.5.0 functions. Same tree path, so the
  Julia precompile cache in the shared depot is the one v5 uses (no precompile step).
- The imager venv is the same imager (v0.5.0, editable from that tree); the CuPy cache holds the same kernels, keyed
  by source and GPU, written atomically.
- v5 and v5.1 never run at the same time (one nightly loop at a time), and neither changes those pieces.

So do not update or remove gsi-v5's `TTCalX`, `venv` or `/fast/pipeline/gsi_v5/cupy_cache` while v5.1 is in use. A
TTCalX change later means a new deploy with its own tree, venv and cache, as for v5. The one exception is TTCalX
v0.5.1 for the GPU AOFlagger: it only adds the module `ttcalx_imager.aoflag_gpu`, which nothing imports unless
`v3.aoflag_engine` is `gpu`, so it goes into this shared tree ("Switching to the GPU AOFlagger" below).

Run every step as `pipeline` (`sudo -iu pipeline`) on calim02.

1. gsi: the tag `gsi-v5.1` must be on https://github.com/ovro-lwa/distributed-pipeline.git first,
   or use a bundle (absolute path) in place of the URL:

   ```bash
   G=/opt/devel/pipeline/gsi-v5.1
   mkdir $G
   git clone /opt/devel/pipeline/gsi-v5/distributed-pipeline $G/distributed-pipeline     # local copy, then the tag:
   git -C $G/distributed-pipeline remote remove origin
   git -C $G/distributed-pipeline fetch https://github.com/ovro-lwa/distributed-pipeline.git tag gsi-v5.1
   git -C $G/distributed-pipeline checkout --detach gsi-v5.1
   git -C $G/distributed-pipeline log --oneline -1          # the release commit (README "Versions" row v5.1)
   ```
2. Env script: gsi-v5's with the gsi home of this deploy.

   ```bash
   sed 's#/opt/devel/pipeline/gsi-v5/#/opt/devel/pipeline/gsi-v5.1/#; s#gsi-v5 GPU#gsi-v5.1 GPU#' \
       $G/distributed-pipeline/gpu-subband-imaging/deploy/nightly/gsi_env.sh > $G/gsi_env.sh
   grep GSI_HOME= $G/gsi_env.sh       # /opt/devel/pipeline/gsi-v5.1/distributed-pipeline/gpu-subband-imaging
   ```
3. Template and reference table:

   ```bash
   cp -r $G/distributed-pipeline/gpu-subband-imaging/deploy/config-lst-v5.1-template $G/config-lst-v5.1-template
   cp /opt/devel/pipeline/gsi-v5/last_good_bp.txt $G/last_good_bp.txt
   (source $G/gsi_env.sh && python -c "from gpu_subband_imaging.config import Config; \
       c = Config.load('$G/config-lst-v5.1-template'); print(c.pipeline.env.ttcalx, c.cluster.max_feeders)")
   ```

   The template is gsi-v5's plus the v5.1 keys (`tests/test_deploy_v5_1_template.py` checks the difference) and
   `work_root: /fast/pipeline/gsi_v5_1` (the workers create it on each node). `fpack_deterministic` stays off:
   turning it on (`fpack -qt 4`) changes the archived snapshot pixels at the dither level, a separate decision.
   No node setup is needed (same Julia depot, CuPy cache already warm from the v5 deploy).
4. Confirmation run on hours v5 already made (e.g. the 2026-10-24 test input), never overlapping a nightly, and its
   comparison with v5 (peel lines, flags, QA, images within the rerun floor).
5. Switch the nightly between two nights exactly as in "Switching to v5" step 6, with `gsi-v5` -> `gsi-v5.1`: wait
   for or stop the running v5 loop (`screen -S daily_v5 -X quit`), `pgrep -af 'daily_guarded|run_nightly_lst|gpu_subband_imaging.cli'` empty,
   `cp /opt/devel/pipeline/gsi-v5/last_good_bp.txt $G/` again if v5 ran since step 3, then

   ```bash
   N=/opt/devel/pipeline/gsi-v5.1/distributed-pipeline/gpu-subband-imaging/deploy/nightly
   D=2026-MM-DD      # the next date no loop has started
   CHECK_ONLY=1 G=/opt/devel/pipeline/gsi-v5.1 bash $N/night_guarded.sh $D     # optional: calibration check only
   screen -dmS daily_v5_1 bash -c "G=/opt/devel/pipeline/gsi-v5.1 bash $N/daily_guarded.sh $D 2>&1 | tee -a /opt/devel/pipeline/gsi-v5.1/daily_v5_1.log; exec bash"
   ```

   `night_guarded.sh` takes the template name from the deploy dir (`gsi-v5.1` -> `config-lst-v5.1-template`,
   `config-lst-v5.1-auto`) and logs "starting night <date> on gsi-v5.1" to `$G/night_guard_<date>.log`.

What v5.1 leaves on the GPU nodes (per user, node-local): `/tmp/gsi_zest_<uid>/gpu<n>.{sock,lock,pid,spec.json,log}`
(the persistent zest servers; the log is appended across nights and has only ZEST_SERVER lines and warnings) and
`/tmp/gsi_v3gpu_<uid>_gpu<n>.lock` (prefetch). An idle server keeps its Julia process (~2 GB RSS) and ~0.27 GB of GPU
memory until `zest_persistent_idle_s` (30 min) without a batch, or until `gsi cleanup-nodes` (the nightly runs it after
the night) stops it: `pgrep -u pipeline -af 'gpu_subband_imaging[.]v3[.]zest_server'` lists them.

Rollback to v5: stop the v5.1 loop (`screen -S daily_v5_1 -X quit`, `pgrep -af daily_guarded` empty),
`cp $G/last_good_bp.txt /opt/devel/pipeline/gsi-v5/`, and start `daily_v5` as in "Switching to v5" step 6. Leftover
zest servers exit by themselves after 30 min idle (or `pkill -u pipeline -f 'gpu_subband_imaging[.]v3[.]zest_server'`
on each GPU node; v5 does not use them). A night v5.1 stopped in the middle is redone on v5 with
`G=/opt/devel/pipeline/gsi-v5 night_guarded.sh <date>` under v5's own run label.

## Switching to the GPU AOFlagger (`config-lst-v5.1-aoflag-gpu-template`)

What changes against v5.1: the gsi code (this release: `v3.aoflag_engine`, the engine ops `aoflag_check` and
`aoflag`), the template, and the TTCalX of the shared imager venv, v0.5.0 -> v0.5.1, which adds the bit-exact GPU
AOFlagger `ttcalx_imager.aoflag_gpu` and changes nothing else. The template is the v5.1 template plus
`v3.aoflag_engine: gpu` and `v3.aoflag_gpu_pin: 'cb50580775b5'`, the `aoflag_gpu.source_sha256()` prefix of the
TTCalX v0.5.1 kernels (`tests/test_deploy_aoflag_gpu_template.py` checks the difference). Same flags as the CPU
AOFlagger; per band-hour the AOFlagger phase drops from ~43 s to ~7 s (CHANGELOG). The flag buffer and the kept
slots need ~60 GB of /dev/shm per band-hour at 48 channels while the band-hour is flagged; they are counted in the
node's RAM reservations, and `v3.aoflag_gpu_keep: auto` copies the slots to `aoflag_dir` instead when /dev/shm has
no room.

**Without the TTCalX step every band-hour silently runs the CPU flagger.** The gsi-v5 venv (shared by v5 and v5.1)
holds TTCalX v0.5.0, which has no `aoflag_gpu`. Nothing fails: at the start of each band-hour the worker asks the
engine whether it can run the GPU flagger, and each band-hour logs

```
V3_AOFLAG_GPU <band>MHz batch<n>: no flag buffer: GPU flagger unavailable: gsi v3 engine aoflag_check: FlaggerUnavailable('ttcalx_imager.aoflag_gpu: ModuleNotFoundError: ...') -> the CPU flagger runs on the slot copies
```

and flags on the CPU (same flags, v5.1's time; `v3.aoflag.stats.engine` is `cpu` and `gpu_fallback` holds the
reason in `provenance.json`). Other kernels than the pin give the same line with `do not match v3.aoflag_gpu_pin`.

Two ways to run the new template; **use the first** (a new deploy dir):

- **New deploy dir `/opt/devel/pipeline/gsi-v5.1-aoflag-gpu` (recommended).** `night_guarded.sh` takes the template
  name from the deploy dir (`gsi-v5.1-aoflag-gpu` -> `config-lst-v5.1-aoflag-gpu-template`, `config-lst-v5.1-aoflag-gpu-auto`),
  so no variable has to be remembered at each start; `gsi-v5.1` stays untouched as the rollback, as in every
  earlier switch; the logs, run labels and `last_good_bp.txt` are its own.
- **`TEMPLATE` in the existing `gsi-v5.1` deploy.** `TEMPLATE=config-lst-v5.1-aoflag-gpu-template` in the
  environment of `daily_guarded.sh` (passed on to `night_guarded.sh`). The gsi-v5.1 checkout must first be moved to
  this release: gsi-v5.1's code refuses the template (`TypeError: __init__() got an unexpected keyword argument
  'aoflag_engine'`). A loop started without `TEMPLATE` runs the v5.1 template (CPU flagger) without any warning,
  and the rollback deploy is no longer the v5.1 release.

The steps for the recommended way; run every step as `pipeline` (`sudo -iu pipeline`) on calim02, between two
nights (the GPU steps on each GPU node).

1. TTCalX v0.5.1 into the shared tree of the imager venv. The tag `v0.5.1` must be on
   https://github.com/nkosogor/TTCalX.git first, or use a bundle (absolute path) in place of the URL. The venv's
   `ttcalx_imager` is an editable install of `$T/python/ttcalx_imager` (a `.pth` to its `src`), so the checkout
   is what the engine imports; the `pip` line only refreshes the venv's package metadata (no other package changes,
   no download).

   ```bash
   T=/opt/devel/pipeline/gsi-v5/TTCalX; V=/opt/devel/pipeline/gsi-v5/venv
   git -C $T status --short                       # empty: the tree is a clean v0.5.0 (Manifest.toml is untracked)
   git -C $T describe --tags                      # v0.5.0
   git -C $T fetch https://github.com/nkosogor/TTCalX.git tag v0.5.1
   git -C $T checkout --detach v0.5.1
   $V/bin/pip install --no-deps --no-build-isolation -e "$T/python/ttcalx_imager"
   ```

   Check (any node; prints `0.5.1 cb50580775b5 <the v0.5.1 commit> False True <the module under $T>`):

   ```bash
   $V/bin/python -c "import ttcalx_imager as t; from ttcalx_imager import aoflag_gpu as a; p = a.provenance(); \
       print(t.__version__, p['source_sha256'][:12], p['git_commit'], p['git_dirty'], a.matches_pin('cb50580775b5'), p['module'])"
   ```

   The Julia part of v0.5.1 is v0.5.0's (only the version line of `Project.toml` differs), so the precompiled
   TTCalX in the shared depot stays valid: `julia --project=$T -e 'using TTCalX'` loads without "Precompiling".
   v5 and v5.1 keep working on this tree (they never import `aoflag_gpu`).
2. gsi: this release checked out as `$G/distributed-pipeline` (as "Switching to v5.1" step 1, with its tag), and
   the env script with this deploy's gsi home:

   ```bash
   G=/opt/devel/pipeline/gsi-v5.1-aoflag-gpu
   sed 's#/opt/devel/pipeline/gsi-v5/#'$G'/#; s#gsi-v5 GPU#gsi-v5.1-aoflag-gpu GPU#' \
       $G/distributed-pipeline/gpu-subband-imaging/deploy/nightly/gsi_env.sh > $G/gsi_env.sh
   grep GSI_HOME= $G/gsi_env.sh       # /opt/devel/pipeline/gsi-v5.1-aoflag-gpu/distributed-pipeline/gpu-subband-imaging
   ```
3. Template and reference table, and the check that this gsi accepts the template and that the engine's
   environment can run the GPU flagger (what each band-hour asks first; on a GPU node, prints the pin's 12 digits):

   ```bash
   cp -r $G/distributed-pipeline/gpu-subband-imaging/deploy/config-lst-v5.1-aoflag-gpu-template $G/
   cp /opt/devel/pipeline/gsi-v5.1/last_good_bp.txt $G/last_good_bp.txt
   (source $G/gsi_env.sh && python -c "from gpu_subband_imaging.config import Config, v3_params; \
       v = v3_params(Config.load('$G/config-lst-v5.1-aoflag-gpu-template').pipeline); print(v.aoflag_engine, v.aoflag_gpu_pin)")
   ssh <GPU node> "CUDA_VISIBLE_DEVICES=0 /opt/devel/pipeline/gsi-v5/venv/bin/python -c \"import sys; \
       sys.path.insert(0, '$G/distributed-pipeline/gpu-subband-imaging/src'); \
       from gpu_subband_imaging.v3 import aoflag_gpu_path as a; \
       print(a.check_flagger('', '/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua', 'cb50580775b5')['source_sha256'][:12])\""
   ```
4. The GPU AOFlagger's kernels into the deploy's CuPy cache, on each GPU node (once per GPU model), with the venv
   and this release's `warm_cupy_cache.py` (also re-checks the imager kernels: ~40 s on a warm cache; a cold
   AOFlagger cache costs one 12-30 s compile in the first band-hour of each node):

   ```bash
   ssh <GPU node> "CUPY_CACHE_DIR=/fast/pipeline/gsi_v5/cupy_cache CUDA_VISIBLE_DEVICES=0 taskset -c 0-23 nice -n 10 \
       /opt/devel/pipeline/gsi-v5/venv/bin/python $G/distributed-pipeline/gpu-subband-imaging/deploy/warm_cupy_cache.py"
   ```

   It must print `warm_cupy_cache: GPU AOFlagger kernels cb50580775b5 in /fast/pipeline/gsi_v5/cupy_cache/aoflag_gpu: ...`;
   `GPU AOFlagger skipped (...)` means the venv's TTCalX is not v0.5.1 (step 1). Run it while no pipeline runs on
   the node.
5. Confirmation run, never overlapping a nightly (a test's `cleanup-nodes` deletes the nightly's node caches): a
   copy of `$G/config-lst-v5.1-aoflag-gpu-template` with one date and LST hour v5.1 already made, its own
   `output_root`, `state_dir`, `work_root` and `run_label` (`gsi dry-run`, then `gsi run --config <copy>`). Check:
   - every worker log has `V3_AOFLAG_GPU ... kernels cb50580775b5 (ttcalx_imager 0.5.1, ...)` and a
     `V3_AOFLAG ...` stats line with `"engine": "gpu"`, and none has `the CPU flagger runs`:
     `grep -L '"engine": "gpu"' <output_root>/_logs/<date>/<run_label>/*MHz/worker-*.log` and
     `grep -l 'the CPU flagger runs' ...` both print nothing;
   - against v5.1's products of that hour: the same files and snapshot sets, the same band-hour flag fractions, the
     QA and images at the CPU-vs-CPU rerun floor.
6. Switch the nightly between two nights exactly as in "Switching to v5" step 6, with `gsi-v5.1` ->
   `gsi-v5.1-aoflag-gpu`: wait for or stop the running v5.1 loop (`screen -S daily_v5_1 -X quit`),
   `pgrep -af 'daily_guarded|run_nightly_lst|gpu_subband_imaging.cli'` empty, `cp
   /opt/devel/pipeline/gsi-v5.1/last_good_bp.txt $G/` again if v5.1 ran since step 3, then

   ```bash
   N=/opt/devel/pipeline/gsi-v5.1-aoflag-gpu/distributed-pipeline/gpu-subband-imaging/deploy/nightly
   D=2026-MM-DD      # the next date no loop has started
   CHECK_ONLY=1 G=/opt/devel/pipeline/gsi-v5.1-aoflag-gpu bash $N/night_guarded.sh $D     # optional: calibration check only
   screen -dmS daily_aofgpu bash -c "G=/opt/devel/pipeline/gsi-v5.1-aoflag-gpu bash $N/daily_guarded.sh $D 2>&1 | tee -a /opt/devel/pipeline/gsi-v5.1-aoflag-gpu/daily_aofgpu.log; exec bash"
   ```

   The loop logs "starting night <date> on gsi-v5.1-aoflag-gpu" to `$G/night_guard_<date>.log`. After the first
   night, the step 5 `grep`s on `/lustre/pipeline/snapshots_gpu_pipeline/_logs/<date>/<run label>/`.

(With `TEMPLATE` instead: step 1 as above; check out this release in `/opt/devel/pipeline/gsi-v5.1/distributed-pipeline`
(its `gsi_env.sh` stays); with `G=/opt/devel/pipeline/gsi-v5.1`, step 3's `cp -r` of the template and its checks,
steps 4 and 5; start the loop with `TEMPLATE=config-lst-v5.1-aoflag-gpu-template G=/opt/devel/pipeline/gsi-v5.1 bash
$N/daily_guarded.sh $D` (`N` in the gsi-v5.1 checkout). The CPU flagger is back with the same command without
`TEMPLATE`: this release with `aoflag_engine` unset flags and images as v5.1.)

Rollback to v5.1 (its deploy, template, gsi code and CuPy cache are unchanged): stop the loop
(`screen -S daily_aofgpu -X quit`, `pgrep -af daily_guarded` empty), `cp $G/last_good_bp.txt
/opt/devel/pipeline/gsi-v5.1/`, and start `daily_v5_1` as in "Switching to v5.1" step 5. A night stopped in the
middle is redone with `G=/opt/devel/pipeline/gsi-v5.1 night_guarded.sh <date>` under v5.1's own run label. A worker
killed mid-band-hour leaves its flag buffer `/dev/shm/gsi_aof_<pid>_<band>_b<batch>` (and possibly a
`/dev/shm/gsi3_<pid>_<ring>_<k>.fresh`); this release removes them at the next batch on the node, v5.1 does not, so
after a rollback remove `pipeline`'s whose pid no longer runs, on each GPU node:

```bash
for d in /dev/shm/gsi_aof_* /dev/shm/gsi3_*.fresh; do
    [ -O "$d" ] || continue
    p=$(basename "$d" | sed -E 's/^gsi(_aof|3)_([0-9]+)_.*/\2/'); ps -p "$p" > /dev/null || rm -rf "$d"
done
```

TTCalX v0.5.1 can stay in the shared tree; to restore v0.5.0 exactly, `git -C $T checkout --detach v0.5.0` and the
same `pip install --no-deps --no-build-isolation -e` line.

## Camera mode (gsi v6, `config-lst-v6-camera-template`; disabled by default)

Camera mode (`mode: camera`, [docs/v6_camera.md](../docs/v6_camera.md)) is not a nightly: nothing starts it
automatically, and the archive stays on hour mode. A camera run is one long-running process per band on a GPU
node, started by hand. Never on a node / GPU a nightly or another user's job is using (`nvidia-smi` first).

1. TTCalX v0.6.0 in an imager venv (the streaming flagger `ttcalx_imager.camera_flag` and
   `aoflag_gpu.flag_window_amp`). The shared gsi-v5 venv serves hour mode; for camera mode use a deploy of its own
   (`/opt/devel/pipeline/gsi-v6-camera` with its own TTCalX checkout and venv, built as in "Switching to v5"), or
   check that the venv's TTCalX is v0.6.0:

   ```bash
   V=<camera deploy>/venv
   $V/bin/python -c "import ttcalx_imager as t; from ttcalx_imager import aoflag_gpu as a, camera_flag as c; \
       print(t.__version__, a.source_sha256()[:12], c.UNIFORM.key())"
   # 0.6.0 50a2d88b1af0 120_12p60+h+P90+L.rollH.95.fp16
   ```
2. gsi `feature/gsi-v6-camera` checked out in the deploy, the template copied and edited (date, run_label,
   output_root, `imaging.gpu_python` / `hour_imaging.ttcalx_image` of the camera venv, `camera.store_dir` on the
   node's NVMe), the GPU AOFlagger kernels warmed (`warm_cupy_cache.py` with the camera venv, as "Switching to the
   GPU AOFlagger" step 4: it prints the 50a2d88b1af0 kernels).
3. One band (stream on GPU 0, products on GPU 1), e.g. in a screen, as the user that owns the output tree:

   ```bash
   source <deploy>/gsi_env.sh
   gsi camera --config <cfg copy> --band 55 --gpu 0 --products-gpu 1 --cadence realtime \
       [--manifest <inputs.txt>] --summary <output_root>/_logs/camera-55-summary.json
   ```

   The log goes to `<output_root>/_logs/<date>/<run_label>/55MHz/camera-55-<host>-gpu0-<time>.log`
   (`CAMERA_STOP` = the run stopped, with the reason). Stop gracefully with SIGTERM to the worker's PID (it finishes
   what is in flight and makes the products of complete intervals / hours), or at once with Ctrl-C.
4. Per band-hour check: `provenance.json` (`hour.mode: camera`, `hour.status: ok`, `hour.flagger.kernels`),
   `QA/<band>MHz-camera-metrics.json` (latency, GPU seconds per stage, memory high-water), `camera/I/10min`,
   `camera/I/deep`; with `camera.two_stage: true` also the archive-identical `I/deep`, `I/10min`.
