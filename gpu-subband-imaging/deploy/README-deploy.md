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
3. gsi: `release/gsi-v5` (or its tag) checked out as `$G/distributed-pipeline`, and `$G/gsi_env.sh` =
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
TTCalX change later means a new deploy with its own tree, venv and cache, as for v5.

Run every step as `pipeline` (`sudo -iu pipeline`) on calim02.

1. gsi: the tag `gsi-v5.1` (on `release/gsi-v5.1`) must be pushed to https://github.com/ovro-lwa/distributed-pipeline.git first,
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

## GPU AOFlagger (`config-lst-v5.1-aoflag-gpu-template`)

The v5.1 template plus `v3.aoflag_engine: gpu` and `v3.aoflag_gpu_pin` (the TTCalX kernels' source hash
prefix). The engine imports `ttcalx_imager.aoflag_gpu` from the imager venv, so the venv's TTCalX must be
`feature/aoflag-gpu` (v0.5.0 plus the GPU AOFlagger; the rest of TTCalX is v0.5.0 unchanged). Check before the
first night, with the venv's Python:

```
python -c "from ttcalx_imager import aoflag_gpu as a; p = a.provenance(); print(p['source_sha256'][:12], p['git_commit'])"
```

The hash must start with the template's pin. With an older TTCalX, or another hash, every band-hour logs
`V3_AOFLAG_GPU ... -> the CPU flagger runs ...` and flags on the CPU (same flags, the v5.1 time). Rollback:
the v5.1 template (`aoflag_engine` defaults to `cpu`). The flag buffer and kept slots use ~60 GB of /dev/shm per
band-hour at 48 channels while a band-hour is flagged; `auto` falls back to copies on `aoflag_dir` when
/dev/shm has no room.

