# Changelog

Earlier versions (v1-v4): the "Versions" table in [README.md](README.md).

## Unreleased: v6 camera mode (`feature/gsi-v6-camera`, on `main` after gsi-v5.2; TTCalX v0.6.0)

`mode: camera` (default `mode: hour`, unchanged): a real-time radio-camera mode, one streaming worker per band
(`gsi camera`, `workers/run_camera.sh`). Design and every difference from hour mode: [docs/v6_camera.md](docs/v6_camera.md).

- Flagging: TTCalX `ttcalx_imager.camera_flag.StreamingFlagger` in the band's engine (ops `camera_open`,
  `camera_push`, `camera_flush`, `camera_info`), the UNIFORM configuration of the camB / camB2 study for every
  band: 1-min blocks decided 2 min later, the strategy without its final timestep test on a 20-min window +
  10 one-minute bins of the past, AOFlagger's timestep rule over the trailing 359 snapshots, self-persistent cells
  (>= 90 %), the hour-so-far lane (>= 95 %; `camera.lane: full | binned | off`), float16 storage. Kernel pin
  `camera.kernels_pin` (TTCalX v0.6.0 `source_sha256` 50a2d88b1af0).
- Imaging: `image_slot {camera: true}` images a copy of the slot's flags with the final mask OR-ed in and records
  the snapshot with its input flags plus bit planes (`hourstore.camera_planes`); `hourstore.derive_record` gives
  exactly the record of the snapshot with any mask applied (`tests/test_camera_records.py`). Records go to a
  node-local GSIV file per band-hour (engine `store_open {key}` / `store_close`: several band-hours open at an
  hour boundary).
- Products: a second engine process (`camera.products_gpu`; op `camera_products`) makes each 10-min interval's
  I + V as soon as it is final (hour mode's membership and names, see below) and the 1-h images at the end of the hour,
  under `<band dir>/camera/`; `camera.two_stage` adds the whole-hour GPU AOFlagger on a /dev/shm flag buffer and
  hour mode's 10-min / 1-h products with those flags in the standard places.
- Causal QA and movie: pilot V QA with hour mode's rule over the trailing 360 values; movie vmax from the median
  frame rms of the trailing 60 frames (`camera.movie_scale: frame` = hour mode); both applied in stream order.
- Input sources (`camera/source.py`): `replay` (a manifest or the date's inputs under data_root; `realtime`, a speed
  factor or `asap`) and the `stream` interface (not implemented).
- Metrics (`camera/metrics.py`): per-snapshot marks (arrival, prepped, peeled, pushed, decided, imaged, archived),
  GPU time per stage, GPU memory high-water, per band-hour `QA/<band>MHz-camera-metrics.json` and a run summary.
- Config: `mode`, the `camera:` block (`config.CameraParams`, validated; unknown keys refused); camera mode needs
  the v3 in-memory path with `v3.aoflag: off` (checked). `gsi run` refuses a camera config.
- `Worker._post_image` takes an optional precomputed `vmax` / `v_stats` (camera); hour mode unchanged.
- Fake engine (tests): `GSI_V3_FAKE_AOFLAG` makes op `aoflag` keep the buffer's input mask.
- Deploy: `deploy/config-lst-v6-camera-template/` (the v5.1 GPU-AOFlagger template + `mode: camera` + the camera
  block; disabled by default: no nightly script uses it; `tests/test_deploy_v6_camera_template.py`).
- 10-min intervals: hour mode's rule (interval k = indices [floor(k n / 6), floor((k + 1) n / 6)) of the hour's n
  imaged snapshots, `<mid>` from those) on a predicted n (the hour so far + the frames left at the measured
  cadence); at the end of the hour any interval whose snapshots changed (missing inputs, failed snapshots, a
  partial hour) is made again and its earlier files removed (`CAMERA_INTERVAL_REDO`, provenance
  `intervals_redone`). The time-based rule gave other names than hour mode for 5 of 6 intervals at 32 MHz when
  inputs were skipped.
- GPU budget check at the first snapshot (`camera/budget.py`, with TTCalX `camera_flag.estimate_memory`):
  `camera.budget_check: refuse | warn | off` (refuse), `camera.imaging_gpu_gb` (3.5), `camera.zest_gpu_gb`
  (2.5). The stream pool must hold the flagger and snapshot imaging (`store: float32` at 61776 x 48 needs
  16.4 GB of the 14 GB pool and is refused; it ran out of memory in validation); the device and host totals
  are warnings.
- Memory metrics: each engine samples the GPU every 0.25 s and before releasing memory (`metrics.MemWatch`);
  camera replies carry `mem_peak`. The products engine's high-water was recorded as 0.5 GB / 0 (read after its
  pool was released); `products_*_GB` now hold its peak. `store_underflow` joins the flagger counts.
- Hour-relative QA for the hour-end products (QA round): the 1-h images, the two-stage
  products and the final 10-min set leave out hour mode's QA rejections (`camera/qa.hour_reject`, i.e.
  `hour_lst.qa_reject` on the complete hour's pilot V values) instead of the causal ones; a 10-min interval made
  early whose exclusions differ under them is made again at the end of the hour (`CAMERA_INTERVAL_REDO`,
  provenance / run summary / log `intervals_redone_qa`; `schedule.HourBook(causal_qa, hour_qa)`, `Interval.exclude`).
  Snapshots, movie and the real-time QA rows stay causal. QA files: `flagged` and `pilot_qa_rejected.txt` are
  hour mode's decision, `camera_qa.jsonl` gains `rejected_hour`,
  provenance `hour.qa.rule: hour` with `rejected_causal`, `causal_only`, `hour_only`. No extra memory (every
  imaged snapshot is already in the store; exclusions apply at product time); ~12-18 s of products time per
  interval made again. GPU validation: the causal lists gave 3 vs 9 (82 MHz) and 32 vs 19 (41 MHz) rejections and
  1-h products 4-16 % of the noise apart (V up to 28 %).
- GPU memory margin (QA round, with TTCalX's memory defaults): the budget estimate
  covers the measured high-waters (pool 13.5-13.6 GB at 73 / 82 MHz against an estimate of 12.8; device 16.04-16.18
  of 16.89 GB). Pool = flagger state + kept window work + max(the larger flagger step + 70 % of the imaging peak,
  the imaging peak) + 0.2 GB (the imager keeps its plans and tables cached through the lane step; the imaging
  peak is the zenith path's, 0.37 GB + 629 B per pixel = 6.5 GB at 3122 px, not 3.5); device = the pool LIMIT
  (CuPy caches up to it) + 0.51 GB context + 0.25 GB cuFINUFFT outside the pool + zest, with 0.5 GB to spare.
  New defaults: `camera.row_batch` 1024 (new) and `lane_mem_gb` 1.0 (lane step 3.62 -> 1.81 GB; masks unchanged),
  `engine_pool_gb` 13.0 (need 12.4 GB at 3122 px; device worst case 16.26 GB, 0.63 GB free),
  `imaging_gpu_gb` 0 = from the image size. Engines report `pool_used_GB`; metrics `stream_pool_used_GB`,
  `products_pool_used_GB`. Docs section 7.
- Tests (no GPU): `test_camera_config.py`, `test_camera_units.py`, `test_camera_records.py`, `test_camera_worker.py`
  (the worker end to end with the fake engine over two LST hours, two-stage, a failed peel). GPU validation:
  docs/v6_camera.md section 12.
- Robustness and two-stage (robustness round, with TTCalX's failure-safe flagger; docs
  sections 5 and 11):
  - a fatal stop (stream engine death, timeout, fatal error, failed source) fails the snapshots in flight and
    leaves every hour not ended incomplete: no products from part of an hour under hour mode's names, early
    intervals moved to `camera/incomplete/`, record file kept, provenance `status: incomplete`;
  - imaging: every exit releases the slot and puts or skips the snapshot's index (an exception before the request,
    e.g. ENOSPC, stalled the archive order for good); a failed image is made once more, the engine keeps the mask
    until the image is done and frees given-up ones (`camera_drop`);
  - the hour end: each step in its own try, the bookkeeping in a finally;
  - the products engine restarts (stateless; `PRODUCTS_MAX_RESTARTS` 3 in a row) and makes a failed request once
    more after a death, a timeout or a GPU out of memory;
  - `camera_push`: inputs the flagger cannot take are refused untouched and skipped; a GPU out of memory in the
    flagger is retried once (TTCalX's failure-safe push); `MAX_PUSH_ERRORS` in a row stop the run;
  - late and duplicate inputs are dropped; a band-hour that begins sweeps the earlier run's record file (refused
    while a live process writes it) and camera images (`camera/superseded/`);
  - `run_camera.sh` and `gsi camera` exec the worker (SIGTERM is its graceful stop), the log's tee ignores
    signals; two-stage flag buffers are removed at teardown and after a crash (`cleanup_stale`);
  - both engines on one GPU are refused unless `camera.allow_shared_gpu: true`; `CameraRun` takes
    `camera.products_gpu` from the config;
  - `snapshot_qa_<band>MHz.csv` and `pilot_qa_rejected.txt` are in hour mode's format again (no `flagged_causal`
    column, hour mode's header line); the causal decision is in the camera-only `camera_qa.jsonl`;
  - interval remakes are renamed into place before the earlier files go; hour mode's `run_<key>.json` and engine
    info have no camera keys again;
  - two-stage: steps of one products request each on a priority queue (real-time products first; they waited for
    all of two-stage, ~5 min at 82 MHz); QA with hour mode's statistic on the snapshots with the whole-hour flags
    (`camera.two_stage_qa: exact`, engine op `camera_vqa`, `QA/two_stage_qa_<band>MHz.csv`; `camera` = the
    camera snapshots' as before); provenance lists the rejected stems of each rule (`hour.qa.rejected_stems`,
    `rejected_causal_stems`, `hour.two_stage.qa`).
- Final round (docs sections 5 and 12):
  - two-stage QA files: with `two_stage_qa: exact` the two-stage decision and values (rms and, new, the pilot V
    peak: engine `camera_vqa` -> TTCalX `hour.snapshot_v_stats`) replace the camera's in
    `QA/snapshot_qa_<band>MHz.csv`, `pilot_qa_rejected.txt` and the plot, written by `hour_lst.write_qa` (hour
    mode's files, byte for byte, for the same values), since the archive products in `I/` and `V/` leave out
    those snapshots; `camera_qa.jsonl` and provenance keep the camera's decisions (`hour.qa.files_decision`);
    `QA/two_stage_qa_<band>MHz.csv` is gone;
  - the hour end and two-stage are chains of products-queue tasks (`StepChain`): the camera's 1-h products one
    request per image product (an I image with its V, `products.product_groups`), the movie, then two-stage's
    AOFlagger, QA chunks, decision, each of hour mode's six 10-min intervals and each 1-h product. A real-time
    request waits for one step at most (before: the camera's whole 1-h request, ~4 min at 82 MHz, or a
    two-stage products request, ~2.5 min); the waits are logged (`phase=wait-interval-<k>`) and kept in the hour
    metrics (`products_wait_s`) and the run summary (`products_wait_max_s`);
  - the camera worker logs `CAMERA_MEASURES` when casacore would find no measures tables (`casarc.py`;
    `measures_directory` in the run summary). The remaining two-stage-vs-hour-mode difference of the earlier
    validation (1-h up to 0.04 of the noise) came from replays without `CASARCFILES`; with it two-stage equals
    hour mode at the rerun floor (docs section 12);
  - `camera.two_stage` stays off by default (code and template); docs section 1 says how to turn it on, what it
    costs (~6-7 GPU-min per band-hour at 82 MHz, ~19 GB `/dev/shm`) and what it gives.
- Bad antennas: the camera worker looks up each LST hour's list once through v5.2's `flag.lookup_badants` with
  `env.badants_python` (default `<env.dev_env>/bin/python`; the template sets the deployment python), so a
  failed or empty lookup is a warning and the hour goes on; where the list came from (`cal.badants` or the
  lookup's details) is in provenance `v3.bad_antennas`.

## v5.2 (`release/gsi-v5.2`, 2026-12-03; on `gsi-v5.1` d9097cf; TTCalX v0.5.1)

v5.1 plus the GPU AOFlagger (opt-in, `deploy/config-lst-v5.1-aoflag-gpu-template`) and the bad-antenna lookup
fix (`env.badants_python`; the v5, v5.1 and v5.1-aoflag-gpu templates set the deployment python). With
neither `v3.aoflag_engine: gpu` nor `env.badants_python` set, a v5.1 config runs as v5.1, except that a failed
or empty bad-antenna lookup is now logged as a warning, runs with a writable HOME and times out after 120 s.

### GPU AOFlagger (`feature/gsi-aoflag-gpu`, on `gsi-v5.1` d9097cf)

`v3.aoflag: hour` (AOFlagger after peeling on the band-hour) on the GPU. Off by default (`v3.aoflag_engine: cpu`
in code); [deploy/config-lst-v5.1-aoflag-gpu-template](deploy/config-lst-v5.1-aoflag-gpu-template) is the v5.1
template plus `v3.aoflag_engine: gpu` and the kernel pin (`tests/test_deploy_aoflag_gpu_template.py`).

| option | default | template | what it does |
|---|---|---|---|
| `v3.aoflag_engine` | `cpu` | `gpu` | pass 1 moves each peeled slot out of the ring (no copy) and fills a /dev/shm flag buffer (\|V\| of the 4 correlations + the OR of their flags, 17 B per sample) in background threads; the band's engine runs TTCalX `aoflag_gpu.flag_hour_amp` (bit-exact AOFlagger 3.2.1) on it; pass 2 ORs the mask into each slot as it is imaged. No flagging process, no slot round trip through disk. |
| `v3.aoflag_gpu_module` | `""` | `""` | `""` = the imager environment's `ttcalx_imager.aoflag_gpu`; a path = that file |
| `v3.aoflag_gpu_pin` | `""` | `cb50580775b5` | refuse other kernels (prefix of `source_sha256()` or of a clean TTCalX commit) |
| `v3.aoflag_gpu_keep` | `auto` | `auto` | `shm`: slots moved to /dev/shm; `disk`: copied to `aoflag_dir`; `auto`: shm when it has room after the other gsi processes' reservations and `ram_reserve_gb` |
| `v3.aoflag_gpu_fill_threads` | 2 | 2 | background buffer-fill threads (keep shm) |
| `v3.aoflag_gpu_mem_gb` | 6 | 6 | the kernels' GPU work memory |

- Same flags as the CPU flagger: 0 differing of 4,270,430,208 flags (all rows, all 4 correlations, with injected single-correlation flags and NaNs) on the 73 MHz LST 06h band-hour of 2026-12-02, CPU aoflag_hour vs pass 1 + engine op aoflag + pass 2; identical band-hour flag fractions in every CPU / GPU pair (73 MHz LST 06h and 09h, 55 MHz LST 03h).
- Products (CPU vs GPU engine, same inputs): 73 MHz LST 06h (two pairs) and LST 09h: the same 781 files, the same snapshot sets, the same QA rejections; image differences equal to the CPU-vs-CPU rerun floor (inside the horizon: deep worst 0.04-0.09 rms, 10-min worst 2.05 rms on the same image in CPU vs CPU and CPU vs GPU).
- Time per band-hour: 73 MHz LST 06h, two pairs on lwacalim05 (work_root and aoflag copies in /dev/shm): wall CPU 855 / 888 s, GPU 828 / 817 s (-48 s, -5.5 %); AOFlagger phase 43.9 / 42.8 s -> 6.7 / 6.8 s (4.0 s of flagging); pass-2 slot loads 31-33 s -> 10 s; pass-1 saves 37 s -> 7 s (background); 55 MHz LST 03h: AOFlagger phase 41-44 s (CPU), 17.6-18.3 s (first GPU kernels) -> 6.0 s. A cold kernel cache adds one 12-30 s compile (deploy/warm_cupy_cache.py prevents it).
- Robustness: any GPU problem (no room, failed fill, kernels without `flag_hour_amp`, other strategy, pin
  mismatch, engine error) logs `V3_AOFLAG_GPU ... -> the CPU flagger runs` with the reason, flags on the CPU
  (same flags) and records `v3.aoflag.stats.gpu_fallback`; the kernels' provenance is in `provenance.json`
  (`v3.aoflag.stats.kernels`). The buffer and kept slots are reserved in the node's RAM reservations
  (`memory.reserve_extra`); `cleanup_stale` removes those of dead workers; `SlotRing.detach` leaves the ring
  unchanged when /dev/shm is full.
- Checked before the buffer: at the first peeled slot the worker asks the engine (op `aoflag_check`,
  `aoflag_gpu_path.check_flagger`: CuPy and a device, the module, its kernel source, strategy and pin; no GPU work,
  ~1 s). An environment that cannot run the GPU flagger (e.g. a venv with TTCalX v0.5.0) falls back with
  `V3_AOFLAG_GPU ... no flag buffer: GPU flagger unavailable: ... FlaggerUnavailable(...) -> the CPU flagger runs`
  before any /dev/shm is reserved or filled (before: after the peel loop, with the ~60 GB buffer filled). When it
  can, the kernels (source hash, ttcalx_imager version, commit, module) are logged once per band-hour.
- `v3.aoflag.stats.engine` is `cpu` for the CPU flagger too (v3.aoflag_engine cpu, and the GPU engine's fallback).
- RAM reservations (`memory.reserved_by_others`, also at batch start in `plan_store`): looked up by the pid and uid
  of each process in /proc instead of listing /dev/shm, which held 6.6 million `__KMP_REGISTERED_LIB_*` files of
  other programs on lwacalim06 (8.7-12.4 s per buffer setup inside the peel loop; now 0.02 s). Same file names and
  contents: reservations of older gsi versions are still counted; without a usable /proc the directory is listed.
- `slots.cleanup_stale` also removes the `<slot>.fresh` file a worker killed inside `SlotRing.detach` leaves.
- Deploy: [deploy/README-deploy.md](deploy/README-deploy.md) "Switching to the GPU AOFlagger": TTCalX v0.5.1 into
  the shared gsi-v5 imager venv (check command; without it every band-hour runs the CPU flagger), a new deploy dir
  `gsi-v5.1-aoflag-gpu` (recommended) or `TEMPLATE=` in gsi-v5.1, the kernel cache warm-up, the confirmation run and
  the rollback. The template header names TTCalX v0.5.1 as the release of the pin.

### Bad-antenna lookup interpreter (`fix/badants-deployment-python`, on `gsi-v5` e3bf59a)

By 2026-12-02 the development env's etcd3 client failed (`ConnectionFailedError: etcd connection failed`), so
the anthealth lookup through `<env.dev_env>/bin/python` gave no list: a batch that looked it up ran with no bad
antennas flagged and nothing said so, and `etcd_ok.sh` held the nightly. The deployment env answers.

| change | default | v5, v5.1 and v5.1-aoflag-gpu templates |
|---|---|---|
| `env.badants_python`: the interpreter for the MNC anthealth lookup (the workers' per-batch lookup and the nightly's pinned list, `run_nightly_lst.py`) | `""` = `<env.dev_env>/bin/python` (as before) | `/opt/devel/pipeline/envs/deployment/bin/python` |
| `deploy/nightly/etcd_ok.sh [python]`: the nightly gate's interpreter, the argument, else `GSI_BADANTS_PYTHON` | the deployment env (was the development env) | |

Always on:

- The lookup runs with HOME, XDG_CACHE_HOME and XDG_CONFIG_HOME in `$GSI_BADANTS_HOME`, default
  `<tmp>/gsi-badants-<user>` (astropy writes `~/.astropy`; a full home made the lookup fail), and each attempt
  times out after 120 s (the worker's lookup had no timeout).
- A failed lookup, or one that answers with no bad antennas, is a `WARNING:` line in the worker log (with the
  tail of the interpreter's output); the batch goes on without bad antennas, as before. A successful lookup
  logs the list and the anthealth record it came from.
- v3 `hour_source: memory`: provenance.json `v3.bad_antennas` records where the batch's list came from
  (`config cal.badants`, or the lookup's interpreter, record MJD, count, error).
- `pipeline.env.dev_env` is unchanged: AOFlagger's Python bindings (`v3.aoflag_python`) and fpack still use it.

## v5.1 (`release/gsi-v5.1`, 2026-11-25; on `gsi-v5` e3bf59a; TTCalX v0.5.0 unchanged)

Per-batch overheads: Julia JIT, prep CPU, feed starvation of the first peel pass, the idle GPU during the hour
stage. Every option is off by default: a v5 config runs as v5. The v5.1 nightly template
([deploy/config-lst-v5.1-template](deploy/config-lst-v5.1-template), the v5 template plus exactly these keys,
checked by `tests/test_deploy_v5_1_template.py`) turns them on.

| option | default | v5.1 template | what it does |
|---|---|---|---|
| `v3.prep_block_rows` | 0 (whole arrays) | 2048 | the prep processes calibrate and average 2048 rows at a time (cache-sized passes) instead of the whole snapshot. Every value comes from the same per-row operations, so the slot is bitwise the same (`test_blocked_cal_average_is_bitwise_the_whole_array_prep`, also with `prep_gain_cache`). Prep 3.2 -> 2.0 s per snapshot. |
| `v3.zest_persistent` (+ `zest_persistent_idle_s` 1800) | false | true | one zest daemon per GPU that outlives the batch (`v3/zest_server.py`: a small server per GPU and node, its own session, UNIX socket in `/tmp/gsi_zest_<uid>/`). A batch attaches at its start (per-GPU flock) and detaches at the end of its snapshot loop (aoflag=hour: after pass 1) with `RELEASE`, which frees the daemon's workspace, slot buffers and warm-start gains and keeps only the CUDA context (~0.27 GB of GPU memory, also through the hour stage; destroying the context crashes the next TTCalX v0.5.0 peel). Only the first batch on a GPU pays the JIT: the first peel of a batch 45 s -> 0.4 s. A server is reused only with the same key (daemon command, ZEST_* / JULIA_* / CUDA_* environment, size + mtime of the daemon script, sky and RFI models, TTCalX sources, `zest_server.py` and `stages/peel.py`), else replaced. A second batch on the same GPU, or a server that cannot start, gets a private daemon (v5 behaviour); a server lost mid-batch fails the snapshot in flight and the rest of the batch peels with a private daemon. Idle servers exit after `zest_persistent_idle_s`; `gsi cleanup-nodes` stops them. Needs `peel_io: shm` and `cluster.yaml zest_recycle_files: 0` (checked at load). |
| `v3.aoflag_async_io` (+ `aoflag_load_threads` 2) | false | true | `aoflag: hour` only (checked at load): pass 1 writes the peeled slot copies in a background thread (the next peel does not wait; at most one more copy queued, each holds its ring slot until written; a failed copy aborts the batch as before) and pass 2 reads them back in 2 threads ahead of the engine, handed on in order. The same bytes. |
| `v3.prefetch` | false | true | streaming LST runs with `hour_source: memory` (needs it; a no-op warning otherwise): a batch writes `<state_dir>/prefetch/<run_key>/<band>MHz_b<batch>.hour` when its hour stage starts, and the orchestrator gives its slot the next batch at once (never a third). Every batch takes a per-GPU flock (`/tmp/gsi_v3gpu_<uid>_gpu<n>.lock`); the prefetched one does its setup (store plan, calibration tables, bad antennas) and stages + preps its first `lookahead` + 1 snapshots into its ring (the snapshot loop's first top-up: same calls, same slots) while the GPU is busy, and starts the zest daemon, the engine and the peels when the previous batch has exited. No early staging for a retry that already has FITS (its work list needs the store) or when MemAvailable is below `ram_reserve_gb` + the prep processes + ring + raw MSes (`V3_PREFETCH_TIGHT`). A prefetched batch is dispatched with 2 x `batch_timeout_seconds` and restarts its budget when it gets the GPU, so the previous batch's hour stage is not taken from its own budget. |
| `v3.lookahead` | 8 | 16 | snapshots staged + prepped ahead of the peel |
| `cluster.yaml max_feeders` | 8 (v5 template) | 16 | feeder threads (Lustre read + untar) per batch; with lookahead 16 pass 1 is no longer feed-bound (~200 -> 126-157 s per band-hour). Watch the Lustre read load. |
| `fpack_deterministic` | false | false | `fpack -qt 4 -v` instead of `fpack -v` for the snapshot FITS: the same quantization (level 4, SUBTRACTIVE_DITHER_1) with the dither seed from the first tile's checksum instead of the clock, so the same image gives the same compressed pixels (two v5 runs of the same data differ in every .fz by the dither). Off in the template: turning it on changes the archived snapshot pixels at the dither level. |

Measured (2026-10-24 test input, LST 04h + 05h, 23-82 MHz, 5 nodes x 2 GPUs, the template settings; results in
`/lustre/pipeline/snapshots_gpu_pipeline/_test_v5/results`):

- Wall: 1050 s and 1141 s with everything on (two runs), against 1265 / 1276 s for v5 (v5g, v5f) and
  1130-1272 s with everything but `prefetch`; GPU slot time 9790 vs 10500 s and peel GPU time -28 % without
  `prefetch`, pass 1 -23 %. `prefetch` alone: -31 / -32 s per band-hour after the first one on a GPU.
- Identity: peel lines identical to v5 (4247 / 4247 `PEEL_*` lines), flags and QA decisions identical in every
  band-hour (24 / 24), images within the rerun spread (deep median 0.0012 sigma between the two prefetch runs, as
  v5f vs v5; snapshot I / V within the floor). Two v5 runs of the same data are not bitwise equal either:
  fpack's clock dither seed (see `fpack_deterministic`) and a 1e-8 m UVW jitter (casacore measures cache).
- No `zest_persistent` history effect: a reused daemon gives the same peel lines as a fresh one.

Review fixes before the release (`git log e3bf59a..release/gsi-v5.1`): a stale hour marker of an earlier attempt
is removed at dispatch (it could prefetch onto a slot whose batch had only just started); a prefetched batch's wait
for the GPU no longer counts against its budget and timeout; the zest server key covers the files ZEST_* settings
name (an RFI model rewritten in place is not served by a daemon that loaded the old one), `workers/zest_smooth.jl` and
TTCalX's Project / Manifest; a killed server's daemon is waited for (30 s, as ZestDaemon) before the slot is
released; the budget kill reaches the private daemon that replaced a lost server also after its restarts; the
aoflag pass-2 loaders are capped below the ring size (`aoflag_load_threads` >= the ring could hang); a prefetch
that cannot make its ring before the GPU (tmpfs full) stages nothing early instead of failing.

Known limits: the servers are per user and GPU, not per run. `gsi cleanup-nodes` of one run stops the servers a
concurrent run of the same user is attached to (that batch's snapshot in flight fails, the rest peel with a
private daemon), and two concurrent runs with different settings replace each other's server (JIT again). Never
overlap test runs with the nightly (as before: a test's cleanup-nodes also deletes the nightly's caches).

Deploy: `deploy/README-deploy.md`, "Switching to v5.1" (a new `/opt/devel/pipeline/gsi-v5.1` next to gsi-v5,
sharing gsi-v5's TTCalX tree, venv and CuPy cache). Tests: `tests/test_v3_overheads.py`,
`tests/test_v3_prefetch.py`, `tests/test_fpack_deterministic.py`, `tests/test_deploy_v5_1_template.py`.

## v5 (`release/gsi-v5`, 2026-11-24; TTCalX v0.5.0)

Every new switch is off by default: a v4 config runs as v4. The v5 nightly template
([deploy/config-lst-v5-template](deploy/config-lst-v5-template), a diff against the deployed gsi-v4 template)
turns them on.

| switch | default | v5 template | what it does |
|---|---|---|---|
| `peel.peel_fast` | false | true | TTCalX `zest_sky_rfi!(...; peel_fast=true)`: the zest daemon keeps the visibilities in ComplexF32 and runs the fast peel, ~2.6x faster per snapshot (0.38x the peel time); another rounding of the v4 peel (float32 level at 55 / 82 MHz, ~1e-3 relative at 23 MHz where an RFI guard decision occasionally flips). Needs the v4 peel keys (`engine: sky_rfi`, `precision: mixed`, `workspace`, `fast_kernels`, `solver: rk4`, `maxiter` <= 63, `rfi_mode: after`, no warm start / smoothing / restore / phase prior), checked at config load. |
| `imaging.gpu_env: {TTCALX_V5: "1"}` | unset | set | the v3 engine's `use_fast_settings()` adds the imager's v5 set (`ttcalx_imager.v5_env()`): zenith-frame snapshot gridding (`TTCALX_SNAP_ZEN`, ~2.2-2.5x faster snapshots at 55-82 MHz) and the hour-stage switches (`HOUR_V5_ENV`, ~1.14-1.40x faster hour stage). The engine hands the imager the stored UVW (`small["uvw_stored"]`) that the zenith path needs; pinned H2D (`TTCALX_PINNED_H2D`) stays opt-in. |
| `v3.aoflag_procs` | 10 | 16 | more AOFlagger processes per band-hour (with the skip below: 1.65-2.1x faster flagging). |
| `v3.retry_on_checkpoint_node` | false | true | with `hour_source: memory`, `checkpoint: local`, `archive: none`: a band-hour's first retry waits for the node holding its local checkpoint; not for a node that does not answer (`node_free_cores` None) or left the cluster, and at most `v3.retry_pin_max_wait_s` from the first slot elsewhere it was kept from. Later retries go anywhere. Set without those three settings it logs a warning and does nothing. |
| `v3.retry_pin_max_wait_s` | 1800 | 1800 | the pin timeout above (a node that keeps failing the free-core check no longer holds the band-hour, nor the night with `nightly_wait_all`). |
| `max_retries` | 1 | 2 | (v4 template: 1) the first retry is the pinned one, the second goes anywhere, so a node-caused failure does not lose the band-hour. A band-hour can now take up to 3 x `batch_timeout_seconds`; with `v3.max_input_failures` 0 (= `max_retries` + 1) an input is given up after failing in 3 attempts (was 2), i.e. still in the last attempt. |
| `dispatch_band_order` | `[]` | slowest first | band order inside each LST hour in streaming dispatch; a list of distinct configured bands (checked at load); not in the run metadata while empty. |

Always on (no switch; same results):

- `v3.aoflag: hour` skips the strategy run on fully flagged baselines (flags bitwise identical, 1.15x).
- `_plan_shm` counts min(lookahead + 1, max_feeders) raw MSes in tmpfs (was lookahead), so tmpfs untar is not
  turned off when it fits. No effect at the production settings (lookahead 8, max_feeders 8: min(9, 8) = 8, as
  before); it only matters after the memory guard has lowered the lookahead.
- The v3 engine drops the zenith gridder's tables at a band change, and with the CuPy pools before its
  out-of-memory retry (`GpuBackend.free`).
- Router audit (v5 imaging): each snapshot's zenith-router decision (`K_h`, `K_z`, `routed`, `used`, `zen_far`,
  `zen_bad_R`, `zen_oom`; TTCalX `info["zen_router"]`) is in the engine's image reply and in the pilot QA row
  (`QA/.snapshot_stats/*.jsonl`, key `zen`); one INFO line per batch counts them ("zenith router: N snapshot(s),
  Z zenith path, P production path (F fallback: ...)"). Rows and replies of snapshots without the router (v5
  imaging off, an older imager) are unchanged.
- `deploy/warm_cupy_cache.py` (`setup_node.sh` with `GSI_WARM_CUPY=1`): pre-warms a node's CuPy kernel cache on
  synthetic data, so the first snapshot of a batch does not compile ~220 kernels (~36 s in the v5 e2e).

Not in v5 (next release): two batches per GPU (`lanes_per_gpu`, `v3.gpu_share`, `v3/gpu_arbiter.py`).

Tests: `tests/test_v3_dispatch_order.py`, `tests/test_deploy_v5_template.py`, the `peel_fast` cases in
`tests/test_peel_params.py` / `tests/test_v3_daemon_julia.py`, the engine `uvw_stored` / `zen_summary` / `free` cases in
`tests/test_v3_engine.py`, the router QA rows in `tests/test_v3_batch.py`. `test_hour_op_sets_the_cache_reserve_and_reports_the_fallback` (failing on main since
b93d4e5) fixed on the test side.

TTCalX: deploy the tag `v0.5.0` (branch `release/v0.5.0`, reviewed at 83f56b7, final f363db6 = 83f56b7 + the zenith
router's SVD prefetch fix and `zen_router` info; to be pushed and tagged on GitHub
first), see `deploy/README-deploy.md`, "Switching to v5", which also has the nightly switch
(`deploy/nightly/`: the gsi-v4 `daily_guarded` / `night_guarded` drivers with the deploy dir as a variable) and
the rollback.
