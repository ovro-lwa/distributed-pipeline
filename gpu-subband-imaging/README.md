# GPU Subband Imaging

Distributed OVRO-LWA snapshot imaging across a small GPU cluster. One control
process schedules subband batches over SSH and records progress in SQLite, so
interrupted runs resume. Per snapshot: stage, flag + calibrate + average, GPU
peeling (TTCalX), GPU CLEAN imaging (TTCalX `ttcalx_imager`), compressed FITS;
per band and LST hour: 1-h and 10-min images, QA and a movie.

## Versions

| | tag | what it is |
|---|---|---|
| **v1** | `gsi-v1` (= `gsi-production-2026-10-25`) | First GPU pipeline (until 2026-10-25): GPU peeling, WSClean dirty I+V snapshots by date, hourly movies. |
| **v2** | `gsi-v2` (13405ce; TTCalX `gsi-v2` = 748884a) | Production since 2026-10-26: LST-hour layout as the main pipeline, CLEAN snapshots on the GPU imager, GPU 1-h / 10-min images, QA guards, nightly LST runs. Each snapshot goes through disk several times; the hour job re-reads all kept MSes. |
| **v3** | opt-in (`v3:` config; TTCalX `v0.3.0`) | One band-hour in one process, data kept in RAM: numpy prep instead of CASA, peel and imaging through shared memory, hour images made from memory. Same images as v2, ~2.5x faster per band-hour. |
| **v4** | v3 + TTCalX `v0.4.0` + the v4 keys below | The v3 path with the imager speed switches (TTCalX `FAST_ENV`), peel slot I/O on the GPU, cached prep gains and the peel-solution merge during the hour stage. Same images as v3 (deep 1-h products within 0.005 sigma), ~1.7x faster per band-hour from averaged data, ~1.4x from raw nightly data. |
| **v5** | branch `release/gsi-v5` + TTCalX `v0.5.0` (`release/v0.5.0` @f363db6) + the v5 keys below | v4 with the TTCalX fast peel (`peel.peel_fast`), the imager's v5 set (`imaging.gpu_env: {TTCALX_V5: "1"}`: zenith-frame snapshot gridding, hour-stage switches), AOFlagger skipping fully flagged baselines (same flags), `v3.aoflag_procs` 16 and two scheduling switches. Peel ~2.6x faster (0.38x the time; another rounding of v4's), snapshot imaging ~2.2-2.5x faster at 55-82 MHz, hour stage ~1.14-1.40x faster (0 fails vs production at the rerun floor); the end-to-end v5 vs v4 night comparison is still to be done (`CHANGELOG.md`). |
| **v5.1** | branch `release/gsi-v5.1` (on `gsi-v5`) + TTCalX `v0.5.0` (unchanged) + the v5.1 keys below | v5 with fewer per-batch overheads, all opt-in (`deploy/config-lst-v5.1-template` turns them on): prep in row blocks (`v3.prep_block_rows`, bitwise the same), one zest daemon per GPU across batches (`v3.zest_persistent`, no Julia JIT per batch), overlapped aoflag slot copies (`v3.aoflag_async_io`), the next batch staged and prepped during the hour stage (`v3.prefetch`), `lookahead` / `max_feeders` 16; optional deterministic fpack dither (`fpack_deterministic`, off). Same peel lines, flags and QA as v5, images within the rerun spread; 1.11-1.21x faster wall on the 10-24 04h+05h test (1050 / 1141 s vs ~1270 s). |
| **v5.2** | branch `release/gsi-v5.2` (on `gsi-v5.1`) + TTCalX `v0.5.1` | v5.1 with the band-hour AOFlagger on the GPU (`v3.aoflag_engine: gpu`, opt-in via `deploy/config-lst-v5.1-aoflag-gpu-template`; bit-exact flags, ~5 % faster per band-hour at 73 MHz) and the bad-antenna lookup through a configurable interpreter (`env.badants_python`, the deployment env in the templates; the development env's etcd3 client no longer connects), with a writable HOME, a timeout, a WARNING when it fails or is empty, and the list's source in provenance. |

With no `v3:` block and no new `peel:` options the code runs as v2
(`docs/default_path_vs_13405ce.md`). Roll back: `git checkout gsi-v2` here and in TTCalX.

## Requirements

Python 3.8+ with `python-casacore`, CASA tasks, NumPy, Astropy and PyYAML; Julia, CUDA and
TTCalX; CFITSIO `fpack` and FFmpeg (WSClean and AOFlagger only for the v1 paths); passwordless
SSH from the control host to the workers; shared input, calibration, state and output paths.

```bash
python -m pip install -e .
export GSI_WORKER_SH="$PWD/workers/run_worker.sh"
```

## Configure and run

```bash
cp -R examples/config config-local     # cluster.yaml (nodes, GPUs, scratch), subbands.yaml (image
                                       # geometry), pipeline.yaml (date, inputs, calibration, peel, imaging)
gsi dry-run --config "$PWD/config-local"
gsi run     --config "$PWD/config-local"     # also: gsi status / resume / hour-image / cleanup-nodes
```

Lustre writes are only allowed under `/lustre/pipeline/snapshots_gpu_pipeline` unless
`GSI_ALLOWED_LUSTRE_WRITE_ROOT` (`:`-separated) says otherwise. `GSI_TASKSET_CPUS`, `GSI_NICE`
and `GSI_IONICE` (e.g. `0-23`, `10`, `-c2 -n7`) pin and deprioritise the workers. Every run
writes `<output_root>/_metadata/<date>/run_*.json` (code revisions, frozen configuration,
calibration, parameters, ledger summary) and a `provenance.json` per band-hour.

## Options (`pipeline.yaml`)

Defaults keep the original v1 behaviour; the v2 production values are listed at the end of
`examples/config/pipeline.yaml`.

| option | default | what it does |
|---|---|---|
| `peel.solver`, `model`, `uvw` | `damped`, `kernels`, `ms` | `rk4`, `exact`, `geometric`: CPU TTCal's solver, sky model and precessed baselines |
| `peel.maxiter`, `tolerance`, `minuvw`, `peeliter` | 30, 1e-2, 10, 3 | CPU TTCal: 5, 1e-4, 5, 3 |
| `peel.min_source_elevation_deg`, `require_convergence`, `max_gain_amplitude` | 15, true, 100 | sources below the limit stay in; bad solutions are not subtracted |
| `peel.flag_model`, `resubtract`, `residual_guard`, `flag_zero` | false | flagged data out of both sides of the solve; keep the last good solution; keep an update only if it lowers the residual; flag all-zero samples |
| `peel.rfi`, `cal.rfi_sources`, `peel.rfi_mode` | false, –, `after` | zest the near-field RFI emitters after the sky (`joint`: with it). The main pipeline does this on every band; `peel_overrides` sets options per band |
| `peel.reg_max_offset_deg` (+ `reg_taper_deg`, `reg_lambda`) | 0 (off) | Tukey phase prior on the gains |
| `peel.device` | `gpu` | `cpu`: TTCalX on CPU threads |
| `fix_uvw` | `centroid` | recompute J2000 UVW (raw MSes store (u, v) rotated by ~0.34°, which rotates the images); `time` = as chgcentre; `off` = stored UVW |
| `prep` | `casa` | `numpy`: flags + bandpass + XY in one casacore pass (`stages/fastcal.py`), ~2x faster |
| `imaging.imager`, `imaging.mode` | `wsclean`, `dirty` | `ttcalx`, `clean`: GPU CLEAN I (orca `SNAPSHOT_CLEAN_I_PARAMS`) + dirty V |
| `keep_ms_root`, `keep_ms_local` | off | keep the peeled MSes (Lustre, or node-local with fallback) for the hour images |
| `hour_imaging.*` | – | `ttcalx-image hour` products (orca names), QA, `delete_kept_ms` |
| `stream_hour_images`, `wideband_per_hour` | false | start each band-hour's hour job as soon as its snapshots are done; wideband summary per LST hour |
| `chanbin` | 4 | `1`: inputs already averaged (night-time `*_averaged.ms`), no averaging; needs `do_aoflag: false` |
| `cal.badants` | live anthealth | fixed bad-antenna list: CSV, `{band: CSV}` or `{"<LST>h/<band>": CSV}` (re-runs) |
| `env.badants_python` | `<env.dev_env>/bin/python` | the Python (with `mnc`, `lwa_antpos`) for the live anthealth lookup; it runs with HOME in `$GSI_BADANTS_HOME` (default `<tmp>/gsi-badants-<user>`). A failed or empty lookup is a WARNING in the worker log, the batch goes on without bad antennas; provenance `v3.bad_antennas` says where the list came from |
| `peel.save_solutions` | off | `sky`, `sky,rfi`: save the final gains; one NPZ per band-hour and pass in `<band dir>/peeling_solutions/` |
| `hour_imaging.qa_exclude` | true | `false`: keep the V-QA-rejected snapshots in the hour products (QA files still written) |
| `description` | – | free text for `provenance.json` |

The zest daemon logs every solve decision and `ZEST_TIMING read=… peel=… write=…` per snapshot.
`uvw.fix_uvw(ms, dry_run=True)` reports how far an MS's UVW are from J2000.

## LST-hour layout and nightly runs (`layout: lst`)

Snapshots are grouped by LST hour (the main pipeline's Sun cut) into the main pipeline's tree:

```
<output_root>/<LST>h/<date>/<run_label>/<band>MHz/
    snapshots/ (dirty V)  snapshots_clean/ (CLEAN I)  I/deep  I/10min  V/deep  V/10min
    QA/  Movies/  provenance.json
```

After its snapshots, each band-hour gets one hour job (`hour_lst.py`): orca's pilot-V QA
(median + 3 MAD / 0.5 x median), the 1-h and 10-min products without the rejected snapshots,
movie, provenance. With `snapshot_phase_centre: lst` snapshots are imaged at the LST-hour centre.
Worker logs: `<output_root>/_logs/<date>/<run_label>/<band>MHz/`.

```bash
source /opt/devel/pipeline/gsi-v2/gsi_env.sh
python $GSI_HOME/scripts/run_nightly_lst.py --date 2026-10-26 \
    --template /opt/devel/pipeline/gsi-v2/config-lst-template \
    --output-config /opt/devel/pipeline/gsi-v2/config-lst-auto
python $GSI_HOME/scripts/night_report.py /lustre/pipeline/snapshots_gpu_pipeline 2026-10-26 <run_label>
```

`run_nightly_lst.py` waits for the night's calibration, checks the new bandpass against the
previous night's (falling back to the backup), runs as the data arrive and writes the night
report. `run_daily_cal_lst.py` runs the daily calibration; `run_daily_allsubbands.py` and
`run_cosmology_backfill.py` are the older date-based launchers. All share one cluster lock.
It pins one bad-antenna list for the whole night (every band and hour): the night's own
anthealth record, written ~15:30 UTC, so the run starts after that; past
`--badants-deadline-utc` (16.5) it pins the newest record, or, if the lookup fails, lets each
batch look it up as before. The list and its record go to `provenance.json`
(`--no-pin-badants`: old behaviour).
Deployment: `deploy/README-deploy.md`; scheduler design: `docs/DESIGN.md`.

## Backlog re-runs (night-time averaged data)

`scripts/run_backlog.py` re-processes old nights from `/lustre/pipeline/night-time/averaged`
(`chanbin: 1`), one or more LST hours per `gsi run`, with exopipe's bandpass and per band-hour
bad-antenna lists (`--badants-dir`), between nightly runs (`--stop-before-nightly`, `--loop`
waits). Done hours go to `<output_root>/_state/backlog_<run_label>.json`; an hour whose run
skipped jobs is not marked done. It works with the v2 and the v3 config. A sky or RFI model with
a Scaife & Heald calibrator (3C 48, 147, 196, 286, 295, 380, by name or within 1°) is refused at
config load. With any backlog option set, `provenance.json` also records `description`,
`data_root`, `chanbin`, `bad_antennas`, `peeling_solutions` and `peeled_sources`.

## v3: in-memory band-hour (opt-in)

Needs TTCalX `v0.3.0` (`main`). The validated production-like setup (images equal to v2 at the
GPU floor on all subbands of 2026-10-31 LST 05h):

```yaml
peel: {engine: sky_rfi, precision: mixed, peeliter: 3, workspace: true, fast_kernels: true}
v3:   {untar_to: /dev/shm/gsi3/untar, prep_inmem: on, peel_io: shm, snapshot_io: shm,
       hour_source: memory, write_kept_ms: false, archive: none, store: auto, checkpoint: local}
```

v4 = the v3 setup above with TTCalX `v0.4.0` (its v3 engine turns the imager's `FAST_ENV`
switches on) and

```yaml
peel: {slot_gpu_io: true}                  # with the v3 peel keys
v3:   {prep_procs: 6, prep_gain_cache: true}
# cluster.yaml: max_feeders: 8   (>= prep_procs + 2)
```

v5 = the v4 setup with TTCalX `v0.5.0` and (the deployed template, as a diff against gsi-v4's, is
`deploy/config-lst-v5-template/`):

```yaml
peel:    {engine: sky_rfi, precision: mixed, workspace: true, fast_kernels: true, slot_gpu_io: true,
          solver: rk4, maxiter: 5, peel_fast: true}           # v4 peel keys + peel_fast
imaging: {gpu_env: {TTCALX_V5: "1"}}                           # next to v4's GSI_SVD_QUANTUM: '0'
v3:      {aoflag_procs: 16, retry_on_checkpoint_node: true,    # with v4's aoflag: hour, checkpoint: local
          retry_pin_max_wait_s: 1800}
max_retries: 2                                                 # v4: 1; retry 1 pinned, retry 2 anywhere
dispatch_band_order: [78, 69, 73, 64, 55, 82, 59, 50, 46, 41, 32, 36, 27, 23, 18]   # slowest first (2026-11-18)
```

v5.1 = v5 (same TTCalX) and (`deploy/config-lst-v5.1-template/`, the v5 template plus exactly these keys):

```yaml
v3: {prep_block_rows: 2048, zest_persistent: true, aoflag_async_io: true, prefetch: true, lookahead: 16}
# cluster.yaml: max_feeders: 16, zest_recycle_files: 0 (zest_persistent needs 0)
# fpack_deterministic: true (fpack -qt 4) is available but not in the template
```

New options (all off / v2 behaviour by default):

| option | default | what it does |
|---|---|---|
| `v3.*` | off | in-memory band-hour; full list and checks in `docs/v3_design.md` §6 |
| `v3.max_given_up_fraction` | 0.1 | hour fails if more inputs than this fail permanently |
| `v3.stale_checkpoint_hours` | 48 | delete local checkpoints older than this at batch start |
| `peel.engine` | `daemon` | `sky_rfi`: TTCalX sky + RFI engine |
| `peel.precision` | `double` | `mixed`: ~4x faster peel, same images |
| `peel.workspace` | false | reuse GPU peel buffers across snapshots (no GC stalls) |
| `peel.fast_kernels` | false | newer TTCalX GPU kernels (same maths, other rounding) |
| `peel.slot_gpu_io` | false | peel reads and writes the shared-memory slot on the GPU (needs `workspace`; same slot bitwise) |
| `peel.peel_fast` | false | TTCalX fast peel (`zest_sky_rfi!(...; peel_fast=true)`, ComplexF32 visibilities in the daemon): ~2.6x faster (0.38x the peel time); another rounding of the default (float32 level at 55 / 82 MHz, up to ~1e-3 relative at 23 MHz where an RFI guard decision occasionally flips, as with `fast_kernels` on vs off); needs the v4 peel keys (`engine: sky_rfi`, `precision: mixed`, `workspace`, `fast_kernels`, rk4, `rfi_mode: after`, no warm_start / smoothing / restore) and TTCalX with `peel_fast` |
| `v3.prep_gain_cache` | false | prep processes keep the band-hour's per-row gain products (same values; ~0.8 GB RAM per process) |
| `v3.retry_on_checkpoint_node` | false | `hour_source: memory`, `checkpoint: local`, `archive: none`: a band-hour's first retry waits for the node holding its checkpoint (only the missing snapshots and the hour are redone), but not for a node that does not answer or left the cluster, and at most `v3.retry_pin_max_wait_s` (default 1800 s); later retries go anywhere (so use `max_retries` >= 2 with it) |
| `dispatch_band_order` | `[]` | streaming dispatch: these bands first inside each LST hour, in this order (e.g. slowest first); the rest by band |
| `v3.aoflag` | off | `hour`: AOFlagger after peeling on the whole band-hour (time x frequency per baseline, as the main pipeline's concatenated MS; same flags as the CLI), then imaging; ~+14% night time (`v3.aoflag_procs` 10, needs `hour_source: memory`) |
| `v3.prep_block_rows` | 0 | prep calibrates + averages this many rows at a time (bitwise the same slot; v5.1 template 2048) |
| `v3.zest_persistent`, `v3.zest_persistent_idle_s` | false, 1800 | one zest daemon per GPU across batches (`v3/zest_server.py`; no Julia JIT per batch; RELEASE at detach keeps only the CUDA context, ~0.27 GB); needs `peel_io: shm` and `zest_recycle_files: 0`; `gsi cleanup-nodes` stops the servers |
| `v3.aoflag_async_io`, `v3.aoflag_load_threads` | false, 2 | `aoflag: hour`: slot copies to / from `aoflag_dir` overlap the peels / the engine (same bytes) |
| `v3.aoflag_engine` | `cpu` | `gpu` (`aoflag: hour`): TTCalX's bit-exact GPU AOFlagger in the band's engine on a compact /dev/shm flag buffer, peeled slots moved (not copied) and flagged in pass 2; same flags; the engine is asked first whether it can run it (TTCalX v0.5.1 in the imager venv, the pin); any problem -> the CPU flagger (logged, `aoflag.stats.gpu_fallback`); `deploy/config-lst-v5.1-aoflag-gpu-template` turns it on (`docs/v3_design.md` 10, `deploy/README-deploy.md`) |
| `v3.aoflag_gpu_module`, `v3.aoflag_gpu_pin` | `""`, `""` | the GPU flagger: the imager environment's `ttcalx_imager.aoflag_gpu`, or this module file; pin = prefix of its `source_sha256()` or clean TTCalX commit (quote it in YAML) |
| `v3.aoflag_gpu_keep`, `v3.aoflag_gpu_fill_threads`, `v3.aoflag_gpu_mem_gb` | auto, 2, 6 | where the peeled slots wait (`shm` moved / `disk` copied / `auto`), background buffer-fill threads, the kernels' GPU work memory |
| `v3.prefetch` | false | streaming LST, `hour_source: memory`: a slot's next batch is dispatched when its batch starts the hour stage, stages + preps its first snapshots and waits for the GPU's flock (CHANGELOG v5.1) |
| `fpack_deterministic` | false | snapshot FITS with `fpack -qt 4` (dither seed from the data, not the clock: reruns give the same .fz pixels) |
| `peel.smooth_flux`, `peel.restore`, ... | off | sponge smoothing and Jupiter restore, not production yet (`docs/peel_config.md`) |
| `GSI_SNAP_PIPELINE=1` | off | pipelined snapshot-imager daemon (v2 path) |
| `GSI_SNAP_REPLY_TIMEOUT_S` | none (900 s when pipelined) | kill the snapshot-imager daemon after this many seconds without a reply |

The imager's own switches (`TTCALX_CHUNK_CACHE`, `TTCALX_CACHE_RESERVE`, ...) default to
748884a behaviour; v3 turns on `ttcalx_imager.FAST_ENV` (see the TTCalX imager docs).
