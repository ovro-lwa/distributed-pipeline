# gsi v6: camera mode (`mode: camera`)

A real-time "radio camera" mode for quick-look movies, snapshots and transients: one streaming worker per band
images every 10-s snapshot a few minutes after it arrives, and makes the 10-min images as each 10 min is final.
The regular band-hour mode (`mode: hour`, the default) is unchanged and **stays the mode for the archive**: it
flags each band-hour with the whole-hour AOFlagger, which a camera cannot wait for.

Status (2026-12-03): gsi `feature/gsi-v6-camera` (on `main` after gsi-v5.2), TTCalX v0.6.0
(`feature/v0.6-camera`). The flagger, the products and their memory were validated on the GPU with replays
of real band-hours, two-stage also at real-time pacing (section 12); the failure handling of section 11 is
covered by CPU tests and a products-engine kill on the GPU.

## 1. Recommendation

| use | mode |
|---|---|
| archive products (deep / 10-min images, snapshots for science) | `hour` (whole-hour AOFlagger, hour-relative QA) |
| live quick-look movie, 10-min images minutes after the fact, transient triggers | `camera` |
| both from one pass | `camera` + `camera.two_stage: true` (archive-identical 10-min / 1-h images at each hour end; the snapshots keep the camera's flags) |

The camera's products differ from the archive's by 2-15 % of the noise (camB / camB2 / camU studies, below); that
is the price of deciding the flags 2 min after the data instead of after the hour.

**Two-stage is off by default** (`camera.two_stage: false` in the code and in the deploy template). To turn it on,
set `camera.two_stage: true` in `pipeline.yaml` (`camera.two_stage_qa: exact`, the default, goes with it). What it
gives: at each hour end, after the camera's own products, the whole-hour GPU AOFlagger on the hour's flag buffer
and hour mode's QA with those flags, then the archive 10-min and 1-h images in `I/` and `V/` with hour mode's
names, matching hour mode's products (82 MHz: the regular run's QA rejections exactly, images at the rerun floor;
section 12), and the QA files hold that decision (section 5). What it costs: ~6-7 GPU-min per band-hour on the products
GPU at 82 MHz (393-436 s: AOFlagger ~5 s, QA ~36 s, products ~5.9 min; ~1.5 GPU-ks per band-hour in all with the
camera's own work), ~19 GB of `/dev/shm` per band-hour for the flag buffer (two at an hour boundary), and little on the
real-time path: its requests queue behind the real-time ones, one step at a time, so a 10-min interval waits for
one step at most (<= 85 s at 82 MHz; section 5). The snapshots and
the movie keep the camera's flags either way.

## 2. Data flow

```
source (replay: tars / manifest at real-time or faster pacing; stream: recorder feed, interface only)
  |  Arrival(path, stamp, arrival time)
  v
feeder threads: stage + prep (v3 prep pool: flag, calibrate, average) -> shm slot          CPU
  |  in order
  v
zest daemon: peel the slot (sky + RFI)                                                       GPU
  |
  v
stream engine  camera_push: |V| of the 4 correlations + OR of the input flags of the cross rows
               -> StreamingFlagger (TTCalX ttcalx_imager.camera_flag, GPU state)             GPU
               reply: the snapshots whose flags are now final (each block of 6, 2 min later)
  |
  v
post threads:  stream engine image_slot {camera: true}:                                     GPU
                 the final mask OR-ed into a COPY of the slot's flags -> CLEAN I + pilot V FITS
                 record of the slot with its INPUT flags + 3 bit planes -> band-hour store file
               slot back to the ring
  |  in stream order (one archive thread)
  v
               causal pilot V QA (trailing reference), trailing movie scale, frame, fpack, archive  CPU
  |  when a 10-min interval / an LST hour has every snapshot archived
  v
products engine (second engine process, camera.products_gpu):                               GPU
   interval: I-Taper-10min + V-Taper-10min of that interval (causal QA)  -> camera/I|V/10min
   hour end: hour mode's QA on the hour's pilot V values; the intervals whose snapshots or exclusions
             changed made again; the 1-h images (hour_imaging.products minus the 10-min ones, hour
             mode's QA) -> camera/I|V/deep; QA files, movie, provenance.json,
             QA/<band>MHz-camera-metrics.json
   two-stage (after the real-time products, one request per step): whole-hour GPU AOFlagger on the
             hour's flag buffer, hour mode's pilot V QA on the snapshots with that mask, then hour mode's
             10-min and 1-h products from the same records with that mask -> I|V/10min, I|V/deep
```

Code: gsi `src/gpu_subband_imaging/camera/` (`source`, `schedule`, `qa`, `metrics`, `products`, `worker`),
`workers/gsi_v3_engine.py` (ops `camera_open`, `camera_push`, `camera_flush`, `camera_info`, `camera_products`,
`store_open {key}` / `store_close`, `image_slot {camera}`), `v3/hourstore.py` (camera records),
`workers/run_camera.sh`, `gsi camera`. The flagger is TTCalX's (`ttcalx_imager.camera_flag`,
`aoflag_gpu.flag_window_amp`); gsi only orchestrates.

## 3. The streaming flagger (UNIFORM configuration)

One setting for every band (study key `120_12p60+h+P90+L.rollH.95`, camB2 `masks/UNIFORM/README.md`):

| part | what | `camera:` key (default) |
|---|---|---|
| blocks | flags are decided per block of 6 snapshots (1 min); a block closes after 6 snapshots or at the start of an LST hour (the hour's last block may be short) | `block` (6) |
| look-ahead | a block is decided once 12 more snapshots (2 min) have arrived | `lookahead` (12) |
| window | the exact AOFlagger strategy (LWA_opt_GH1, TTCalX `aoflag_gpu`) **without its final threshold_timestep_rms** on the 120 full-resolution snapshots (20 min) ending 2 min after the block, starting at a block boundary | `window` (120) |
| past bins | before the window: the 10 one-minute bins of the past (mean over each block's unflagged snapshots, repeated 6x; flagged when fewer than 3 are unflagged; never the stream's first, possibly partial, block) | `past_bins` (10) |
| timestep test (h) | AOFlagger's 4 sigma rule (median-subtracted, iterative clipping) per baseline over the trailing 359 per-snapshot residual RMS values, each from the window that decided its snapshot | `history` (359) |
| persistent cells (P90) | (baseline, channel) cells in the window mask for >= 90 % of the trailing 359 snapshots (needs 60) | `persist_frac` (0.90) |
| hour-so-far lane (L.95) | every block: the full strategy on the current LST hour so far through the block (before 60 snapshots of the hour: the trailing 359); cells flagged in >= 95 % of it are flagged in the block | `lane` (`full`), `lane_frac` (0.95) |
| storage | the GPU amplitude ring, the bins and the lane's host ring in float16, each baseline of each snapshot scaled by a power of two (its maximum stored in [2^14, 2^15), an int8 exponent beside it); the strategy runs in float32 on the up-cast, rescaled values | `store` (`float16`) |

The final mask of a snapshot is window | h | P90 | lane per (cross baseline, channel), OR-ed into the 4
correlations as the whole-hour AOFlagger's is. Fractions are quantised to 1/250 before the thresholds, as in the
reference implementation. `lane: binned` runs the lane on the 1-min bins of the hour so far on the GPU (no host
ring; cheaper; not the studied setting); `lane: off` drops it. The float16 scaling is exact (powers of two), so
the strategy sees every amplitude rounded to 11 significant bits with no overflow: the ~5-m baselines reach
4e4-5e6, beyond float16's 65504. TTCalX before ed68108 stored them unscaled, they became inf and the strategy
flagged those baselines (73 MHz: 835,674 values per band-hour; 32 MHz: 26.5 M, ~165 short baselines flagged for
the whole hour, 1-h NoTaper images off by 1.3-1.5 x the noise). `store_overflow` (0) and `store_underflow`
(values stored as float16 subnormals, below 2^-29 of their baseline's maximum) are in the flagger counts of
provenance and the run summary.

The exponent comes from each row's maximum over all its samples, flagged ones included, so one huge flagged
value could push that row's unflagged values into the subnormal range. Taking it from the unflagged maximum
instead was considered and not adopted: a flagged value above 2^15 times that maximum would then be stored as
inf (or would have to be clipped), so the strategy would see other values for flagged samples than the study's
emulation and the masks would lose their bit-for-bit check; and on real data the case does not occur (82 MHz,
30 snapshots, 142 M unflagged values: 0 unflagged underflows, largest relative error 4.88e-4).

Reference implementation and checks: camB2 `scripts/cf2_pass1.py` + `cf2_score.py` (windows over a past + a
target hour) produced the UNIFORM masks in `/lustre/nkosogor/camB2/masks/UNIFORM/<band>`. TTCalX
`tests/test_camera_flag.py` (CPU) compares the flagger part by part (window masks and RMS values of every
snapshot, timestep flags, persistent and lane cells of every block) with an index-based emulation of those
scripts; `tests/test_camera_flag_gpu.py` (GPU + data) compares its masks with the UNIFORM masks bit for bit and
float16 with float32 storage.

## 4. Products and layout

The band directory is hour mode's (`<output_root>/<LST>h/<date>/<run_label>/<band>MHz/`):

| what | where | flags |
|---|---|---|
| CLEAN I / pilot V snapshots | `snapshots_clean/`, `snapshots/` (hour mode's names) | camera |
| movie | `Movies/<band>MHz_I_Clean.mp4` (frames as they are archived, stitched at the hour end) | camera |
| 10-min I + V | `camera/I/10min/<band>MHz-I-Taper-10min-<mid>-<kind>.fits`, `camera/V/10min/...` | camera |
| 1-h I + V | `camera/I/deep/<band>MHz-<product>-<kind>-<mid>.fits`, `camera/V/deep/...` | camera |
| two-stage 10-min + 1-h | `I/deep`, `I/10min`, `V/deep`, `V/10min` (hour mode's places and names) | whole-hour AOFlagger |
| QA | `QA/snapshot_qa_<band>MHz.csv` and `pilot_qa_rejected.txt` in hour mode's format (its columns and header; `flagged`: hour mode's hour-relative decision on the camera snapshots, or, with two-stage, the two-stage decision and values the `I/`, `V/` products were made with) and the plot; camera-only: `QA/camera_qa.jsonl` (per snapshot: the trailing reference, the causal decision `rejected`, the camera's hour-relative `rejected_hour`), `QA/.snapshot_stats/` (causal, as archived) | |
| metrics | `QA/<band>MHz-camera-metrics.json` | |
| provenance | `provenance.json` (`hour.mode: camera`, the flagger key / settings / kernels, products, two-stage, errors) | |

**10-min intervals: hour mode's membership and names.** Hour mode splits the n imaged snapshots of a band-hour
(time order, QA-rejected ones included) into 6 by index: interval k holds indices [floor(k n / 6),
floor((k + 1) n / 6)), and `<mid>` is the middle of those snapshots' centre times (`hour_lst.place_products`).
Camera mode uses the same rule (`camera/schedule.py`), so the same snapshots give the same product set and names.
n is only known at the end of the hour, so camera mode predicts it: the snapshots of the hour so far (failed ones
left out) plus the frames still to come before the LST hour ends, at the stream's measured cadence (~10.03 s).
An interval is made as soon as all its predicted snapshots are imaged (minutes after its last one, as before).
When the hour is complete the intervals are recomputed with the real n; any interval whose snapshots differ from
the ones it was made with is made again and its earlier files are removed (`CAMERA_INTERVAL_REDO` in the log,
`intervals_redone` in provenance). The final 10-min products are therefore always hour mode's; only the
latency differs when the prediction was wrong:

- a missing input (no tar, or prep / peel failed) or a snapshot that failed imaging lowers n: the intervals
  whose index range moves are made again at the end of the hour (typically the later ones; with gaps early in
  the hour, up to 5 of 6). The same holds for a stream that stops or starts inside the hour (a cold start or a
  replay of part of an hour: n is what the stream had, as in hour mode on the same inputs);
- the hour's last frame within ~1 s of the LST hour boundary: the prediction can be off by one; the intervals
  that change (at most those after floor(k n / 6) moves) are made again.

Without missing snapshots no interval is made twice (tests/test_camera_units.py, a full 359-frame hour at the
real cadence). A causal rule cannot do better: which snapshots belong to an interval depends on how many
snapshots the hour will have, which is only known after its last one.

**Hour records.** Each band-hour has a GSIV record file on node-local disk
(`<camera.store_dir or v3.spill_dirs[0]>/<run_key>/camera/<band>MHz-<date>-<LST>h.gsiv`). A camera record is the
snapshot's record with its **input** flags (before the camera mask) plus three bit planes over (cross row,
channel): `cam_bits` (the camera's final mask), `zero_bits`, `vflag_bits`. `hourstore.derive_record(rec, mask)`
drops a mask's samples and gives exactly the record of the snapshot with that mask OR-ed into its correlations
(tests/test_camera_records.py): the camera products use `cam_bits`, the two-stage products the whole-hour mask.
The file is deleted after the hour's products (`camera.keep_store: true` keeps it; kept on errors).

## 5. QA and movie scale

| | hour mode | camera mode |
|---|---|---|
| pilot V QA of the snapshots, movie, real-time | rejected if rms > median + 3 MAD-std or < 0.5 median, over the band-hour | causal: the same rule over the trailing `qa_window` (360) rms values, this snapshot's included, across hour boundaries; no rejection while fewer than `qa_min_history` (30) values exist |
| pilot V QA of the 10-min and 1-h products | the same | hour mode's: at the end of the hour, its rule and code path (`hour_lst.qa_reject`) on the hour's pilot V values; 10-min intervals made earlier with the causal decision are made again where it differs |
| movie vmax (`scale_mode: adaptive_i`) | `rms_scale` x the frame's own robust rms | `movie_scale: trailing` (default): `rms_scale` x the median frame rms of the last `movie_window` (60) frames, this one included (steadier colours); `movie_scale: frame`: hour mode's per-frame value |

The causal decision and the movie scale run in stream order (a sequencer releases the snapshots in push order to
one archive thread); the snapshot's QA row (`QA/.snapshot_stats/`) keeps the causal decision.

**Products: hour mode's rejections.** A causal rule and hour mode's rule give different reject lists (GPU
validation 2026-12-03: 82 MHz 3 causal vs 9 hour-relative; 41 MHz 32 vs 19, regular 21), and the 1-h products
then differ by 4-16 % of the noise (V up to 28 %). The products therefore use hour mode's decision:

- 10-min intervals made before the hour ends (as soon as their snapshots are archived) leave out the causal QA's
  rejections (`hour_imaging.qa_exclude`);
- when every snapshot of the hour is archived, hour mode's decision is taken once on the hour's pilot V values
  (`camera/qa.hour_reject`: `hour_lst.qa_reject` on the rows in time order, the function hour mode's
  `write_qa` calls), so for the same snapshots the reject list is hour mode's;
- every 10-min interval already made whose exclusions differ under it (its snapshots unchanged) is made again
  with the hour-relative exclusions and its earlier files removed: `CAMERA_INTERVAL_REDO ... the hour-relative
  QA changed its exclusions` in the log, `intervals_redone_qa` in provenance, the run summary and the hour-done
  log line (`intervals_redone` counts every remake, for the count or the QA). An interval whose snapshots also
  changed (section 4) is made once, with both. The final 10-min set, names and contents, is hour mode's;
- the 1-h images leave out the hour-relative rejections; `provenance hour.qa` has `rule: hour`, `rejected`,
  `rejected_causal`, `causal_only`, `hour_only`, `excluded_from_hour` and the stems: `rejected_stems`
  (hour-relative), `rejected_causal_stems`.

**Two-stage QA** (`camera.two_stage_qa`). Hour mode decides on the pilot V images of pass 2, i.e. made with the
whole-hour flags; the camera's hour-relative decision uses the camera-flagged snapshots. In the GPU validation
(82 MHz) that difference alone put the two-stage products 0.02-0.07 of the noise from hour mode's on 1-h images
and up to 0.08 on one 10-min interval, against a rerun floor of 4e-4. Options considered: (a) take the statistic
again with the whole-hour flags at the end of the hour, (b) keep the camera statistic and document it. (a) is the
default, `two_stage_qa: exact`: after the whole-hour AOFlagger, the products engine computes hour mode's pilot V
statistic of every snapshot (the std of the central 1024 x 1024 box of its dirty Stokes V image with its own
Briggs weights, TTCalX `hour.snapshot_qa`, the hour imager's `--qa compute`) from its record with the whole-hour
mask (engine op `camera_vqa`, 60 snapshots per request; TTCalX `hour.snapshot_v_stats` gives the image's max |V|
too), and hour mode's QA step (`hour_lst.write_qa`: its rule, columns, header and plot) decides on those values
and writes them over the camera's `QA/snapshot_qa_<band>MHz.csv`, `pilot_qa_rejected.txt` and the plot, since the
archive products in `I/` and `V/` leave out those snapshots: the QA files always describe the decision the
archive products were made with, in hour mode's format byte for byte (`tests/test_camera_worker.py`). The camera's
own decisions stay in `QA/camera_qa.jsonl` (`rejected` causal, `rejected_hour` hour-relative) and provenance
(`hour.qa`, `hour.two_stage.qa.camera_rejected_stems`); `hour.qa.files_decision` says which decision the files
hold (`camera` until two-stage's QA step replaces it with `two_stage`). If two-stage stops before its QA step
(no flag buffer, a failed AOFlagger), the files keep the camera's decision and `I/`, `V/` get no products. Only
the dirty V is needed (the CLEAN I of a snapshot plays no part in the QA): 82 MHz, 37 GPU-s per band-hour
(`gpu:two_stage_qa`). The values are hour mode's statistic but not its numbers: hour mode takes the std of the
pass-2 pilot V FITS (the snapshot imager's zenith-frame gridding, float32 file) and two-stage computes it from the
record (the production-path gridding), 1.8e-3 apart (median; 1.3e-2 max) at 82 MHz; the decisions were the same
(8 of 358, the regular run's exactly), and a snapshot within ~1 % of a threshold could still go the other way.
`two_stage_qa: camera` keeps the camera's hour-relative decision (no extra GPU time; the QA files keep it too).
Either way `provenance hour.two_stage.qa` has the rule, the statistics used, `rejected_stems` (the two-stage
decision), `camera_rejected_stems` (hour-relative on the camera snapshots), `causal_rejected_stems`, the median
and MAD-std; the two-stage products leave out `excluded`.

**Two-stage does not delay the real-time products.** The products engine serves one request at a time. The hour
end and two-stage are chains of steps, one request each (`worker.StepChain`): the camera's 1-h products one image
product per request (an I image with its V, `products.product_groups`), the movie, then two-stage's AOFlagger, the
QA requests (60 snapshots), the QA decision, each of hour mode's six 10-min intervals (its membership and name)
and each 1-h product. The next step is queued only when one ends, and real-time requests (the next hour's 10-min
intervals, its hour end) go before two-stage steps (`worker.ProductsQueue` priorities) and between the camera's own
hour-end steps, so a 10-min interval waits for one step at most. At 82 MHz the steps take: 1-h products 59-85 s
(the longest: I-Deep-Taper-Robust-0 with its V), 10-min intervals 12-13 s, QA 6 s, AOFlagger 5 s. Before, an
interval waited for the camera's whole 1-h request (~4 min) and two-stage's products (~2.5 min each). The cost of
the split is the records' load per request (~4 s) and the per-request imager setup: camera 1-h 278 s instead of
240 s, two-stage products 356 s instead of 306 s at 82 MHz. The waits are logged (`phase=wait-interval-<k>`,
`phase=wait-hour`), kept per hour in the metrics (`products_wait_s`) and per run in the summary
(`products_wait_max_s`). The hour's provenance and metrics are written when its two-stage steps are done.

The snapshots the hour rule keeps are always available: every imaged snapshot's record is in the band-hour store
(written at imaging, before any QA), and the QA exclusions are applied only when products are made
(`--exclude-stems`). Cost: no memory or disk (nothing extra is stored; the QA rows are ~360 small dicts per
hour); at the end of the hour ~12-18 s of products-engine time per interval made again (6 intervals at most;
measured 12-18 s per 10-min interval at 41 / 82 MHz), which delays the 1-h images by as much (they follow the
intervals on the one products thread); the snapshots, movie and real-time QA are unaffected.

## 6. Differences from hour mode

| | hour mode | camera mode |
|---|---|---|
| flags | whole-hour AOFlagger after the hour | streaming flagger (section 3), decided 2 min after each block; flag difference vs whole-hour 2e-4 to 3e-3 of the samples (camB2 55 / 82 / 41 MHz); the extra 82 MHz flags are real narrowband RFI |
| snapshot / 10-min / 1-h images | whole-hour flags | camera flags: 2-15 % of the noise from the archival products (camB / camU) |
| pilot V QA | hour-relative | snapshots / movie / real time: trailing; 10-min and 1-h products: hour-relative (section 5) |
| movie colour scale | per frame | trailing median (or per frame: `movie_scale: frame`) |
| 10-min membership and names | by index over the hour's snapshots | the same rule on a predicted count, intervals made again at the hour end when the count changes (section 4) |
| product places | `I/`, `V/` | `camera/I/`, `camera/V/` (two-stage: also `I/`, `V/`) |
| two-stage products | - | whole-hour flags as hour mode; QA on the snapshots' pilot V with the whole-hour flags (`two_stage_qa: exact`, section 5) |
| latency | >= 60 min + the hour stage (~11 min) | ~2-3 min per snapshot (block + look-ahead + processing) |
| failures | a failed snapshot fails the band-hour, retried by the orchestrator | skipped (prep / peel) or left out (imaging), the stream goes on; a stream-engine failure stops the run (its flagger state is lost) |
| scheduling | orchestrator, one batch per band-hour | one long-running `gsi camera` process per band and GPU |

## 7. Memory and GPU budget (per band, 61776 cross baselines x 48 channels)

| | float16 store (default) | float32 store | where |
|---|---|---|---|
| amplitude ring (window + block = 126 snapshots) + row exponents + input-mask ring | 3.0 + 0.01 + 0.37 GB | 6.0 + 0.37 GB | GPU (stream engine) |
| 1-min bins (40, values + flags + exponents) | 1.07 GB | 2.0 GB | GPU |
| RMS history (359 x float32) + persistence (359 bit masks + counts) | 0.24 GB | 0.24 GB | GPU |
| -> flagger state (`estimate_memory`; measured in the 73 MHz replays) | **4.67 GB** (4.66 measured) | **8.60 GB** (measured) | GPU |
| window strategy work (`flagger_mem_gb`, kept between blocks) | 1.0 GB | 1.0 GB | GPU |
| lane step: gathered hour (`row_batch` 1024 rows) + strategy work (`lane_mem_gb` 1) | 1.81 GB while it runs (3.62 with 2048 / 2) | 1.66 GB | GPU |
| -> flagger peak (`estimate_memory` device_peak) | 7.5 GB (9.3 with 2048 / 2) | 11.3 GB | |
| snapshot imaging peak (CuPy pool shared with the flagger: `engine_pool_gb` 13), zenith path (`TTCALX_V5`) | 1.8 / 3.9 / 6.5 GB at 1507 / 2357 / 3122 px (production path 1.3 / 2.3 / 3.4); ~70 % of it stays cached between snapshots | | GPU |
| engine context + cuFINUFFT arrays outside the pool | 0.51 + 0.1-0.25 GB | | GPU |
| zest daemon | ~1.6-2.6 GB measured (soft limit 4 GiB) | | GPU |
| lane host ring (400 snapshots + exponents) | 9.7 GB (9.6 measured) | 19.1 GB | host RAM |
| slot ring (`v3.lookahead` + block + lookahead + 2 blocks + 2 = `v3.lookahead` + 32 slots x ~110 MB) | ~5 GB | | /dev/shm |
| two-stage flag buffer (380 x 62128 x 48 x 17 B) | 19 GB per hour (two at an hour boundary); removed at the hour end, at teardown, or by the next ring after a crash | | /dev/shm |
| products engine: 10-min / 1-h CLEAN (`products_device_cache: false`) | ~6.5 GB (16 GB with the device cache) | | GPU (`products_gpu`) |

Units: GB = 1e9 bytes throughout (cudaMemGetInfo); an RTX A4000 has **16.89 GB** usable (nvidia-smi's 16376 MiB
less 267 MiB the driver keeps).

Measured (2026-12-03 replays, A4000, float16, products engine on the other GPU, `row_batch` 2048, `lane_mem_gb` 2,
`engine_pool_gb` 14, zenith-path imaging), high-water marks sampled every 0.25 s:

| band (px) | stream pool | stream device | free | budget estimate then (pool / device) |
|---|---|---|---|---|
| 73 MHz (3122) | 13.62 GB of 14.0 | 16.18 GB | 0.71 GB | 12.8 / 15.8 |
| 82 MHz (3122) | 13.51 GB | 16.04 GB | 0.85 GB | 12.8 / 15.8 |
| 41 MHz (2357) | 12.04 GB | 15.20 GB | 1.69 GB | 12.8 / 15.8 |
| 32 MHz (1507) | 10.59 GB | 12.88 GB | 4.01 GB | 12.8 / 15.8 |

With `store: float32` the flagger holds 8.6 GB of device state (19.1 GB host) and the stream engine ran out of
its 14 GB pool at the 22nd snapshot (`OutOfMemoryError`, pool 13.99 GB, device 16.2 GB): float32 does not fit
beside snapshot imaging on a 16 GB GPU.

**Where the extra 0.4-0.8 GB came from.** The old estimate (flagger state + flagger work + a fixed 3.5 GB of
imaging) was short in the pool and long outside it:

- pool (+0.7-0.8 GB at 73 / 82 MHz): the 3.5 GB was the production path's snapshot peak; the replays ran the
  zenith path (`TTCALX_V5`), 6.5 GB at 3122 px. The flagger steps and the imaging take turns on the engine's one
  GPU thread, but the imager keeps ~70 % of its peak cached through a flagger step (pruned-NUFFT buffers, the
  1.5x PSF grid's plans and buffers, zenith / SVD tables, cuFFT plans): the pool peaks in the lane step at
  state 4.67 + window work 1.0 + lane step 3.62 + 0.70 x imaging peak, which fits all four bands within 0.05 GB
  low / 0.3 GB high (13.84 / 11.99 / 10.55 GB for 13.5-13.6 / 12.04 / 10.59). Fragmentation is small: each lane
  step and each image end with `free_all_blocks`.
- device: CuPy's pool keeps freed blocks until it reaches its limit, so the device term must use the pool
  **limit** (14), not the smaller of need and limit; outside the pool the engine's context is 0.51 GB and
  cuFINUFFT's sort / index arrays (cudaMalloc) 0.1-0.25 GB (the pruned NUFFT has no internal fine grid or
  cuFFT plan; cuFFT work areas come from the pool). The zest daemon measured 1.6-2.6 GB, below the 2.5 GB share
  at most bands. Worst case with the old defaults: 14.0 + 0.76 + 2.5 = 17.26 GB, more than the 16.89 there are.

**Defaults** (the memory round; no product changes):

- `camera.row_batch` 1024 (new key) and `camera.lane_mem_gb` 1.0 (TTCalX `CameraFlagConfig` defaults too): the
  lane step's arrays and work drop from 3.62 to 1.81 GB. They only bound memory: rows and baselines are flagged
  independently, so the masks do not depend on them (TTCalX `test_memory_knobs_do_not_change_the_masks`; the GPU
  AOFlagger's batch independence: `test_aoflag_gpu.py`, `test_aoflag_gpu_amp.py`; not in the flagger key). The
  lane strategy runs in passes of half as many baselines (the lane step, 331 s per hour at 73 MHz, may be
  somewhat slower; to be measured in the next replay, with a bit-for-bit mask check of the GPU tests).
- `camera.engine_pool_gb` 13.0 (was 14): pool need at 3122 px 4.67 + 1.0 + max(1.81 + 4.55, 6.5) + 0.2 =
  12.37 GB, 0.6 GB under the limit (it was 13.6 measured under 14); device worst case 13.0 + 0.76 + 2.5 = 16.26 GB,
  **0.63 GB free** on an A4000 (expected use ~12.4 + 0.76 + 2.3 = 15.5 GB). A pool too small for the snapshot
  imager would make it fall back to the production path (other products) or stop the run, which is why the
  lane step shrinks first.
- `camera.imaging_gpu_gb` 0 = from the band's image size (`budget.imaging_peak_gb`: 0.37 GB + 629 bytes per pixel,
  the zenith path's, which bounds the production path's).
- Each engine also reports `pool_used_GB` (live bytes, besides `pool_GB` = live + cached); the metrics keep
  `stream_pool_used_GB` and `products_pool_used_GB` high-water marks.

A 16 GB A4000 holds the stream (daemon + flagger + snapshot imaging) in float16; put the products engine on the
node's other GPU (`camera.products_gpu`, `gsi camera --products-gpu`). On one GPU, keep `products_device_cache: false`.

**Budget check** (`camera/budget.py`, at the first snapshot, before the flagger allocates anything; the numbers
are logged and in the run summary as `gpu_budget`):

- stream pool: flagger state + the window strategy's kept work + max(the larger flagger step + 0.70 x imaging
  peak, imaging peak) + 0.2 GB of fragmentation (TTCalX `camera_flag.estimate_memory` `device_state`,
  `device_kept`, `device_step` for the real rows, channels and configuration; imaging peak from
  `camera.imaging_gpu_gb` or the image size) must fit `camera.engine_pool_gb`. With the validation's settings it
  gives 14.05 / 12.20 / 10.76 GB at 3122 / 2357 / 1507 px, above every measured high-water. Otherwise
  `camera.budget_check: refuse` (default) stops the run at once with the numbers ("camera GPU budget ...":
  float32 at 61776 x 48 needs 16.3 GB); `warn` logs `CAMERA_BUDGET` and goes on; `off` skips the check.
- device: the pool limit + 0.51 GB of context + 0.25 GB of cuFINUFFT outside the pool + `camera.zest_gpu_gb` (2.5)
  (+ `products_pool_gb` + 0.76 GB when the products engine shares the GPU) must leave 0.5 GB of the GPU free: a
  `CAMERA_BUDGET` warning otherwise (the daemon's share is a typical value, not a limit), naming
  `engine_pool_gb`. Defaults: 16.26 of 16.89 GB; `engine_pool_gb: 14` warns (17.26).
- host: the lane's host ring against MemAvailable: a warning.

## 8. Latency

A snapshot is decided when its block's 6th snapshot plus 12 more have arrived: 2-3 min after it arrived at a
10-s cadence, plus prep (~2 s), peel (~0.3 s), the flagger update (~1.5-6 s per block) and imaging + archive
(~1 s). The metrics give the measured values: `latency_s` in `QA/<band>MHz-camera-metrics.json` (median, p90,
max of `latency` = archived - arrival and of each step: arrival -> prepped -> peeled -> pushed -> decided ->
imaged -> archived), `stage_s` (`gpu:peel`, `gpu:flag_window`, `gpu:flag_timestep`, `gpu:flag_persist`,
`gpu:flag_lane`, `gpu:flag_bins`, `gpu:flag_push`, `gpu:image`, `gpu:interval`, `gpu:hour`,
`gpu:two_stage_aoflag`, `gpu:two_stage_qa`, `gpu:two_stage_products`, `cpu:prep`, `cpu:archive`, `cpu:movie`; synchronised wall
times of GPU-bound steps), `memory_high_water_GB` (`device_used_GB` = cudaMemGetInfo of every process on the
stream GPU, `stream_pool_GB`, `flagger_device_GB`, `flagger_host_GB`, `products_*`). The run summary
(`gsi camera --summary FILE`, also logged) has the per-hour latency and GPU seconds.

## 9. Configuration (`pipeline.yaml`)

```yaml
mode: camera                 # default: hour
camera:                      # every key optional; defaults = UNIFORM flagger, replay at real time
  block: 6
  window: 120
  lookahead: 12
  past_bins: 10
  history: 359
  persist_frac: 0.90
  lane: full                 # full | binned | off
  lane_frac: 0.95
  store: float16             # float16 | float32
  first_block: 0             # snapshots in the stream's first block (0 = full); replays aligned to an emulation
  flagger_mem_gb: 1.0
  row_batch: 1024            # memory knobs only (masks unchanged; section 7)
  lane_mem_gb: 1.0
  kernels_module: ""         # "" = ttcalx_imager.aoflag_gpu of the imager venv
  kernels_pin: ""            # prefix of aoflag_gpu.source_sha256() (TTCalX v0.6.0: 50a2d88b1af0)
  source: replay             # replay | stream
  manifest: ""               # replay: one input per line ("" = date / lst_hours under data_root)
  cadence: realtime          # realtime | asap | speed factor ("4")
  interval_products: true
  hour_products: true
  products_gpu: -1           # -1 = the stream's GPU (refused unless allow_shared_gpu; the template: 1)
  allow_shared_gpu: false    # both engines on one GPU: only on a GPU that holds both pools
  products_device_cache: false
  engine_pool_gb: 13.0       # the stream engine's CuPy pool limit (section 7)
  products_pool_gb: 10.0
  budget_check: refuse       # refuse | warn | off (section 7)
  imaging_gpu_gb: 0          # snapshot imaging's GPU peak; 0 = from the band's image size
  zest_gpu_gb: 2.5           # the zest daemon's typical GPU use
  qa_window: 360
  qa_min_history: 30
  movie_scale: trailing      # trailing | frame
  movie_window: 60
  two_stage: false           # off by default; true: hour mode's 10-min / 1-h images at each hour end (section 1)
  two_stage_qa: exact        # exact | camera (section 5)
  store_dir: ""              # "" = v3.spill_dirs[0]
  keep_store: false
```

Camera mode needs the v3 in-memory path: `layout: lst`, `snapshot_phase_centre: lst`, `imaging.imager: ttcalx`,
`v3.peel_io` / `snapshot_io: shm`, `v3.hour_source: memory`, `v3.aoflag: off`, `v3.archive: none` (checked at
load, `ConfigError`). The TTCalX imager venv needs `ttcalx_imager` >= 0.6.0 (`camera_flag`,
`aoflag_gpu.flag_window_amp`). Template: `deploy/config-lst-v6-camera-template/` (disabled by default).

Bad antennas: `cal.badants` for the band and hour if set, else one MNC anthealth lookup per LST hour (at its
first snapshot) with `env.badants_python` (default `<env.dev_env>/bin/python`; the template sets the deployment
python, as the v5.2 templates). A failed or empty lookup is logged as a warning and the hour runs with no bad
antennas; the list's source and the lookup's details are in provenance `v3.bad_antennas`. `do_badants: false`
turns the lookup off.

## 10. Running

```bash
# one band on this node: stream on GPU 0, products on GPU 1, replaying a manifest at real time
gsi camera --config <cfg dir> --band 55 --gpu 0 --products-gpu 1 --manifest inputs55.txt --cadence realtime \
    --summary /path/summary55.json
# the same through the launcher directly (environment, CPU pinning to 0-23, log under <output_root>/_logs/...)
workers/run_camera.sh 0 <cfg dir> 55 --products-gpu 1 --manifest inputs55.txt --cadence asap
```

Set `CASARCFILES` as production does (`source deploy/nightly/gsi_env.sh`): without casacore's measures tables the
rotations lose precision and the products move off hour mode's (section 12; the worker logs `CAMERA_MEASURES`).
`--cadence asap` replays as fast as the worker goes (validation); `realtime` releases each snapshot at its own
time offset (10 s apart); a number is a speed factor. One process per band; several bands = several processes
(GPUs permitting). Stop: SIGTERM to the worker (`kill <pid>`) is graceful -- no new inputs, the snapshots in
flight are decided with the look-ahead there is, imaged and archived, and the products of complete intervals and
hours are made (the last, partial hour gets its products too, as at the end of a replay); Ctrl-C stops at once
(the archived snapshots stay, the unfinished hour has no hour products). `gsi camera` becomes `run_camera.sh`
and the launcher becomes the worker (exec, one pid), so SIGTERM to any of them is the worker's; the log's `tee`
ignores TERM / INT / HUP and keeps writing until the worker exits.

**Stream source.** `camera.source: stream` is the interface of a direct recorder feed (`camera.source.StreamSource`:
yield one `Arrival(path, stamp, obs_time, arrival)` per snapshot in time order as soon as it is complete, with a
path the staging reads, e.g. an MS directory on node-local storage; never block longer than one snapshot
interval). Not implemented yet; today's input is `replay`.

## 11. Failure behaviour

- Input with no data / prep failure / peel failure: skipped before the flagger (listed in provenance
  `hour.skipped_inputs`); the stream goes on.
- Late or duplicate input (an observation time not after every earlier one): dropped before staging
  (`CAMERA_LATE`; in `skipped_inputs` unless its hour has ended).
- The flagger refuses a snapshot (another row layout or channel count, the wrong stem in the slot): skipped
  (`CAMERA_PUSH_REFUSED`, `skipped_inputs`), the flagger untouched. A GPU out of memory in the flagger is retried
  once in the engine after freeing the cached memory (TTCalX's failure-safe push: nothing is appended twice and no
  decision is lost). Another error after the snapshot was appended: it stays in flight and is decided with the next
  push (`CAMERA_PUSH_ERROR`). `MAX_PUSH_ERRORS` (3) failures in a row stop the run.
  The stream engine's budget assumes the stream GPU to itself: in the final-round real-time replay another user's
  job took 4.4 GB of the stream GPU, three pushes in a row ran out of memory 20 s apart and the run stopped
  (`CAMERA_STOP`, the hour incomplete). Give camera mode its GPUs exclusively (e.g. CUDA exclusive-process mode or
  a node reservation); a longer back-off before `MAX_PUSH_ERRORS` would only help with short-lived neighbours.
- Imaging failure of a decided snapshot: made once more (the engine keeps its mask until the image is done), then
  left out of the products (`hour.failed_after_flagger`; its mask freed, `camera_drop`). Any exception in the
  imaging step (e.g. ENOSPC creating its work directory) gives the slot back and skips the snapshot's place in the
  archive order, so later snapshots are never held up.
- Products failure: the products engine is restarted after a death, a timeout or a GPU out of memory and the
  request made once more (`CAMERA_PRODUCTS_RETRY`; `products_engine_restarts` in the run summary; at most 3
  restarts in a row). A failure after that is logged and in provenance `hour.errors`. Each hour-end step (QA
  files, 1-h products, movie, two-stage, metrics, provenance) runs on its own and the hour's bookkeeping always
  ends it; the record file is kept when the hour has errors.
- Stream engine death, timeout or fatal CUDA error, or a failed input source: the run stops (`CAMERA_STOP` in the
  log); the flagger's GPU state cannot be rebuilt. The snapshots in flight (pushed, never decided) are failed;
  every hour not ended yet is incomplete: no 10-min or 1-h images are made from part of it under hour mode's
  names, the intervals already made are moved to `camera/incomplete/<UTC time>/`, its record file is kept, and
  provenance says `status: incomplete` with the reason and the in-flight stems (`CAMERA_HOUR_INCOMPLETE`). Hours
  that ended before are unchanged. Restart `gsi camera` (the flagger starts cold: its first 2 min decide with a
  shorter history, as at any stream start).
- Restart in the middle of an hour (or after a crash): when the new run begins that band-hour, the earlier run's
  record file is replaced (`CAMERA_STALE_STORE`) and its camera 10-min / 1-h images are moved to
  `camera/superseded/<UTC time>/` (`CAMERA_STALE_PRODUCTS`), so the hour's camera products are the new run's,
  made from the snapshots it has (as hour mode on the same inputs); the earlier run's snapshots stay. If a live
  process on the node still writes that record file (another worker of the band), the run stops instead.
  Two-stage products of the earlier run in `I/`, `V/` are not moved (they are replaced at the hour end where the
  names agree).
- Two-stage buffer without room in /dev/shm or more than 380 snapshots in an hour: no archive products for that
  hour (`hour.two_stage.error`). A buffer of an hour that did not end is removed at teardown, and those of a
  crashed worker when the next slot ring starts (`slots.cleanup_stale`).
- Both engines on one GPU (`camera.products_gpu` -1 or the stream's GPU): refused at start unless
  `camera.allow_shared_gpu: true`.
- The stream's first block, when partial (`first_block`), gets no hour-so-far lane (its span would be 1-5
  snapshots); the window, timestep and persistence parts still decide it.
- Outputs are keyed by (`date`, LST hour) as in hour mode: a stream longer than a sidereal day writes the same LST
  hour's directory again (use one `date` / `run_label` per night; the camera images of the earlier day are moved
  to `camera/superseded/`).

## 12. Validation and tests

GPU validation (2026-12-03, replays of real band-hours on A4000s, independent verification in
`/lustre/nkosogor/v6/verify/REPORT.md`): flags against the UNIFORM emulation 6.6e-6 to 2.3e-5 of the samples
(55 MHz 2.0e-4), `store_overflow` 0 in every band, the 10-min names hour mode's, latency median 152 s (p90 177 s)
at 55 MHz in real time, ~1.7 GPU-s per snapshot for peel + flag + image (2.5-3.6 with the products); the GPU
memory high-waters of section 7. Two-stage at 82 MHz against regular hour mode (final round, below): at the rerun
floor.

**casacore measures data.** casacore finds its leap-second and IERS tables through `CASARCFILES` (production:
`deploy/nightly/gsi_env.sh`) or `~/.casarc`. Without them it prints "Cannot read leap second table TAI_UTC"
(SEVERE) once per process and goes on with less precision, and the prep's uvw and the records' rotations differ
slightly from production's. The validation replays before the final round ran without it: their dirty 1-h images
were 2e-4 to 2.4e-3 of the noise rms from hour mode's (the rerun floor is ~1e-6), which CLEAN amplified to the
two-stage 1-h differences of 0.002-0.04 (up to 49 sigma at the brightest source of the Taper Robust-0.75 image,
the pixel where a rerun of hour mode with bit-identical dirty images already differs by 5 sigma). With
`CASARCFILES` set, two-stage equals hour mode at the floor (below). The camera worker logs `CAMERA_MEASURES` at
start when casacore would find no tables (`casarc.measures_directory`; the run summary has `measures_directory`).

CPU tests (no GPU): TTCalX `tests/test_camera_flag.py` (bookkeeping against the reference emulation; failures
while appending or deciding leave a stream equal to an uninterrupted one), gsi `tests/test_camera_config.py`,
`test_camera_units.py` (sources, LST hours / intervals, causal and hour-relative QA, interval remakes for QA,
`HourBook.stop`, the sequencer, the products queue's priorities, movie scale, metrics), `test_camera_records.py`
(camera records), `test_camera_engine.py` (the engine's camera ops: refused inputs and out-of-memory retries in
`camera_push`, masks kept until imaged, `camera_vqa` with the whole-hour mask), `test_camera_worker.py` (the
whole worker with the fake engine: two LST hours, 10-min and 1-h products, QA order, records, two-stage and its
QA, a failed peel; causal and hour QA that disagree end with the products of a run given hour mode's decision
from the start; the failure paths of section 11: ENOSPC before imaging, failed products, a products-engine death,
a stream-engine death in an hour, refused / out-of-memory pushes, late and duplicate inputs, a restart's stale
files, a live writer, shared GPUs, interval remakes, the launcher's SIGTERM).

**Final round** (the code of this branch and TTCalX v0.6.0, lwacalim01, 2026-12-03,
`CASARCFILES` set; `/lustre/nkosogor/v6/validation/results/SUMMARY.md`):

- 82 MHz two-stage, as fast as possible (2026-12-02 05h + 06h), 06h against regular hour mode (camB `82_reg`):
  `QA/pilot_qa_rejected.txt` and `snapshot_qa_82MHz.csv` hold hour mode's 8 rejections (same rows, header, index,
  times, `flagged`, file names; the rms values 1.7e-3 apart (median), the statistic path of section 5); 1-h I
  median 5e-4, worst 5.0e-3 (Taper Robust-0.75, the rerun's own 5-sigma pixel; dirty images 1e-6 to 1.2e-5 of the
  noise), 10-min I median 6e-4, worst 9e-4, V 1-h and 10-min < 1e-4; floor (hour-mode rerun) 4e-4, worst 4.8e-3.
  Real-time requests waited at most 55 s for a first-made interval (behind one 1-h product step) and 70 s for an
  end-of-hour remake queued behind two other remakes (fix3: 230 s). Steps: camera 1-h products 59-85 s, two-stage
  10-min 12-13 s, 1-h 59-85 s, QA 6 s, AOFlagger 5 s; two-stage 393-436 s per band-hour.
- 73 MHz (camera, no two-stage; 2026-12-02 05h + 06h): `store_overflow` 0, flags against the UNIFORM emulation
  2.27e-5 of the samples (as v1), QA 4 rejections = the regular run's and the emulation's, products equal to v1's.
