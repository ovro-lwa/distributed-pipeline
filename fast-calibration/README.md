# fast-calibration

Fast replacement for the OVRO-LWA daily CASA calibration pipeline
(`ovro-lwa-calibration-pipeline/calibration_master.py`).  It produces the same products (bandpass
table `.B`, flagged table `.B.flagged`, delay diagnostic `.K`, QA images and plots) in the same
output tree, with gains equal to CASA's within their errors, in minutes instead of ~3 hours.

The production code is vendored in `vendor/ovro_lwa_calibration_pipeline` (GitHub
ovro-lwa/ovro-lwa-calibration-pipeline main 75517ff plus the production server's local edits in
`vendor/production_local_edits.patch`) and reused for everything that is not slow: configuration,
observation metadata and output tree, bad-antenna lookup, source selection and flux models, the
`.B.flagged` logic and plots, delay diagnostics and QA.  Only the slow CASA steps are replaced.
`SPEC.md` lists exactly what is reproduced and how it was checked.

## Mapping to the production steps

| production step | production implementation | here |
|---|---|---|
| 1 concat + FIELD_ID + chgcentre | CASA `concat` of 90 files, chgcentre | `prepare`: one MS per subband (TaQL), same `set_phase_center`, read once into a `data.SubbandData` directory |
| 1 antenna flags | MNC + config lists, `flagdata` | `flagging`: same list rule (MNC helper with several interpreters), numpy flags |
| 1 AOFlagger | executable on the full-band MS | `aoflag_worker`: same strategy through AOFlagger's Python bindings on each subband's data, 15 in parallel (bitwise the same flags) |
| 2 sky model | `add_sky_model.main` + `ft` | production `add_sky_model.main(apply_model=False)` + `model.predict` |
| 3 bandpass | CASA `bandpass` (98 min) | `solvedata` (CASA's model division and time averaging) + `gpu_bandpass` (CASA iteration scheme, all SPWs batched per channel on the GPU, `gpu_worker`); `bandpass` + `cpu_kernels` CPU path; `caltable` |
| 3 `.B.flagged` | `run_bandpass_flagging` | unchanged production function; its plots drawn in parallel in the background |
| 3 applycal | CASA `applycal` | `applycal`: the `data.SubbandData` directories calibrated in place (numba), optionally calibrated MSs |
| 4 delay K | CASA `gaincal` | `delay` (replica of gaincal K), concurrent with imaging |
| 5 imaging | 7 serial WSClean runs | `imaging` (GPU imager, one process per GPU) |
| 6 QA | `qa.run_qa` | `qa` (production QA, per-image work in parallel) |

Two processes and environments are involved: the pipeline runs in the CASA environment
(`py38_orca_nkosogor`); the GPU bandpass solver (`gpu_worker`) and the imager run in a CuPy
environment (`--gpu-python`, e.g. the gsi venv).  Data pass between them as `.npy` files on the RAM
disk (`--scratch-dir`).

## Deploying and running

Deploy a commit, not a working tree, so that every run is traceable: `git archive` writes the commit
hash into `ovro_fastcal/_version.py` (export-subst), the pipeline logs it at start and records it in
the run record.

```
git archive <commit> fast-calibration | ssh <node> "mkdir -p <dir> && tar -x -C <dir>"
```

In the `py38_orca_nkosogor` environment (CASA 6.5, python-casacore, AOFlagger, chgcentre):

```
PYTHONPATH=<dir>/fast-calibration/src taskset -c 0-23 nice -n 10 python -m ovro_fastcal <input_dir> \
    --output-dir <parent_output_dir> --scratch-dir /dev/shm/fastcal \
    --gpu-python /opt/devel/pipeline/gsi-v5/venv/bin/python --gpu-device 0,1 --gpus 0,1 --cpus 0-23 \
    --gpu-cache-dir <persistent dir> \
    [--replay-production-badants <production log> | --badants-python <py>[,<py>...] | --bad-antennas <list>] \
    [--run-record <file.json>] [--no_move_results] [--keep-scratch] [--write-calibrated-ms]
```

Environment: the vendored production code imports `tqdm`, which the CASA environment does not
provide; on the calim nodes it is installed in the user site (`~/.local`).  When HOME is redirected
(e.g. to a scratch directory because the home quota is full), set `PYTHONUSERBASE=$OLDHOME/.local` or
install tqdm.  Site defaults (interpreters, scratch and archive directories) are in
`ovro_fastcal/site_config.py` (also settable through `OVRO_FASTCAL_*` environment variables).

Measures data: the imager (python-casacore in the GPU environment) reads casacore's measures (IERS,
leap seconds) through `--casarc`.  By default the pipeline writes `<scratch-dir>/casarc` with
`measures.directory: /opt/measures` (`site_config.MEASURES_DIRECTORY`), the directory production's
WSClean and chgcentre use (their casacore 3.5 in /opt/lib has it compiled in; production's
environment sets no casarc).  The CASA environment's own casadata (IERS ending 2023-11) is stale and
moved Cyg A by up to 1.1" in the 64-82 MHz images; it is still what production's CASA tasks (and
the same tasks here) use.

Run record: a JSON file outside the result tree (default `<scratch-dir>/<run>_fastcal_run.json`,
`--run-record` to choose) with the code commit, input and working directory, step wall times, the bad
antennas and where they came from.  The scratch run directory (`<scratch-dir>/<YYYYmmdd_HHMMSS>_<random>`)
is unique per run.

### Bad antennas: live lookup (default) and production replay

Production combines the live MNC `anthealth` answer with `ADDITIONAL_BAD_ANTENNAS` (lookup failed:
ADDITIONAL only; lookup returned nothing: FALLBACK list).  Production runs the lookup in the
`development` env, whose etcd configuration names a host that no longer resolves, so since
2026-11-28 production has flagged only ADDITIONAL [29, 37, 41, 42, 56, 92].

* Default: the lookup is tried with the `deployment` env first, then `development`
  (`--badants-python` changes the list); the first answer is used, with production's combination
  rule.  This flags the antennas that are actually bad (2026-12-02 02:09: 57), so the products differ
  from production's whenever production's lookup failed.
* **To reproduce production's products, use `--replay-production-badants <log>`** with the log of the
  production run (e.g. `/fast/pipeline/calibration/logs/calib_lst_2026-12-02_0209_main.log`).  The
  list is taken from the outcome production logged (lookup failed: ADDITIONAL; lookup returned
  nothing: FALLBACK; checked against its "Total antennas being flagged" count); no lookup is run.
  The production log's lines of the lookup are re-logged verbatim, so that the QA report's run
  summary (which quotes ERROR:/WARNING: lines of the log) is production's.
  Production does not log the list itself when its lookup succeeds; that case is refused, and
  `--bad-antennas <list>` gives the list explicitly.  All validation results below are replay runs.

The log and the run record name the source of the list (the interpreter that answered, "fallback",
the production log replayed, or `--bad-antennas`).

### Other modes

Start on arrival (instead of waiting for the scheduler to stage the files): `<input_dir>` is then
the staging directory, and each subband is staged and prepared as soon as its 6 files are complete
in the archive (same file choice as `run_daily_cal_lst.select_files`):

```
... python -m ovro_fastcal <staging_dir> --watch --date 2026-12-02 --t0 02:09:00 \
    [--slow-dir /lustre/pipeline/slow] [--poll-seconds 2] [--stable-polls 2] [--arrival-timeout 3600] ...
```

AOFlagger runs through its Python bindings in `--aoflagger-python` (default: the `development`
env, AOFlagger 3.2.1); `--aoflagger-python ''` runs the `aoflagger` executable on each subband MS
instead (same flags, ~40 s slower).  `--aoflagger-threads` (default 2) is the number of processes
(executable: threads) per subband.  `--imager-cpus 0-15` gives the imager a fixed share of
`--cpus` and moves the delay step, QA and plot workers to the rest (measured: no gain on
lwacalim01, so off by default).

Rerun everything after the preparation (e.g. after a solver or QA change) from a `--keep-scratch`
run: `--from-stage solve --resume-scratch <scratch-dir>/<run>` (the subband data are restored to
their state before applycal; the scratch directory is kept).

`--solver cpu` runs the same CASA-replica solve with numba on the CPU, one worker per subband,
instead of on the GPU (`--solver gpu`, default).

`<input_dir>` holds the 90 calibration MSs as staged by `run_daily_cal_lst.py`.  Results go to
`<parent_output_dir>/<date>/<LST>h/successful/<stamp>/{tables,QA,ms}` as in production.  The
scratch directory needs ~6.5 GB per subband (subband MS, its data directory and the solve inputs;
RAM disk recommended; ~100 GB for a run).

### Determinism

The GPU solve sums chi2, gradients and Hessians with floating-point atomics whose order varies from
run to run, and CASA's unconverged iteration amplifies such rounding differences in low-SNR channels:
two runs on the same input differ by a few hundredths of PARAMERR in the gains (2026-12-02: max
0.028 sigma with the earlier per-integration solve; the four runs of the final solve on the main
input differ from CASA by at most 0.011-0.026 sigma), with an occasional SNR flag flip possible at
the threshold.  The CPU solver (`--solver cpu`) is
deterministic.  A deterministic GPU mode (ordered reductions) is not implemented.

## Tests

```
PYTHONPATH=fast-calibration/src python -m pytest fast-calibration/tests
```

Unit tests use synthetic data (solve data: model division, time averaging, solution time; solver:
known gains, SNR and minblperant rules; refant choice across SPWs, alternates, SPWs without a
candidate; model prediction; caltable write/read round trip; applycal; validator gates).
`tests/test_casa_fixture.py` is a regression test against CASA itself: a real-data subset (55 MHz,
antennas 0-23, 8 channels, 6 integrations, with flags) solved by CASA 6.5.5 `bandpass` with the
production parameters, once with the refant usable and once with it flagged
(`tests/fixtures/make_casa_fixture.py` rebuilds it in the CASA environment); the fast CPU path must
reproduce CASA's FLAG exactly, CPARAM, PARAMERR and SNR to 1e-4, TIME and ANTENNA2.
`tests/test_gpu_bandpass.py` (GPU environment) checks the GPU solve against the CPU replica.
`tests/integration/compare_bandpass.py` compares a fast table with a per-subband CASA table.

## Validation

`python -m ovro_fastcal.validate REF CAND [--json out.json] [--plots DIR]` compares a candidate result
directory with a CASA reference (production layout) and prints PASS/FAIL per criterion; thresholds
and their noise justification are at the top of `validate.py`.  The candidate solves the same data
as the reference, so the gains are compared in units of the reference PARAMERR with gates far below
noise (p99 < 0.5, max < 3, none > 5), plus: the array-wide amplitude/phase offset per channel (median
over antennas in units of its error, < 5), PARAMERR bias per SPW (< 0.2 %), solution TIME (< 1 ms) and
ANTENNA2 per SPW, raw `.B` flag disagreements only at the SNR threshold, the delay table, QA images,
CSVs and PDFs (page count, words apart from numbers), the flag-version tables (bitwise) and the
result file tree.

Results (2026-12-02 production vs fast, same input files, production's bad-antenna list: its MNC
lookup failed, ADDITIONAL list [29, 37, 41, 42, 56, 92]; runs deployed with `git archive` of commit
26665692f0 (main) and 1e42664eb7 (backup; it differs from 26665692f0 only by a 9-line imager timing
change that leaves the images identical to rounding), the commit recorded in the run log and run
record; the runs used the lookup-based replay of that commit, which gives the same list as the
log-based `--replay-production-badants <log>` of the current code).  z is |g_fast - g_CASA| in units
of the CASA PARAMERR after removing the phase common to all antennas per channel and polarisation:

| | main 02:09 `.B` | main `.B.flagged` | backup 03:09 `.B` | backup `.B.flagged` |
|---|---|---|---|---|
| z (reference PARAMERR units) p99 / max | 5.4e-4 / 0.026 | 5.3e-4 / 0.0048 | 5.3e-4 / 0.0076 | 5.1e-4 / 0.0039 |
| solutions with z > 3 / z > 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| largest array-wide channel offset (sigma) | 0.088 | 0.021 | 0.020 | 0.020 |
| PARAMERR bias, worst SPW | 4e-7 | 4e-7 | 3e-7 | 4e-7 |
| raw max z (no common-phase alignment) | 0.10 | 0.006 | 0.008 | 0.004 |
| flag disagreements (of 2 027 520) | 0 | 1 | 0 | 1 |
| solution TIME difference | 62 us | 62 us | 49 us | 49 us |
| ANTENNA2 (refant used per SPW) | identical | identical | identical | identical |

The median amplitude ratio of every channel is 1.0000 (e.g. 27.16 MHz spw 1 ch 191 and 21.92 MHz
spw 0 ch 164, and the same quorum flags in `.B.flagged`).  The raw max z of main `.B` (0.10 here,
0.17 in an independent rerun of the same commit) is the refant phase in spw 0 ch 41: a common phase
of all antennas, removed by the alignment.  Raw `.B` flags differ in 0-1 solutions, at the SNR = 3
edge and from run to run (GPU summation order); `.B.flagged` differs in 1 solution per input, from
production's threshold logic applied to gains that differ at 1e-5.  The TIME
difference is CASA's own rounding scale: the aggregate sums ~5e9 s x weight over 61 776 baselines in
double precision (the CASA fixture's TIME is identical).

All 49 criteria PASS for both inputs, including: CASA applycal of the fast tables, K delays (|dtau|
p99 0.0017 ns, identical flags), QA image geometry, Cyg A / Cas A fluxes within 2 % or 1 sigma (48
image measurements, 240 CSV rows), image noise within 5 % of production's (worst: main 4.4 %, a
Cas A scintillation snapshot; backup 1.4 %), CSV noise within 0.07 %, the result tree (723 files),
both flag versions (flagdata_1, applycal_1) bitwise identical, and the two QA PDFs (page count and
text apart from numbers).  A separate comparison script (python-casacore reads of both tables, no
shared code) gives the same z, flag and TIME numbers.

CASA fixture (`tests/test_casa_fixture.py`, CASA 6.5.5 on a real-data subset, refant usable and
flagged): CPARAM within 6e-6 relative (7e-5 PARAMERR), PARAMERR within 4e-6, FLAG, SNR flags,
ANTENNA2 (including CASA's alternate refant) and TIME identical.

Before this solve-data fix (commit 1330b85 runs prod0209_r / back0309_d, per-integration solve on
raw V with an empirical PARAMERR) the same comparison gave: main `.B` max z 59 (n > 3: 693, n > 5:
147), `.B.flagged` max z 7.2 (n > 3: 144) with array-wide offsets in the first-solved channels
(27.16 MHz spw 1 ch 191: amplitude -3.6 %, which flipped that channel's quorum flag in `.B.flagged`;
21.92 MHz spw 0 ch 164: +2.2 %); PARAMERR biased by -0.2 ... +0.7 % per SPW, 365 (main) and 198
(backup) raw `.B` flag flips at SNR ~3, solution TIME off by 103 ms (main) and 6 ms (backup).

With the live MNC list (default lookup, `deployment` env: 57 antennas for 2026-12-02 02:09; run of
commit 26665692f0, 3:08) the products differ from the replay run by design: 120 instead of 51
antenna-polarisations without any solution in `.B.flagged` (raw `.B`: 114 instead of 22; flagged
solutions 19.3 % instead of 10.7 %).  On the solutions present in both, the gains change by a median
0.15 sigma (p99 0.95 sigma, combined errors), median amplitude ratio 1.000-1.004 per SPW (largest
at the highest SPWs).  QA: Cyg A / Cas A beam-corrected fluxes change by -0.9 to +1.5 % and -0.5 to
+1.7 %, spectrum-image rms by -0.4 to +4 % (Cyg A) and +0.4 to +16 % (Cas A), full-sky image rms by
-13 to +10 % (fewer baselines).

Image noise, worst case (main, Cas A scintillation snapshot t0004, +4.4 % in `QA.image_noise`): the
pixel values agree with WSClean's to 0.04-0.2 Jy (noise ~11 Jy, Cas A sidelobes up to ~4.5 kJy)
everywhere except near the image edge: the excess is confined to radii > 230 pixels of the 512-pixel
image (rms ratio 1.05 at 230-256 px, up to 1.37 in the corners), where the validator's noise region
(everything outside 3 beams of Cas A) lies.  It is an edge (aliasing / gridding-correction)
difference of the small-inversion imager, not CLEAN component placement: these snapshots clean 100
components with mgain 0.85 and no auto-threshold, and the restored beams agree to 5e-5.

Wall time (lwacalim01, 2 x A4000, cores 0-23; production 178 min):

| step | main 02:09 | backup 03:09 |
|---|---|---|
| 1 preparation (per subband: build 8, chgcentre 10, read 5, AOFlagger 62, export 3; 15 in parallel; bad-antenna lookup overlapped) | 90 | 97 |
| 2 sky model | 0.6 | 0.4 |
| 3 bandpass solve (GPU, CASA scheme on the averaged V/M) / table / .B.flagged | 10.7 / 0.1 / 3.4 | 10.3 / 0.1 / 3.0 |
| 3 applycal (incl. the imager's Stokes-I set) | 6.7 | 7.5 |
| 4 delay (concurrent with imaging) | 11 | 14 |
| 5 imaging (2 GPUs) | 102 | 98 |
| 6 QA after imaging | 8.4 | 8.1 |
| total (incl. start-up) | 224 (3:44) | 226 (3:46) |

The node ran other GPU and CPU jobs between these runs; runs of the same code on the same input
took 3:44-4:11.

With `--watch` (replay of the 2026-12-02 main archive arrival from the real file mtimes, t0 = 02:09:00,
every file final 94 s after t0, 2-s polls; commit 26665692f0, production's bad-antenna list) all
subbands are ready at t0 + 102 s, prepared at t0 + 195 s, and the products are complete at
t0 + 333 s (production starts staging at t0 + 749 s).  Its tables validate like the staged run
(`.B` max z 0.023, no flag disagreements, file tree identical).

`validate --only B,B.flagged,K,QA,inventory,flagversions,pdf` restricts the comparison to some
sections.
