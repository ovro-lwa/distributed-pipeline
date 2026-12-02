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
| 3 bandpass | CASA `bandpass` (98 min) | `solvedata` + `gpu_bandpass` (CASA iteration scheme, all SPWs batched per channel on the GPU, `gpu_worker`); `bandpass` + `cpu_kernels` CPU fallback; `caltable` |
| 3 `.B.flagged` | `run_bandpass_flagging` | unchanged production function; its plots drawn in parallel in the background |
| 3 applycal | CASA `applycal` | `applycal`: the `data.SubbandData` directories calibrated in place (numba), optionally calibrated MSs |
| 4 delay K | CASA `gaincal` | `delay` (replica of gaincal K), concurrent with imaging |
| 5 imaging | 7 serial WSClean runs | `imaging` (GPU imager, one process per GPU) |
| 6 QA | `qa.run_qa` | `qa` (production QA, per-image work in parallel) |

Two processes and environments are involved: the pipeline runs in the CASA environment
(`py38_orca_nkosogor`); the GPU bandpass solver (`gpu_worker`) and the imager run in a CuPy
environment (`--gpu-python`, e.g. the gsi venv).  Data pass between them as `.npy` files on the RAM
disk (`--scratch-dir`).

## Running

In the `py38_orca_nkosogor` environment (CASA 6.5, python-casacore, AOFlagger, chgcentre):

```
PYTHONPATH=fast-calibration/src taskset -c 0-23 nice -n 10 python -m ovro_fastcal <input_dir> \
    --output-dir <parent_output_dir> --scratch-dir /dev/shm/fastcal \
    --gpu-python /opt/devel/pipeline/gsi-v5/venv/bin/python --gpu-device 0,1 --gpus 0,1 --cpus 0-23 \
    --gpu-cache-dir <persistent dir> --casarc /opt/devel/pipeline/gsi-v2/casarc \
    [--badants-python <py>[,<py>...] | --bad-antennas 29,37,41,42,56,92] \
    [--no_move_results] [--keep-scratch] [--write-calibrated-ms]
```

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
run: `--from-stage solve --resume-scratch <scratch-dir>/<stamp>` (the subband data are restored to
their state before applycal; the scratch directory is kept).

`--solver cpu` runs the CASA-replica solver with numba on the CPU (about 10 min); `--gpu-mode
converged` minimises chi2 to convergence instead of following CASA's iteration scheme (differs from
CASA by up to a few sigma on some solutions; not the default).

`<input_dir>` holds the 90 calibration MSs as staged by `run_daily_cal_lst.py`.  Results go to
`<parent_output_dir>/<date>/<LST>h/successful/<stamp>/{tables,QA,ms}` as in production.  The
scratch directory needs ~6 GB per subband (subband MS, its data directory and the solve inputs; RAM
disk recommended).

Bad antennas: production combines the live MNC `anthealth` answer with `ADDITIONAL_BAD_ANTENNAS`
(MNC failure: ADDITIONAL only).  Production's helper runs in the `development` env, whose
etcd configuration names the old etcd host, so since 2026-11-28 production has flagged only
ADDITIONAL [29, 37, 41, 42, 56, 92].  `--badants-python` (default: `deployment` env, then
`development`) uses the first interpreter that answers; the `deployment` env answers (57 antennas
for 2026-12-02 02:09).  HOME of the helper points to the scratch directory (astropy cache).
`--badants-python /opt/devel/pipeline/envs/development/bin/python` replays production's current
behaviour; `--bad-antennas` replaces the lookup with a fixed list for reproducible reruns.

## Tests

```
PYTHONPATH=fast-calibration/src python -m pytest fast-calibration/tests
```

Unit tests use synthetic data (solver: known gains, refant convention, SNR and minblperant rules;
model prediction; caltable write/read round trip; applycal).  `tests/integration/` compares a run
on a small real-data subset with the production CASA steps on the same subset.

## Validation

`python -m ovro_fastcal.validate REF CAND [--json out.json] [--plots DIR]` compares a candidate result
directory with a CASA reference (production layout) and prints PASS/FAIL per criterion (thresholds at
the top of `validate.py`).

2026-12-02 production results vs fast results (same input files; bad antennas as production:
MNC lookup failed, ADDITIONAL list):

| input | table | gain z p99 | z > 3 | block z p99 | amp bias | flag disagreement | SNR bias |
|---|---|---|---|---|---|---|---|
| main 02:09 UTC | .B | 0.047 | 1.3e-4 | 0.47 | -8e-9 | 1.8e-4 | -0.04 % |
| main 02:09 UTC | .B.flagged | 0.0057 | 2.7e-5 | 0.16 | -7e-9 | 1.2e-4 | -0.04 % |
| backup 03:09 UTC | .B | 0.0036 | 1.3e-5 | 0.063 | -2e-8 | 9.8e-5 | -0.5 % |
| backup 03:09 UTC | .B.flagged | 0.0012 | 0 | 0.025 | -2e-8 | 8.4e-6 | -0.5 % |

All other criteria pass for both inputs (`validate` verdict PASS): no antenna-polarisation flagged in
one table only, CASA applycal of the fast tables, K delays (|dtau| p99 0.0017 ns, identical flags),
QA image geometry, Cyg A / Cas A fluxes within 2 % or 1 sigma (48 image measurements, 240 CSV rows),
image noise within 5 % of production's in every image (worst: main 4.0 %, a Cas A scintillation
snapshot; backup 0.9 %), CSV noise within 0.1 %, and the result tree (723 files, same names).  The
post-AOFlagger flag version (flags.applycal_1, every visibility of the concatenated MS) is bitwise
identical to production's.

The largest per-channel gain differences (main: median amplitude ratio 0.96-1.02, common phase up to
8.8 deg) occur in 3 of 2880 channels (21.06, 21.92 and 27.16 MHz, the last channel of its subband
where the solve starts from CASA's initial guess), with identical data flags and the refant
unflagged in both tables: low-SNR channels in which CASA's unconverged 6-7 step iteration amplifies
single-precision rounding differences.

With the live MNC list (57 antennas, `deployment` env), the production CASA code run per subband
on 41, 55 and 73 MHz agrees with the fast tables on those SPWs: .B z p99 0.0009, flag disagreement
4e-5; .B.flagged (production flagging of the fast .B with the three CASA SPWs substituted) z p99
0.0010; all criteria pass.  Against production's fallback list (6 antennas) the live list flags 120
instead of 51 antenna-polarisations completely in .B.flagged; on the remaining solutions the gains
change by a median 0.15 sigma (p99 0.9 sigma), amplitude ratio 1.000-1.004 per SPW (largest at
18-27 MHz); Cyg A / Cas A fluxes change by -0.9 to +1.7 %, image rms by 0-16 % (fewer baselines).

Wall time (lwacalim01, 2 x A4000, cores 0-23, otherwise idle; production 178 min):

| step | main 02:09 | backup 03:09 |
|---|---|---|
| 1 preparation (per subband: build 8, chgcentre 10, read 5, AOFlagger 62, export 3; 15 in parallel; bad-antenna lookup overlapped) | 97 | 96 |
| 2 sky model | 0.6 | 0.6 |
| 3 bandpass solve (GPU, CASA iteration scheme) / table / .B.flagged | 14 / 0.1 / 3 | 14 / 0.1 / 3 |
| 3 applycal (incl. the imager's Stokes-I set) | 8 | 8 |
| 4 delay (concurrent with imaging) | 16 | 16 |
| 5 imaging (2 GPUs, ~120 GPU-s each) | 129 | 127 |
| 6 QA after imaging | 8 | 8 |
| total (incl. start-up) | 265 (4:25) | 261 (4:21) |

With `--watch` (replay of the 2026-12-02 main archive arrival, every file final 94 s after t0, 2-s
polls) all subbands are ready at t0 + 101 s, prepared at t0 + 200 s, and the results are complete at
t0 + 367 s; production starts staging at t0 + 749 s.

`validate --only B,B.flagged,K,QA,inventory` restricts the comparison to some sections.
