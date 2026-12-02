# fast-calibration

GPU / multi-core replacement for the OVRO-LWA daily CASA calibration pipeline
(`ovro-lwa-calibration-pipeline/calibration_master.py`). It writes the same products (`.B`,
`.B.flagged`, `.K`, QA images, plots and PDF) in the same output tree, with gains equal to CASA's
within their errors, in about 4 minutes instead of about 3 hours.

Only the slow CASA steps are replaced. Everything else (configuration, output tree, bad-antenna
lookup, sky model, `.B.flagged` logic, QA) is the production code itself, vendored in
`vendor/ovro_lwa_calibration_pipeline` (GitHub main 75517ff plus the server's local edits in
`vendor/production_local_edits.patch`). `SPEC.md` lists what is reproduced and how.

| step | production | here |
|---|---|---|
| prepare | CASA `concat`, chgcentre, `flagdata`, AOFlagger on the full band | one MS per subband, 15 in parallel; AOFlagger through its Python bindings (same flags) |
| bandpass | CASA `bandpass` (98 min) | CASA's algorithm (model division, time averaging, iteration scheme) on the GPU, all SPWs batched |
| applycal | CASA `applycal` | numba, in place |
| delay K | CASA `gaincal` | replica of gaincal K, alongside imaging |
| imaging | 7 serial WSClean runs | GPU imager, one process per GPU |
| QA | `qa.run_qa` | production QA, per-image work in parallel |

## Running

Two environments: the pipeline runs in the CASA environment (`py38_orca_nkosogor`); the GPU solver
and imager run in a CuPy environment given by `--gpu-python`. Deploy a commit, not a working tree,
so the run log and run record name the code version:

```
git archive <commit> fast-calibration | ssh <node> "mkdir -p <dir> && tar -x -C <dir>"

PYTHONPATH=<dir>/fast-calibration/src taskset -c 0-23 nice -n 10 python -m ovro_fastcal <input_dir> \
    --output-dir /fast/pipeline/calibration --scratch-dir /dev/shm/fastcal \
    --gpu-python /opt/devel/pipeline/gsi-v5/venv/bin/python --gpu-device 0,1 --gpus 0,1 --cpus 0-23
```

- `<input_dir>`: the 90 calibration MSs as staged by `run_daily_cal_lst.py`.
- Output: `<output-dir>/<date>/<LST>h/successful/<stamp>/{tables,QA,ms}`, as in production. Keep
  `--output-dir` on local NVMe (`/fast`) and move to Lustre afterwards, as the daily driver does;
  working directly on Lustre more than doubles the run time.
- Scratch: about 100 GB, RAM disk recommended.
- Site defaults (interpreters, directories) are in `ovro_fastcal/site_config.py` or `OVRO_FASTCAL_*`
  environment variables. The vendored code needs `tqdm` (installed in `~/.local` on the calim nodes).

Main options:

| option | effect |
|---|---|
| (default) | bad antennas from the live MNC lookup, `deployment` env first, then `development` |
| `--replay-production-badants <log>` | use the list a production run logged, to reproduce its products |
| `--bad-antennas <list>` | give the list explicitly |
| `--watch --date YYYY-MM-DD --t0 HH:MM:SS` | start on arrival: stage and prepare each subband from `/lustre/pipeline/slow` as soon as its files are complete |
| `--solver cpu` | CPU solve (numba), deterministic |
| `--from-stage solve --resume-scratch <dir>` | rerun from the solve using a `--keep-scratch` run |
| `--no_move_results`, `--keep-scratch`, `--write-calibrated-ms` | as named |

Production's MNC lookup has failed since 2026-11-28: the `development` env's `dsautils` config still
names the old etcd host, so production flags only the ADDITIONAL list. The default lookup here uses
the `deployment` env, which works, so its products differ from production's on those nights.

## Results (2026-12-02, same inputs as production)

| | main 02:09 | backup 03:09 |
|---|---|---|
| wall time (production: 178 min) | 3:47 | 3:38 |
| `.B` / `.B.flagged` max difference, in CASA error units | 0.011 / 0.004 | 0.008 / 0.007 |
| flag disagreements (of 2 027 520) | 0 / 0 | 0 / 1 |
| validator criteria passed | 51 / 51 | 51 / 51 |

Delays agree to 0.002 ns, QA fluxes to 2 %, and the result tree (723 files), flag versions and QA PDFs
match. Stage times: preparation 92 s, solve 12 s, applycal 7 s, imaging 100 s, QA 8 s. Details,
including determinism and the image-noise edge case, are in `VALIDATION.md`.

## Tests and validation

```
PYTHONPATH=fast-calibration/src python -m pytest fast-calibration/tests
python -m ovro_fastcal.validate <production_result> <fast_result> [--json out.json] [--plots DIR]
```

Unit tests use synthetic data. `tests/test_casa_fixture.py` checks the solver against CASA 6.5.5
`bandpass` on a real-data subset (FLAG, ANTENNA2 and TIME exact; CPARAM, PARAMERR, SNR to 1e-4).
`tests/test_gpu_bandpass.py` (GPU environment) checks the GPU solve against the CPU one. The
validator prints PASS/FAIL per criterion; thresholds and their justification are at the top of
`validate.py`.
