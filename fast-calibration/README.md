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
| prepare | CASA `concat`, chgcentre, `flagdata`, AOFlagger on the full band | per subband, 15 in parallel: the input MSs read straight into arrays and rotated there with chgcentre's arithmetic (bit-identical); AOFlagger on the GPU (bit-exact) or through its Python bindings (same flags) |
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
    --gpu-python /opt/devel/pipeline/gsi-v5/venv/bin/python --gpu-device 0,1 --gpus 0,1 --cpus 0-23 \
    --aoflag-gpu-path <TTCalX feature/aoflag-gpu>/python/ttcalx_imager/src --aoflag-gpu-pin 9a22c14
```

- `<input_dir>`: the 90 calibration MSs as staged by `run_daily_cal_lst.py`.
- Output: `<output-dir>/<date>/<LST>h/successful/<stamp>/{tables,QA,ms}`, as in production. Keep
  `--output-dir` on local NVMe (`/fast`) and move to Lustre afterwards, as the daily driver does;
  working directly on Lustre more than doubles the run time.
- Scratch: about 100 GB, RAM disk recommended.
- `run.log` names the code commit and, in its `Configuration:` line, the AOFlagger engine (and why), the
  GPU AOFlagger's kernel path and pin, the preparation path and the full-sky w bins; the run record
  (`--run-record`) keeps the same under `configuration`.
- Site defaults (interpreters, directories) are in `ovro_fastcal/site_config.py` or `OVRO_FASTCAL_*`
  environment variables. The vendored code needs `tqdm` (installed in `~/.local` on the calim nodes).

Main options:

| option | effect |
|---|---|
| (default) | bad antennas from the live MNC lookup, `deployment` env first, then `development` |
| `--replay-production-badants <log>` | use the list a production run logged, to reproduce its products |
| `--bad-antennas <list>` | give the list explicitly |
| `--watch --date YYYY-MM-DD --t0 HH:MM:SS` | start on arrival: stage and prepare each subband from `/lustre/pipeline/slow` as soon as its files are complete |
| `--aoflagger-engine cpu` | AOFlagger through its Python bindings even when a GPU environment is given (below) |
| `--prepare ms` | previous preparation: build each subband MS, run chgcentre on it, read it (same products; preparation ~45 s instead of ~13 s with the GPU AOFlagger) |
| `--uvw-engine measures` | direct preparation without the chgcentre binary: UVW from python-casacore (~2e-12 m from chgcentre's); needs chgcentre's measures data (`/opt/measures`, set for the workers through CASARCFILES) and refuses other data |
| `--fullsky-w-bins N` | w bins of the full-sky images' w-term factorisation (default 6; 1 = the imager before this release, see CHANGELOG.md) |
| `--solver cpu` | CPU solve (numba), deterministic |
| `--from-stage solve --resume-scratch <dir>` | rerun from the solve using a `--keep-scratch` run |
| `--no_move_results`, `--keep-scratch`, `--write-calibrated-ms` | as named |

Beamformer tables: `python -m ovro_fastcal.beamformer <result>/tables/<name>.B.flagged <dest_dir>` writes
one CASA bandpass table per subband, `<stamp>_<band>MHz.bcal` (352 antennas x 192 channels x 2
polarisations, the run's values unchanged), and replaces the set in `<dest_dir>` with it; a table with
fewer than `--min-bands` subbands (default 15) is refused and the current set stays. The `.B.flagged`
holds the full per-channel gains (the bandpass is solved on uncorrected data; the `.K` table is a
diagnostic and is not applied anywhere), so the beamformer needs no other table.

Production's MNC lookup has failed since 2026-11-28: the `development` env's `dsautils` config still
names the old etcd host, so production flags only the ADDITIONAL list. The default lookup here uses
the `deployment` env, which works, so its products differ from production's on those nights.

## AOFlagger on the GPU (`--aoflagger-engine`, default `auto`)

With `auto` the GPU AOFlagger runs when a GPU environment is given: `--gpu-python` and the kernels'
`--aoflag-gpu-path` (or `OVRO_FASTCAL_AOFLAG_GPU_PATH`); otherwise the CPU bindings run, as before. One
flagging server per GPU (`--aoflag-gpus`, default `--gpu-device`) runs in `--gpu-python` for the duration
of the preparation; each subband's data directory goes to a free server through a file queue in the
scratch directory. The kernels are TTCalX's bit-exact port of AOFlagger 3.2.1 with production's strategy
(TTCalX `feature/aoflag-gpu` on v0.5.0, `python/ttcalx_imager/src` on `--aoflag-gpu-path`, or with
`--aoflagger-engine gpu` and no path the GPU Python's own `ttcalx_imager`), called with
`full_mask="keep"` (aoflag_worker's handling of fully flagged baselines).

| option | default | effect |
|---|---|---|
| `--aoflagger-engine` | `auto` | `gpu` / `cpu` force the engine; with the aoflagger executable (`--aoflagger-python ''`) it is always the CPU |
| `--aoflag-gpu-path` | `OVRO_FASTCAL_AOFLAG_GPU_PATH` or `""` | directory with `ttcalx_imager` (TTCalX `python/ttcalx_imager/src`) |
| `--aoflag-gpu-pin` | `OVRO_FASTCAL_AOFLAG_GPU_PIN` or `""` | prefix (>= 7 hex) of the kernels' `source_sha256()` or clean TTCalX commit; other kernels refused |
| `--aoflag-gpu-timeout` | 600 s | a subband's wait for a server (starting servers included) before it runs on the CPU |
| `--aoflag-start-timeout` | 300 s (`OVRO_FASTCAL_AOFLAG_START_TIMEOUT`) | how long a subband waits for servers still warming up; a server that dies meanwhile is noticed at once |

Fallback: a server that cannot load the kernels (no `full_mask`, other strategy, pin mismatch) exits and
records why (`server_<d>.json`); a subband whose request fails or times out restores its antenna-flagged
flags (new file + rename) and runs the CPU AOFlagger. `run.log` gets each server's status line and a
summary (subbands on the GPU, kernels' source hash and commit, every fallback with its reason); the run
record gets an `aoflagger` section (engine per subband, `gpu_fallback`, the servers with the kernels'
`provenance()`).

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

With the GPU AOFlagger, the direct preparation and the faster imager (this release; lwacalim05, 2 x RTX
A4000, the same main input, production's bad antennas replayed): wall time 2:16-2:18 instead of 3:58-4:15
for 2f64cc2 on the same node (preparation 13 s instead of 92-96 s, imaging 90 s instead of 102-105 s),
validator 53 / 53 in every run; `VALIDATION.md`, "Release feature/fastcal-v1.1".

## Tests and validation

```
PYTHONPATH=fast-calibration/src python -m pytest fast-calibration/tests
python -m ovro_fastcal.validate <production_result> <fast_result> [--json out.json] [--plots DIR]
```

In the CASA environment (`/opt/devel/pipeline/envs/py38_orca_nkosogor`, which has ReportLab for the QA
PDF) the suite needs `PYTHONPATH` as above (`tests/test_offline.py` starts Python subprocesses that import
the package), `PYTHONUSERBASE` pointing at the user site with `tqdm` (calim: `/home/<user>/.local`, needed
by the vendored production code), a writable `HOME` with network access or a cached copy of astropy's
IERS tables, and `CASARCFILES` naming a casarc with `measures.directory: /opt/measures`.
Unit tests use synthetic data. `tests/test_casa_fixture.py` checks the solver against CASA 6.5.5
`bandpass` on a real-data subset (FLAG, ANTENNA2 and TIME exact; CPARAM, PARAMERR, SNR to 1e-4).
`tests/test_rephase_fixture.py` checks the direct preparation against production's chgcentre on six
real input MSs (82 MHz, antennas 0-5: UVW and DATA bit-identical; needs `/opt/bin/chgcentre`), and
`tests/integration/compare_rephase.py` does the same on whole subbands.
GPU tests run in the GPU environment (with `pytest` on its path): `tests/test_gpu_bandpass.py` checks the
GPU solve against the CPU one, `tests/test_imaging.py` the imager, and `tests/test_gpu_aoflag_exact.py`
the GPU AOFlagger against the CPU AOFlagger references stored with TTCalX
(`OVRO_FASTCAL_AOFLAG_GPU_PATH=<TTCalX>/python/ttcalx_imager/src`). Run the last one in its own pytest
session: `tests/test_imaging.py` imports the environment's `ttcalx_imager`, which then hides the TTCalX
branch's `aoflag_gpu`. The
validator prints PASS/FAIL per criterion; thresholds and their justification are at the top of
`validate.py`.
