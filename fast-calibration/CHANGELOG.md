# Changelog

All notable changes to fast-calibration.  Dates are UTC.

## Unreleased (`feature/fastcal-bcal-export`)

### Beamformer tables (`ovro_fastcal.beamformer`)

- `python -m ovro_fastcal.beamformer <result>/tables/<name>.B.flagged <dest_dir> [--stamp STAMP]` splits a
  run's bandpass table into one CASA table per subband, `<stamp>_<band>MHz.bcal` (stamp: the result
  directory name; band: first channel frequency rounded to MHz, 18 ... 82), the format the beamformer
  reads: 352 rows sorted by ANTENNA1, SPECTRAL_WINDOW_ID 0, CPARAM/FLAG (352, 192, 2), a one-row
  SPECTRAL_WINDOW, the other subtables, keywords and table info of the source.  All values are the
  source's.
- The set replaces the contents of `dest_dir` (one set only): it is written and checked against the
  source in `<dest_dir>.tmp-<pid>` and then renamed into place; if writing or checking fails the previous
  set stays.  2026-12-10 23h result on Lustre: 15 tables, 19 MB, 50-75 s.
- A table with fewer SPWs than `--min-bands` (default 15, all subbands) is refused (`TooFewBands`, CLI
  exit status 3) and the current set stays, so a run without some subbands never replaces a full set.
- The daily driver publishes after a successful role (a change of the deployed driver, which is not in
  this tree).

## Unreleased (`feature/fastcal-v1.1`, on main 2f64cc2)

Three speed-ups of the same products: AOFlagger on the GPU, a preparation without the concatenated subband
MS, and a faster imager.  Flags, rotated visibilities and tables are the same as before (bitwise where the
sections below say so); images agree with the previous imager to the gridding accuracy.  2026-12-02 02:09
main input, lwacalim05, cores 0-23, 2 x RTX A4000, production's bad antennas replayed:

| | 2f64cc2 (3 runs) | this release (2 runs) |
|---|---|---|
| preparation [s] | 92-96 | 13 |
| bandpass solve [s] | 12-15 | 11 |
| imaging [s] | 102-105 | 90 |
| QA after imaging [s] | 9 | 6-7 |
| wall [s] | 238-255 | 136-138 |
| validator against production | 53 / 53 | 53 / 53 |

With `--watch` (files taken from the archive as they are found complete): 186 s from the start, 53 / 53.
Details in VALIDATION.md ("Release feature/fastcal-v1.1").

### New defaults

| option | default | previous behaviour |
|---|---|---|
| `--aoflagger-engine` | `auto`: `gpu` when a GPU environment is given (`--gpu-python` and `--aoflag-gpu-path` or `OVRO_FASTCAL_AOFLAG_GPU_PATH`), `cpu` otherwise | `--aoflagger-engine cpu` |
| `--prepare` | `direct` | `--prepare ms` |
| `--fullsky-w-bins` | 6 | `--fullsky-w-bins 1` |

`run.log` states the run's configuration in one line (`Configuration: AOFlagger engine ... (why), GPU(s),
kernels from ..., kernel pin ...; preparation direct (UVW engine chgcentre); full-sky w bins 6`) and the run
record keeps it under `configuration`.

### AOFlagger on the GPU (`--aoflagger-engine gpu`)

- The preparation's AOFlagger step on the GPU (`ovro_fastcal/gpu_aoflag.py`): one flagging server per GPU
  (`--aoflag-gpus`, default `--gpu-device`) for the duration of the preparation, TTCalX
  `ttcalx_imager.aoflag_gpu` (bit-exact AOFlagger 3.2.1, production's strategy, TTCalX `feature/aoflag-gpu`
  on v0.5.0) called with `full_mask="keep"`.  Same flags per correlation as the CPU AOFlagger
  (`aoflag_worker`).
- Options: `--aoflag-gpu-path`, `--aoflag-gpu-pin` (prefix of the kernels' `source_sha256()` or clean TTCalX
  commit; other kernels are refused), `--aoflag-gpu-timeout` (600 s), `--aoflag-start-timeout` (300 s,
  `OVRO_FASTCAL_AOFLAG_START_TIMEOUT`).
- Fallback per subband to the CPU AOFlagger on any GPU problem (kernels refused, server exited or timed
  out), logged with the reason in `run.log` and recorded in the run record (`aoflagger`: engine per
  subband, `gpu_fallback`, servers with the kernels' provenance).  The antenna-flagged state is rebuilt from
  the raw flag backup and written through a new file before the CPU run, so a withdrawn server never
  writes into it.
- Requests made while the servers warm up wait for them (with the direct preparation the first subbands
  are ready before the servers).  A server that dies during its warm-up is noticed at once: the pipeline
  writes the `.starting` marker right after starting it, reaps it if it exits early and logs the exit
  code, and the workers do not count zombie processes.
- AOFlagger per subband 60-61 s (CPU) -> 2.1-2.3 s median on the GPU; preparation 93-96 s -> 38 s with the
  subband-MS path.

### Direct preparation (`--prepare direct`)

- Each subband's input MSs are read straight into its in-memory arrays (`prepare.read_raw_subband`) and
  rotated to production's phase centre there (`rephase`), instead of building a concatenated subband MS,
  running chgcentre on it and reading it back.  The rotation repeats chgcentre's arithmetic (RA/Dec and
  wavelengths in long double, the fused multiply-adds of the `/opt/bin` build); the new UVW come from the
  chgcentre binary itself (`-only-uvw` on a metadata-only MS), so UVW and DATA are bit-identical to the MS
  path.  The subband MS that later steps open is the first input file with its rows rotated (the delay
  step reads only that integration), written while the flags are computed.
- chgcentre's UVW computation runs while the visibilities are read, and the solve-input layout
  (`prepare.SolveInputWriter`) while AOFlagger runs.
- `--uvw-engine measures` computes the UVW with python-casacore instead (~2e-12 m from chgcentre's, ~1e-5
  of the samples then differ in the last bit); it refuses measures data other than chgcentre's
  (`/opt/measures`, given to the workers through CASARCFILES).
- `--read-threads`, `--rotate-threads` (default 1: with 15 subbands in parallel the rotation is bound by
  memory bandwidth).
- Input files with different row counts are concatenated like `build_subband_ms`.
- `applycal.apply_to_subband_data` writes its flags to the rows the subband MS holds and, for
  `--write-calibrated-ms` with the direct preparation, builds the calibrated MS from the input files;
  `--from-stage solve` re-reads and re-rotates a direct preparation's data from the input files.
- `--prepare ms` keeps the previous path (build, chgcentre, read); it is also used with the aoflagger
  executable (`--aoflagger-python ''`), which needs an MS.
- Preparation with the GPU AOFlagger 44.5 -> 23.5 s.

### Imaging (step 5)

| change | option | images |
|---|---|---|
| CuPy keeps 128 cuFFT plans per thread instead of 16 (a 512 x 512 source product uses about 30 FFT sizes per pass, so every pass rebuilt every plan). | none | bitwise the same computation |
| The next product starts while the previous product's restorations (beam fits, restore, FITS writes) finish in their thread. | none | the same |
| The full-sky w-term factorisation uses 6 equal \|w\| bins, each factorised about its centre with its own NUFFT plans: 6 terms per sample instead of 13 (41-64 MHz); full-sky GPU time -20 to -30 % per band. | `ImagingConfig.fullsky_w_bins`, `--fullsky-w-bins` (1 = previous imager) | agree with 1 bin to the gridding accuracy (1e-4), as two runs of the same imager agree |
| Each w-term SVD table is made once per process: a target's spectrum and scintillation products share them. | none | the same numbers |
| Restoring-beam fits run in 4 worker processes (`_beamfit`) instead of 8 threads of the imager process, so they no longer hold the GIL that drives the GPU. | `_gpu_imager.BEAM_FIT_PROCESSES` (0 = threads) | the same beams |
| The product cost table, used to share the products between the GPUs, is updated to the new times and follows the w bins (`--fullsky-w-bins 1` uses the previous full-sky costs, so the GPUs stay balanced). | none | the same |

The beam-fit workers: the imager runs as `python -m ovro_fastcal._imager_main`, a light entry module, so the
spawned workers do not import CuPy; each worker ends within a second once its imager has gone (SIGKILL, out of
memory), and `run_imaging` starts each imager in its own session and kills its process group, also when the
pipeline is interrupted; PSFs reach the workers as files on the RAM disk; a fit's own exception is raised as
itself, and only a worker that died or a batch not done within 300 s (`BEAM_FIT_TIMEOUT`) sends the fits to
threads.

Imaging step on a quiet node (independent verification, full pipeline): 102-105 s -> 90-94 s, -11 % (about
-12 s); summed product GPU time 220 s -> 175 s.  Tried and dropped: keeping the full-sky samples on the GPU
across major cycles (7 GB per band; out of GPU memory).

### Fixed

- Validator: the flag-version autosave date is masked like its time (runs on either side of midnight).
