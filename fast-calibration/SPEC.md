# What the fast pipeline must reproduce

Reference: production `calibration_master.py` (vendored in `vendor/ovro_lwa_calibration_pipeline`,
GitHub main 75517ff = production 388734f plus `vendor/production_local_edits.patch`), CASA 6.5.5-21
(casatools/casatasks in `py38_orca_nkosogor`), AOFlagger 3.2, chgcentre and WSClean from `/opt/bin`.
CASA source references are to `casatools/src/code/synthesis/MeasurementComponents` and
`casatools/src/code/msvis/MSVis` of casa6.

## Input

90 MSs = 6 consecutive 10-s integrations x 15 subbands (18-82 MHz, 192 channels of 23.926 kHz,
2880 channels), one SPW, 352 antennas, 62128 rows (cross + auto), correlations XX XY YX YY,
DATA only, WEIGHT = 1, SIGMA = 9999, no WEIGHT_SPECTRUM, no flags.  PHASE_DIR = zenith at the
integration (J2000), TIME = integration start.  Antenna names (LWA266, ...) are not their indices;
`refant='283'` and `flagdata(antenna='29,...')` select by index (CASA log: refant 'LWA253').

## Step 1: data preparation (`data_preparation.run_data_preparation`)

* `concat(vis=sorted files, dirtol='', copypointing=False)` -> one MS, SPW id = subband in frequency
  order; then FIELD_ID := 0 for all rows (`fix_ms_field_id`).
* Phase centre: `pipeline_utils.set_phase_center` -> `chgcentre <ms> <RA> <Dec>` with the zenith at
  the observation midpoint (from the file names) as `hms`/`dms` strings with 3 decimals.  chgcentre
  recomputes UVW at each row's TIME and multiplies the visibilities by exp(2 pi i (w_old - w_new)/lambda)
  using the stored w, so the result does not depend on which FIELD row a row points to.
* Bad antennas: MNC `anthealth` lookup (live DB, not reproducible) combined with
  `ADDITIONAL_BAD_ANTENNAS` (MNC failure -> ADDITIONAL only; MNC empty -> FALLBACK list).
  2026-11-28..12-02 production logs: MNC fails (etcd), so the list is [29, 37, 41, 42, 56, 92].
  The failure is in production's `development` env (its dsautils/etcd configuration names the old
  etcd host); the `deployment` env answers (2026-12-02 02:09: 57 antennas, data timestamp MJD
  61375.33, all six ADDITIONAL among them).  The fast pipeline runs production's helper with a list
  of interpreters (`--badants-python`, default deployment then development) and applies the same
  combination rule to the first answer; replaying production's failure uses development alone.
  `flagdata(mode='manual', antenna=ids)` flags the cross-correlations of those antennas (CASA's
  antenna selection does not include their autocorrelations).
* AOFlagger 3.2 with `/lustre/ghellbourg/AOFlagger_strat_opt/LWA_opt_GH1.lua` on the concatenated MS
  (amplitude SumThreshold per polarisation, original flags kept).  AOFlagger processes each baseline
  and band (SPW) as an independent time-frequency image, so per-subband MSs give the same flags.

* AOFlagger writes one mask to all four correlations, never flags autocorrelations and leaves
  FLAG_ROW alone (production's post-AOFlagger flag version, 2026-12-02: flags identical across
  correlations, no autocorrelation flagged, FLAG_ROW set only on the antenna-flagged rows).

Fast pipeline, `--prepare direct` (default): no subband MS is built.  The 6 input files of a subband are
read straight into its arrays (rows in file order, the rows CASA concat gives; DATA and FLAG into the
memory-mapped SubbandData directory), FIELD_ID = 0 implied.  chgcentre's rotation is done on the arrays
(`rephase.py`, from wsclean/chgcentre/main.cpp `processField` and the disassembly of production's
`/opt/bin/chgcentre`): production's own RA/Dec strings (`set_phase_center` with its command runner
recorded), parsed as aocommon `RaDecCoord` does (long double); new UVW = uvw[ANTENNA1] - uvw[ANTENNA2]
with the per-antenna J2000 UVW at each TIME computed by the chgcentre binary itself, run with
`-only-uvw` on a metadata-only MS (ANTENNA1/2, TIME, UVW and the subtables; ~0.3 s); visibilities
multiplied by exp(i phi), phi = -2 pi (w_new - w_old) / lambda, lambda = c/nu in long double, sin and cos
in double, real = fma(re, cos, -(im sin)), imag = fma(re, sin, im cos) (the build's fused multiply-adds),
rounded to single precision; PHASE_DIR = (atan2(y, x), asin(z)) of the direction cosines, as casacore
stores it.  Verified on whole subbands (18, 82 MHz, 2026-12-02): UVW, DATA, FLAG and PHASE_DIR
bit-identical to the MS path.  The "subband MS" kept for the later steps is the first input file with
its rows rotated: the delay step reads only that integration, the table writers and the imager only the
subtables; applycal writes its flags to those rows.  `--uvw-engine measures` computes the UVW with
python-casacore measures (chgcentre's measures data, /opt/measures): ~2e-12 m from chgcentre's, which
changes ~1e-5 of the rotated samples in the last bit.  Order of work per subband: the small columns
are read, chgcentre -only-uvw is launched on them and runs while DATA and FLAG are read; the
rotation; antenna flags; while AOFlagger runs, the first-integration MS and the flag-independent half
of the solve inputs (visibility and weight layout) are written; after it, the flag pass of the solve
inputs.  The chgcentre command (production's strings) is computed once by the main process.

`--prepare ms` (and automatically with the aoflagger executable): one MS per subband with its 6 files'
rows in time order and the subtables of the first file, FIELD_ID = 0 (the first file copied, the
others' rows appended column by column: every column and subtable identical to the TaQL concatenation
`SELECT * FROM [files] GIVING ... AS PLAIN`, 2.3x faster), production's `set_phase_center` on each,
then the MS is read once.  The antenna flags are set on the arrays
(FLAG and FLAG_ROW of the cross-correlation rows), the arrays are kept as a SubbandData directory
on the RAM disk, and the AOFlagger strategy runs on it through AOFlagger's Python bindings
(`aoflag_worker`, `development` env, AOFlagger 3.2.1): per cross baseline the 4 correlations as 8
real/imaginary time x frequency images with the existing flags as the initial mask, the result
OR-ed into all correlations; fully flagged baselines are skipped (AOFlagger only adds flags).
The strategy's `collect_statistics` (QUALITY tables of the MS, not a product) needs MS metadata and
is not run.  The flags go back to the MS once.  15 subbands in parallel, 2 processes each.
Verified: production's post-AOFlagger flag version (flags.applycal_1, 5 591 520 rows x 192 x 4) and
the fast one are bitwise identical (2026-12-02 main input; production ran the executable on the
concatenated MS); executable vs bindings on the same subband MS also bitwise identical (18, 55,
82 MHz).  `--aoflagger-python ''` runs the executable on each subband MS instead.
With a GPU environment (`--aoflagger-engine auto`, the default, with `--gpu-python` and
`--aoflag-gpu-path`; or `--aoflagger-engine gpu`) the same strategy runs on the GPU instead (`gpu_aoflag`:
TTCalX `ttcalx_imager.aoflag_gpu.flag_hour(..., full_mask="keep")`, a bit-exact port of AOFlagger 3.2.1, one
server per GPU during the preparation, the CPU bindings as the fallback per subband): flags identical per
correlation to `aoflag_worker` on all 15 subbands of the 2026-12-02 main input.

## Step 2: sky model (`add_sky_model.main`)

* Channel frequencies of all SPWs (unique, sorted) and the integration nearest the midpoint of the
  FIELD 0 times define the epoch; sources above 20 deg elevation; primary calibrators (Cyg A, Cas A,
  Tau A, Vir A) from `primary_calibrator_flux_models.npz` (Cas A / Tau A secular decay), times the beam
  power (`OVRO-LWA_MROsoil_updatedheight.h5`, XX+YY normalised at zenith) at the source position;
  included if the maximum apparent flux >= 1000 Jy.  Written as a component list (point, tabular
  spectrum, tabularframe='LSRK') and a CSV; `ft(complist, usescratch=True)` fills MODEL_DATA.
* `ft` result (verified against CASA MODEL_DATA, 2026-12-02 subset): XX = YY = sum_s S_s(nu) exp(+2 pi i
  nu/c (u l + v m + w (n-1))), XY = YX = 0, with UVW as stored (after chgcentre), (l, m, n) of the
  J2000 source direction relative to the J2000 phase centre, and S_s sampled at the TOPO channel
  frequency by linear interpolation of the table (the LSRK label is not applied).  Agreement:
  median |ratio - 1| = 6e-8, max 5e-5 (float32).

Fast pipeline: production `add_sky_model.main(apply_model=False)` (same CL file, CSV, source list,
with the MS metadata served from the subband MSs) + numpy prediction.

## Step 3: bandpass (`bandpass_calibration.run_bandpass_calibration`)

`bandpass(vis, caltable, bandtype='B', refant='283', uvrange='>5lambda,<350lambda'
(Vir A in model: '<185lambda'), solint='inf', combine='obs,scan,field', minsnr=3, gaintable=[])`,
defaults: solnorm=False, minblperant=4, refantmode='flex', fillgaps=0, parang=False.

* Selection: autocorrelations excluded.  uvrange is a CASA MSSelection list whose comma-separated
  ranges are OR-ed (wavelengths via the SPW REF_FREQUENCY, row-wise): '>5lambda,<350lambda' (and the
  Vir A form '>5lambda,<185lambda') therefore select every row - CASA log "By selection 5591520 rows
  are reduced to 5559840" (= the 90 x 352 autocorrelations).  The intended cut would be
  '5~350lambda'.  This production behaviour (probably unintended) is reproduced deliberately
  (`selection.py`).
* Solve data (`solvedata.py`; Calibrater::genericGatherAndSolve and its CalSolVi2Organizer layers):
  with combine='obs,scan,field' the VI2 sort columns are ARRAY_ID, DATA_DESC_ID, TIME, FIELD_ID and
  solint='inf' is an infinite interval, so each SPW is ONE chunk holding all 6 integrations.  The
  calibrating layer calls VisEquation::collapse2 per integration, which for B (normalizable) divides
  the data by the model (divideCorrByModel: V := V/M in double precision, W := W |M|^2, M := 1;
  flagged samples W := 0; row WEIGHT := channel median of W).  B being normalizable, preavg is
  DBL_MAX, so the time-averaging layer (AveragingTvi2, averaging time = solint) averages every
  baseline over the 6 integrations: V = sum W V / sum W, W = sum W (single precision, time order),
  model 1.  The solver therefore sees one SolveDataBuffer per SPW with one row per baseline.
  Its chi2 differs from the per-integration chi2 sum_t W |V - g M g*|^2 only by a constant (same
  gradient and Hessian), but CASA's convergence test, the initial guess and PARAMERR follow the
  averaged data.  The weights are 1/SIGMA^2 (resetWeightsUsingSigma, single precision), not the WEIGHT
  column; with SIGMA = 9999 everywhere this is a constant factor, but it sets the rounding of the
  sums behind the solution TIME (products ~5e9 s x weight summed over 61776 baselines).
* One solution per SPW (15 intervals), solved channel by channel (B: freqDepPar), parallel hands only
  (SolveDataBuffer::enforceSolveWeights phandonly=true: cross-hand weights 0).
* Initial guess (GJones::guessPar, once per SPW): the averaged V/M of the last channel; baselines to
  the refant (or the first antenna with data); g_j = conj(V_ref,j) or V_i,ref divided by
  sqrt(mean |V|), refant = sqrt(mean |V|), zero entries set to that value.  Channels are solved from
  the last to the first (Calibrater.cc: `for (ich=nChanSol-1; ich>-1; --ich)`), each starting from
  the previous channel's solution: solveCPar is shared by the channels, guessPar runs once per SPW,
  and only verifyConstraints resets the parameters of removed antennas to 1.
* Per channel (SolvableVisCal::verifyConstraints): antennas with fewer than 4 baselines of positive
  averaged weight are removed iteratively; their gains are reset to 1 and flagged.
* Solver (VisCalSolver2::solve): R = g_i M conj(g_j) - V; gradient and diagonal Hessian per parameter,
  step = -grad/hess/2; optStepSize2 parabolic line search; chi2 = sum w |R|^2; converged after more than
  5 iterations with chi2 change < 10 % (any decrease counts); maxIter 50 -> "no good solution".
  Single precision for parameters and residuals, double for the sums.
* Errors (getErrors): nDOF = max(2 (nWt - nParOK), 1), k2 = chi2/nDOF, err = 1/sqrt(hess/k2/2) with
  chi2, nWt (number of averaged samples with weight > 0) and the Hessian of the averaged data at the
  final parameters.  This explains the earlier empirical finding that duplicating an integration
  leaves PARAMERR unchanged (the averaged data stay the same, weights and chi2 double, nWt does not).
  SNR = |g|/err (9999999 if err = 0); flagged if SNR <= minsnr.  A channel whose solve fails keeps the
  previous channel's PARAMERR and SNR (CASA does not reset them).
* Refant (SolvableVisJones::applyRefAnt, flex), SPWs in order: the reference is the first antenna of
  [refant, last used, antennas by distance from the refant] with an unflagged solution in every
  polarisation in use (pol 2 only if it has any unflagged solution in that SPW); the antenna used
  becomes the second priority for the following SPWs (`refantchoices(1)=currrefant`) and is written
  to ANTENNA2 (`ant2B=currrefant`).  All gains are divided by its unit-amplitude gain per channel and
  polarisation (flagged/zero refant channels: divisor 1).  Without any candidate CASA flags every
  solution of the SPW ("flagging all antennas strictly"); the fast table then has ANTENNA2 = -1 for
  that SPW (CASA leaves the column's initial value, not checked).
* Table (NewCalTable, VisCal 'B Jones', ParType Complex): one row per SPW and antenna, TIME = solution
  time (SDBList::aggregateTimeCentroid over the averaged rows: each baseline's TIME_CENTROID is the
  mean over its integrations weighted by the row weight sum_corr WEIGHT after divideCorrByModel
  (VbAvg::accumulateRowData; all-zero weights: the first integration's TIME), and the baselines are
  weighted by their summed solve weights), INTERVAL 0, FIELD_ID 0, SCAN_NUMBER 1, OBSERVATION_ID 0,
  ANTENNA2 = refant used, CPARAM/PARAMERR/
  SNR/FLAG (nchan, 2), WEIGHT empty; subtables OBSERVATION, ANTENNA, FIELD, SPECTRAL_WINDOW (15 rows),
  HISTORY (empty).
* `.B.flagged`: `run_bandpass_flagging` (normalisation 40-55 MHz, scatter channels x7, template
  median filter 51, deviation 7 sigma, antenna gain outliers 7 sigma, iterative 3 sigma x15, channel
  quorum 50 %) - reused unchanged.
* `applycal(gaintable=[.B.flagged], interp=['nearest'], calwt=False, flagbackup=True)` ->
  CORRECTED_DATA = V / (g_ip conj(g_jq)).  'nearest' is the time interpolation; in frequency CASA's
  default 'linear' fills flagged solution channels by amplitude/phase interpolation, so data are
  flagged only for antenna-polarisations without any unflagged solution (verified: identical flags,
  |dV|/|V| 1e-7 on 2026-12-02 data).

Fast pipeline: `solvedata` forms the model-divided, time-averaged data; `bandpass.channel_solver`
replicates the iteration above (as a generator yielding its chi2 and gradient evaluations);
`gpu_bandpass.solve_spws_casa` divides and averages each channel of all 15 SPWs on the GPU, runs the
iteration for all SPWs in lockstep and evaluates the pending requests of all SPWs with fused CUDA
kernels (single-precision residuals, double-precision sums); `solvedata.average_spw` plus
`cpu_kernels` (numba) is the CPU path (`--solver cpu`).  The table is written with casacore,
`.B.flagged` by the production function; applycal calibrates the SubbandData directories in place
(numba, one pass) and adds its flags to FLAG of the subband MSs.

## Step 4: delay diagnostic

`gaincal(gaintype='K', scan='1', solint='inf', refant, uvrange, spw >= 41 MHz, minsnr=3)` on DATA
(with the applycal flags), then `qa.analyze_and_plot_delays` against the reference delay table.
The `.K` table is not applied to anything: the bandpass (step 3, `gaintable=[]`) is solved on DATA
before it, so the `.B.flagged` alone carries the per-channel gains.

## Beamformer tables (not part of production's calibration_master.py)

`ovro_fastcal.beamformer` splits `.B.flagged` into one table per SPW, `<stamp>_<band>MHz.bcal`, in the
format the beamformer reads (the solar pipeline's `caltables_beam_latest` tables): the SPW's 352 rows in
ANTENNA1 order with SPECTRAL_WINDOW_ID 0, columns, keywords (subtable keywords naming the new table's
subtables) and table info of the source, SPECTRAL_WINDOW reduced to the SPW's row, OBSERVATION,
ANTENNA, FIELD and HISTORY copied.  Band = first channel frequency rounded to MHz.  Differences from
the solar tables of 2026-12-02 (CASA era): FIELD and OBSERVATION have 1 row instead of 6 (see "Not
reproduced exactly"), the scalar columns' storage option is 0 instead of 5 (as in every fast `.B`),
and there is no 13 MHz table (13 MHz is not calibrated).  The beamformer reads only CPARAM, FLAG
and CHAN_FREQ.

## Step 5/6: imaging and QA

Fast pipeline: GPU imager (`imaging`, `_gpu_imager`) with the production WSClean parameters and
output names; one deliberate deviation: the Cyg A / Cas A spectrum and scintillation products average
4 channels before gridding (source_chan_avg; 1 reproduces native channels at ~25 s extra).  The
imager reproduces WSClean 3.4's default small inversion (each image made at the Nyquist size of the
theoretical beam and Fourier-resampled, with WSClean's one-row pixel offset; models resampled down
before degridding) and grids at accuracy 1e-5 for the source images, 1e-4 for the full-sky images:
dirty images match WSClean to 0.04-0.09 % of the rms.  The w term exp(-2 pi i w (n - 1)) is a
low-rank SVD factorisation of NUFFTs; for the full-sky images the samples are ordered into 6 equal
|w| bins, each factorised about its centre (6 terms per sample instead of 13 at 41-64 MHz, same
error bound; `fullsky_w_bins`, 1 = one factorisation).  Restoring-beam fits run in worker processes.
The Stokes-I set it images (I = (XX + YY) / 2,
cross-correlations) is written by the applycal workers; the two GPU processes each image a share of
the 7 products chosen to balance their expected GPU time and then take over the other's products not
yet started.  FITS files are written atomically.  QA is the production code with its per-image work
(imstat/imfit/snapshots) on a process pool, started per image as the imager writes it.

Production:

chgcentre to Cyg A / Cas A / zenith, WSClean (spectrum 512^2 Briggs 1 joined channels, scintillation
with intervals-out 6, 3 full-sky 4096^2 Briggs 0 bands), only SPWs with unflagged data; QA (imstat/
imfit spectra, scintillation, offsets, 3-colour image, PDF).

## Not reproduced exactly

* Subtable contents differ where CASA concat merges metadata: FIELD and OBSERVATION have one row (the
  first integration's) instead of one per input file.
