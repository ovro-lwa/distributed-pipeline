# Validation: 2026-12-02 production vs fast

Detailed results behind the summary in README.md.

## Criteria

`python -m ovro_fastcal.validate REF CAND [--json out.json] [--plots DIR]` compares a candidate result
directory with a CASA reference (production layout) and prints PASS/FAIL per criterion; thresholds
and their noise justification are at the top of `validate.py`.  The candidate solves the same data
as the reference, so the gains are compared in units of the reference PARAMERR with gates far below
noise (p99 < 0.5, max < 3, none > 5), plus: the array-wide amplitude/phase offset per channel (median
over antennas in units of its error, < 5), PARAMERR bias per SPW (< 0.2 %), solution TIME (< 1 ms) and
ANTENNA2 per SPW, raw `.B` flag disagreements only at the SNR threshold, the delay table, QA images,
CSVs and PDFs (page count, words apart from numbers), the flag-version tables (bitwise) and the
result file tree.

## Results

Results (2026-12-02 production vs fast, same input files, `--replay-production-badants` with
production's logs: its MNC lookup failed, ADDITIONAL list [29, 37, 41, 42, 56, 92]; both runs deployed
with `git archive` of commit 4c4b506414, the commit recorded in the run log and run record).  z is
|g_fast - g_CASA| in units of the CASA PARAMERR after removing the phase common to all antennas per
channel and polarisation:

| | main 02:09 `.B` | main `.B.flagged` | backup 03:09 `.B` | backup `.B.flagged` |
|---|---|---|---|---|
| z (reference PARAMERR units) p99 / max | 5.2e-4 / 0.011 | 5.0e-4 / 0.0043 | 5.2e-4 / 0.0076 | 5.1e-4 / 0.0065 |
| solutions with z > 3 / z > 5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| raw max z (no common-phase alignment) | 0.08 | 0.005 | 0.008 | 0.007 |
| largest array-wide channel offset (sigma) | 0.036 | 0.022 | 0.030 | 0.017 |
| PARAMERR bias, worst SPW | 2e-7 | 2e-7 | 8e-7 | 9e-7 |
| flag disagreements (of 2 027 520) | 0 | 0 | 0 | 1 |
| solution TIME difference (B / K) | 62 us / 0.66 ms | 62 us | 49 us / 0.07 ms | 49 us |
| ANTENNA2 (refant used per SPW) | identical | identical | identical | identical |

The median amplitude ratio of every channel is 1.0000 (e.g. 27.16 MHz spw 1 ch 191 and 21.92 MHz
spw 0 ch 164, and the same quorum flags in `.B.flagged`).  The raw max z of main `.B` (0.08 here,
0.10-0.17 in other runs of the same solver) is the refant phase in spw 0 ch 41: a common phase of all
antennas, removed by the alignment.  Raw `.B` flags differ in 0-1 solutions, at the SNR = 3 edge and
from run to run (GPU summation order); `.B.flagged` differs in 0-1 solutions per input, from
production's threshold logic applied to gains that differ at 1e-5.  The TIME
difference is CASA's own rounding scale: the aggregate sums ~5e9 s x weight over 61 776 baselines in
double precision (the CASA fixture's TIME is identical).

All 51 criteria PASS for both inputs, including: CASA applycal of the fast tables, K delays (|dtau|
p99 0.0017 ns, identical flags, solution TIME within 0.7 ms), QA image geometry (including DATE-OBS), Cyg A / Cas A fluxes within 2 % or 1 sigma (48
image measurements, 240 CSV rows), image noise within 5 % of production's (worst: main 4.4 %, a
Cas A scintillation snapshot; backup 0.9 %), CSV noise within 0.07 %, the result tree (723 files),
both flag versions (flagdata_1, applycal_1) bitwise identical, and the two QA PDFs (page count and
text apart from numbers).  A separate comparison script (python-casacore reads of both tables, no
shared code) gives the same z, flag and TIME numbers.

## CASA fixture

CASA fixture (`tests/test_casa_fixture.py`, CASA 6.5.5 on a real-data subset, refant usable and
flagged): CPARAM within 6e-6 relative (7e-5 PARAMERR), PARAMERR within 4e-6, FLAG, SNR flags,
ANTENNA2 (including CASA's alternate refant) and TIME identical.

## Before the solve-data fix

Before this solve-data fix (commit 1330b85 runs prod0209_r / back0309_d, per-integration solve on
raw V with an empirical PARAMERR) the same comparison gave: main `.B` max z 59 (n > 3: 693, n > 5:
147), `.B.flagged` max z 7.2 (n > 3: 144) with array-wide offsets in the first-solved channels
(27.16 MHz spw 1 ch 191: amplitude -3.6 %, which flipped that channel's quorum flag in `.B.flagged`;
21.92 MHz spw 0 ch 164: +2.2 %); PARAMERR biased by -0.2 ... +0.7 % per SPW, 365 (main) and 198
(backup) raw `.B` flag flips at SNR ~3, solution TIME off by 103 ms (main) and 6 ms (backup).

## Live bad-antenna list

With the live MNC list (default lookup, `deployment` env: 57 antennas for 2026-12-02 02:09; run of
commit 26665692f0, 3:08) the products differ from the replay run by design: 120 instead of 51
antenna-polarisations without any solution in `.B.flagged` (raw `.B`: 114 instead of 22; flagged
solutions 19.3 % instead of 10.7 %).  On the solutions present in both, the gains change by a median
0.15 sigma (p99 0.95 sigma, combined errors), median amplitude ratio 1.000-1.004 per SPW (largest
at the highest SPWs).  QA: Cyg A / Cas A beam-corrected fluxes change by -0.9 to +1.5 % and -0.5 to
+1.7 %, spectrum-image rms by -0.4 to +4 % (Cyg A) and +0.4 to +16 % (Cas A), full-sky image rms by
-13 to +10 % (fewer baselines).

## Image noise, worst case

Image noise, worst case (main, Cas A scintillation snapshot t0004, +4.4 % in `QA.image_noise`): the
pixel values agree with WSClean's to 0.04-0.2 Jy (noise ~11 Jy, Cas A sidelobes up to ~4.5 kJy)
everywhere except near the image edge: the excess is confined to radii > 230 pixels of the 512-pixel
image (rms ratio 1.05 at 230-256 px, up to 1.37 in the corners), where the validator's noise region
(everything outside 3 beams of Cas A) lies.  It is an edge (aliasing / gridding-correction)
difference of the small-inversion imager, not CLEAN component placement: these snapshots clean 100
components with mgain 0.85 and no auto-threshold, and the restored beams agree to 5e-5.

## Wall time

Wall time (lwacalim01, 2 x A4000, cores 0-23; production 178 min):

| step | main 02:09 | backup 03:09 |
|---|---|---|
| 1 preparation (per subband: build 8, chgcentre 10, read 5, AOFlagger 62, export 3; 15 in parallel) | 92 | 91 |
| 2 sky model | 0.4 | 0.4 |
| 3 bandpass solve (GPU, CASA scheme on the averaged V/M) / table / .B.flagged | 11.8 / 0.1 / 3.3 | 11.2 / 0.1 / 3.0 |
| 3 applycal (incl. the imager's Stokes-I set) | 7.2 | 6.6 |
| 4 delay (concurrent with imaging) | 13 | 13 |
| 5 imaging (2 GPUs) | 104 | 99 |
| 6 QA after imaging | 8.0 | 6.4 |
| total (incl. start-up) | 227 (3:47) | 218 (3:38) |

Runs of the same code on the same input took 3:44-4:11 (the node ran other jobs between runs).

## Direct preparation (no subband MS build)

`--prepare direct` (default since this section) replaces build + chgcentre + read of each subband MS by
a direct read of the input MSs and chgcentre's rotation on the arrays (SPEC.md, step 1).

Equivalence with chgcentre (`tests/integration/compare_rephase.py`, 2026-12-02 02:09 input, whole
subbands, 372 768 rows x 192 channels x 4 correlations each):

| subband | UVW engine | UVW | DATA | FLAG, PHASE_DIR | first-integration MS vs chgcentre MS |
|---|---|---|---|---|---|
| 18, 55, 82 MHz | chgcentre (default) | bit-identical | bit-identical | identical | rows and subtables identical |
| 18 MHz | measures | max 1.9e-12 m (12 % bitwise) | 2 442 samples differ by 1 ulp (8.5e-6) | identical | UVW, DATA differ (same scale) |
| 55 MHz | measures | max 1.9e-12 m | 6 255 samples differ by 1 ulp (2.2e-5) | identical | UVW, DATA differ (same scale) |
| 82 MHz | measures | max 1.9e-12 m | 9 022 samples differ by 1 ulp (3.2e-5) | identical | UVW, DATA differ (same scale) |

Where the last-bit differences come from: with chgcentre's own UVW the rotation is exact; with the
measures engine the UVW differ at 1e-12 m (the array position enters as a WGS84 -> ITRF conversion
returned as angles, and to_uvw's internal path differs), which moves the phase by ~1e-11 rad and flips
the single-precision rounding of a few samples.  A first version of the rotation without fused
multiply-adds differed from chgcentre in 2 of 71.6 M samples at 82 MHz, both with a real or imaginary
part that nearly cancels (re cos - im sin ~ 1e-10 of the terms): production's chgcentre is built with
FMA (`vfmsub132pd` / `vfmadd132pd` in `rotateVisibilities`), so the kernel uses llvm.fma the same way.

Full runs (lwacalim06, cores 0-23, 2 x A4000, GPU AOFlagger with the TTCalX kernels of
`exp/fastcal-gpu-aoflag`, 2026-12-02 02:09 input, `--bad-antennas 29,37,41,42,56,92`; the node's other
work kept to <= 2.5 busy cores of 0-23 at the start of each run; step wall times in s):

| run | commit | preparation | solve | applycal | delay | imaging | QA | wall |
|---|---|---|---|---|---|---|---|---|
| before_1 | 63dfab3 (`--prepare ms` path) | 45.2 | 10.7 | 11.7 | 11.3 | 101.5 | 9.4 | 188.6 |
| before_2 | 63dfab3 | 45.8 | 16.4 | 7.2 | 13.1 | 104.2 | 8.5 | 190.4 |
| before_3 | 63dfab3 | 44.5 | 10.9 | 7.7 | 13.6 | 103.9 | 7.9 | 183.0 |
| after_1 | 8338a1f (direct) | 26.4 | 9.9 | 7.1 | 12.3 | 103.2 | 8.5 | 163.0 |
| after_2 | 23a0987 (+ overlaps) | 24.3 | 10.5 | 7.2 | 12.5 | 102.7 | 8.8 | 161.4 |
| after_rt2 | 23a0987 `--rotate-threads 2` | 24.3 | 10.4 | 6.9 | 12.8 | 102.5 | 8.1 | 160.1 |
| after_3 | 8594d67 (+ async UVW, server start fix) | 23.5 | 10.5 | 7.2 | 11.5 | 102.4 | 8.4 | 160.9 |

Per subband (median / max over the 15, s): MS path build 8.3 / 8.4, chgcentre 9.7 / 10.6, read
5.0 / 5.1, antenna flags 2.4 / 2.5, AOFlagger incl. GPU queue 7.3 / 16.2, export 2.6 / 3.4; direct path
read 2.4 / 2.8, UVW (chgcentre -only-uvw, launched in 0.5 s, done during the read), rotation 2.0 / 2.2,
antenna flags 0.2 / 0.2, AOFlagger incl. queue 9.3 / 17.0, export 0.2 / 0.4 (its layout pass runs during
the AOFlagger wait).  The direct preparation is now bound by the GPU flagging: the servers are ready
~6.5 s after the start and flag a subband in 2.0 s each (8 subbands on one GPU: 16 s).  Its numba
rotation threads scale in isolation (55 MHz: 1.22 / 0.61 / 0.31 s with 1 / 2 / 4 threads) but not with
15 subbands in parallel (memory bandwidth), so `--rotate-threads` stays 1.

Validator against production (`--replay-production-badants` with production's log, commit 8594d67,
direct preparation, run 160.96 s wall, preparation 23.6 s): **all 53 criteria PASS**; `.B` max z 0.0078
(no flag disagreements), `.B.flagged` max z 0.0030 (no flag disagreements, none off the SNR edge), K
|dtau| p99 0.0017 ns, Cyg A / Cas A fluxes (48), image noise (worst 4.4 %), the result tree (723
files), both flag versions bitwise identical, QA PDFs.  With `--bad-antennas` instead of the replay (the
timing runs above) the MS path and the direct path both pass 52 of 53: the QA report then lacks
production's quoted lookup failure (`pdf.text`), as before this change.

Other paths of commit 8594d67, same input and replay: `--prepare ms` (the previous path through the
refactored code; preparation 46.1 s) all 53 PASS; `--from-stage solve` on a kept direct preparation
(data re-read and re-rotated from the input files) 52 of 53, only `pdf.text`, because a resumed run
does not re-log the replayed lookup (as before this change); `--solver cpu --write-calibrated-ms
--skip_imaging` all 44 table and flag-version criteria PASS (the QA criteria need images).

## Start on arrival

With `--watch` (replay of the 2026-12-02 main archive arrival from the real file mtimes, t0 = 02:09:00,
every file final 94 s after t0, 2-s polls; commit 26665692f0, production's bad-antenna list) all
subbands are ready at t0 + 102 s, prepared at t0 + 195 s, and the products are complete at
t0 + 333 s (production starts staging at t0 + 749 s).  Its tables validate like the staged run
(`.B` max z 0.023, no flag disagreements, file tree identical).

`validate --only B,B.flagged,K,QA,inventory,flagversions,pdf` restricts the comparison to some
sections.

## Determinism

The GPU solve sums chi2, gradients and Hessians with floating-point atomics whose order varies from
run to run, and CASA's unconverged iteration amplifies such rounding differences in low-SNR channels:
two runs on the same input differ by a few hundredths of PARAMERR in the gains (2026-12-02: max
0.028 sigma with the earlier per-integration solve; the four runs of the final solve on the main
input differ from CASA by at most 0.011-0.026 sigma), with an occasional SNR flag flip possible at
the threshold.  The CPU solver (`--solver cpu`) is
deterministic.  A deterministic GPU mode (ordered reductions) is not implemented.

## GPU AOFlagger (`--aoflagger-engine gpu`, 2026-12-02)

Staged 02:09 main input, lwacalim05 (2 x RTX A4000, cores 0-23, `nice 19`), bad antennas fixed
(29,37,41,42,56,92), two runs of each engine. "old GPU" = the first GPU kernels (fast-calibration 63dfab3 + TTCalX
1509a13), "new GPU" = branch `feature/fastcal-aoflag-gpu` (8fe1034..14b9c4a) with TTCalX `feature/aoflag-gpu` (kernels source_sha256 cb50580775b5...).

| engine | AOFlagger per subband, median / max [s] | preparation [s] | wall [s] |
|---|---|---|---|
| CPU (production: aoflag_worker, 15 x 2 processes) | 59.7 / 64.9, 61.4 / 64.4 | 96.3, 93.3 | 297.8, 240.3 |
| GPU, first kernels (63dfab3 + TTCalX 1509a13) | 8.2 / 15.1, 7.1 / 16.0 | 46.5, 47.0 | 219.5, 205.2 |
| GPU, `feature/fastcal-aoflag-gpu` (TTCalX feature/aoflag-gpu) | 2.3 / 6.3, 2.1 / 5.8 | 37.7, 37.9 | 181.9, 185.7 |

- Flags (post-AOFlagger flag backups, all 15 subbands, per correlation) vs the first CPU run: 0 differing of 4,294,287,360 in each of the five runs (first and new GPU kernels twice, CPU once more).
- Validator, CPU run as the reference: new kernels 53 / 53 PASS, first kernels 53 / 53 PASS (after the validator fix below: the flag-version autosave date is masked like its time, as the CPU and new-kernel runs were on either side of midnight).

## Imaging speed

Changes in CHANGELOG.md (Imaging).  The imaging stage was measured on its own: both
imager processes (2 x A4000, cores 0-23, nice 19) on one Stokes-I set of the 2026-12-02 main input.
Paired runs alternated the previous imager (2f64cc2) and the new one.  lwacalim01 was shared with other
jobs (load 5-15), and the small source products, which depend most on the CPU, vary by up to 2x
between runs.  GPU seconds per product (min / median):

| product | before (3 runs) | after (2 runs) |
|---|---|---|
| Cyg A spectrum | 24.5 / 42.9 | 21.8 / 22.2 |
| Cas A spectrum | 27.8 / 39.3 | 21.5 / 21.7 |
| Cyg A scintillation | 17.2 / 21.0 | 17.9 / 18.4 |
| Cas A scintillation | 18.0 / 19.1 | 16.3 / 18.6 |
| full sky 18-41 MHz | 33.6 / 41.2 | 27.6 / 28.0 |
| full sky 41-64 MHz | 50.9 / 57.0 | 38.4 / 38.6 |
| full sky 64-82 MHz | 30.1 / 33.4 | 22.7 / 22.8 |
| busier GPU, imaging wall | 116-161 (median 138) | 85-93 (median 89) |

The full-sky w bins were chosen by measurement: 1 / 4 / 6 / 8 bins gave 126 / 106 / 97 / 107 GPU
seconds for the three bands (6 terms per sample with 6 bins, 13 with one).  Image agreement with the
default 6 bins (full-pipeline runs of the release commit, lwacalim05, full-sky MFS images; rms of the
difference in units of the image noise, max |difference| in units of the peak; 18-41 / 41-64 / 64-82 MHz):

| comparison | rms / noise | max / peak |
|---|---|---|
| 6 bins vs 1 bin (`--fullsky-w-bins 1`), same code | 1.1e-3 / 9.7e-4 / 7.6e-4 | 2.8e-5 / 2.2e-5 / 3.1e-5 |
| two runs with 6 bins (cuFINUFFT's atomic spreading) | 1.0e-3 / 4.0e-5 / 2.5e-4 | 2.8e-5 / 5.8e-7 / 2.8e-6 |
| 6 bins vs the previous imager (2f64cc2) | 5.0e-4 / 8.7e-4 / 7.7e-4 | 1.2e-5 / 2.2e-5 / 3.1e-5 |
| 1 bin vs the previous imager | 1.0e-3 / 4.7e-4 / 2.9e-4 | 2.8e-5 / 6.0e-6 / 3.4e-6 |

All differences are at the 1e-3 level of the noise and well inside the gridding accuracy (1e-4 of the
peak).  (A first measurement with 4 bins gave 1.5e-3 and 3e-5 against one bin; two runs of the previous
imager 1.2e-3 and 1.4e-5.)  Beams agree to 1e-6.

Without the beam-fit worker processes, the next product ran while the previous product's restorations
fitted 96 beams in threads that held the GIL; a scintillation product then took 31-60 s instead of
16-19 s.  The worker processes fix this.

Independent verification of the imaging changes on a quiet node (full pipeline, 53b548f against
2f64cc2): the imaging step took 102-105 s before and 90-94 s after, -11 % (about -12 s).  This is the
figure to quote; the product times above were measured on a shared node.  The release runs below agree
(102-105 s -> 90 s).

Full pipeline runs, back to back (archive replay of the main input with production's bad antennas,
`run_fullval`-style, load 20-27 on the node): the imaging step took 122.0 s with the previous imager
(2f64cc2) and 98.8 s with the new one (53b548f).  Product GPU times summed: 220 s and 175 s.  Both
runs pass all 51 criteria.  The worst QA image noise was 4.22 % with the previous imager and 4.35 %
with the new one.  This is the Cas A scintillation t0004 edge case above, which varies between 4.2 and
4.4 % from run to run with either imager (the shadow run of 2f64cc2 had 4.35 %).  The worst full-sky
noise was 1.70 % (1.69 % before), and the Cyg A / Cas A fluxes agree with production to 1e-4.  A
repeat pair was not possible: another user's job then held 13 GB on GPU 0, and the bandpass solver
ran out of GPU memory.

## Release feature/fastcal-v1.1 (2026-12-03)

The three changes together (GPU AOFlagger, direct preparation, faster imager) with the new defaults: GPU
AOFlagger selected by `auto` (`--gpu-python` and `--aoflag-gpu-path` given, TTCalX `feature/aoflag-gpu`
9a22c14, `--aoflag-gpu-pin 9a22c14`), `--prepare direct`, 6 full-sky w bins.  Input: the 2026-12-02 02:09
main input restaged from the raw archive tars (`/lustre/pipeline/slow/*/2026-12-02/02/20261202_0209*`, 90
files) to the RAM disk; lwacalim05, cores 0-23 (`taskset -c 0-23 nice -n 10`), GPUs 0 and 1,
`--replay-production-badants` with production's log; every run validated against production's result
(`20261202_022213`).  Runs alternated with 2f64cc2 (main).  Step wall times in s:

| run | commit | preparation | solve | .B.flagged | applycal | delay | imaging | QA | wall | validator |
|---|---|---|---|---|---|---|---|---|---|---|
| base_3 | 2f64cc2 | 91.9 | 11.9 | 3.4 | 7.1 | 13.3 | 104.7 | 9.1 | 240.8 | 53 / 53 |
| base_4 | 2f64cc2 | 93.9 | 14.5 | 3.4 | 7.1 | 13.6 | 102.9 | 9.2 | 238.2 | 53 / 53 |
| base_5 | 2f64cc2 | 96.4 | 12.6 | 3.6 | 7.6 | 12.2 | 102.4 | 9.2 | 255.3 | 53 / 53 |
| relF_1 | release | 12.9 | 10.5 | 3.5 | 7.2 | 11.7 | 90.0 | 5.9 | 136.2 | 53 / 53 |
| relF_2 | release | 12.9 | 10.9 | 3.5 | 7.5 | 13.3 | 90.0 | 7.1 | 137.9 | 53 / 53 |
| relF_w1 | release, `--fullsky-w-bins 1` | 12.6 | 10.7 | 3.3 | 7.2 | 12.9 | 101.4 | 10.9 | 159.3 | 53 / 53 |
| relF_watch | release, `--watch` | 37.9 to all ready + 21.9 | 13.1 | 3.4 | 7.0 | 13.5 | 90.1 | 6.1 | 185.6 | 53 / 53 |

- Preparation per subband (median / max): 2f64cc2 build 7.2-8.4 / 8.7, chgcentre 9.5-10.1 / 10.8, read
  5.1-7.3 / 7.8, AOFlagger 58-61 / 67; release read 2.3-2.5 / 2.9, rotation 1.8-2.4 / 2.5, GPU AOFlagger
  including the queue 3.4-3.7 / 6.3, all 15 subbands on the GPU in every run (`run.log`: "AOFlagger engine
  gpu: 15 / 15 subbands on the GPU", kernels source cb50580775b5, commit 9a22c14).
- The configuration line of `run.log` and the run record's `configuration` name the engine and why (auto: GPU
  environment given), the GPUs, the kernel path and pin, the preparation (direct, UVW engine chgcentre)
  and the w bins.
- `--fullsky-w-bins 1` images in 101 s, as the previous imager does (102-105 s): with the cost table that
  follows the w bins the GPUs stay balanced.
- `--watch`: the files are taken from the archive as they are found complete (here all at once, the night
  being archived): all subbands staged and ready 37.9 s after the start, prepared 21.9 s later, products
  complete at 185.6 s.  The shadow run of 2f64cc2 with `--watch` on the same night (lwacalim01) took 326 s.
- Validator: `.B` max z 0.008-0.018 (reference PARAMERR units) and no `.B` flag disagreement;
  `.B.flagged` 0-2 flag disagreements of 2 027 520 (limit 5; 2f64cc2's runs 0-2); K |dtau| p99 0.0017 ns;
  worst QA image noise 4.2-4.4 % (Cas A scintillation t0004, as in 2f64cc2's runs); result tree (723
  files), both flag versions bitwise identical, QA PDFs.
- The first run after the RAM disk was emptied compiles the CuPy and GPU AOFlagger kernels (2f64cc2: 286 s,
  release: 158 s with a 23 s AOFlagger server start); the table uses warm caches, as in daily use.  A
  2f64cc2 run reported its commit as "unknown" (the git query timed out on Lustre); its code was 2f64cc2.
