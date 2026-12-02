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
