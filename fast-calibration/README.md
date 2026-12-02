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
| 1 concat + FIELD_ID + chgcentre | CASA `concat` of 90 files, chgcentre | `prepare`: one MS per subband (TaQL), same `set_phase_center` |
| 1 antenna flags | MNC + config lists, `flagdata` | `flagging`: same list rule, numpy flags |
| 1 AOFlagger | full-band MS | `flagging`: same strategy per subband MS, in parallel |
| 2 sky model | `add_sky_model.main` + `ft` | production `add_sky_model.main(apply_model=False)` + `model.predict` |
| 3 bandpass | CASA `bandpass` (98 min) | `averaging` + `bandpass` (CASA VisCalSolver2 replica), `caltable` |
| 3 `.B.flagged` | `run_bandpass_flagging` | unchanged production function |
| 3 applycal | CASA `applycal` | `applycal` (numpy) into per-subband calibrated MSs |
| 4 delay K | CASA `gaincal` | `delay` |
| 5 imaging | 7 serial WSClean runs | `imaging` |
| 6 QA | `qa.run_qa` | `qa` (production QA, parallel) |

## Running

In the `py38_orca_nkosogor` environment (CASA 6.5, python-casacore, AOFlagger, chgcentre):

```
PYTHONPATH=fast-calibration/src taskset -c 0-23 python -m ovro_fastcal <input_dir> \
    --output-dir <parent_output_dir> --scratch-dir /dev/shm/fastcal \
    [--bad-antennas 29,37,41,42,56,92] [--no_move_results] [--keep-scratch]
```

`<input_dir>` holds the 90 calibration MSs as staged by `run_daily_cal_lst.py`.  Results go to
`<parent_output_dir>/<date>/<LST>h/successful/<stamp>/{tables,QA,ms}` as in production.  The
scratch directory needs ~2.5 GB per subband (RAM disk recommended).  `--bad-antennas` replaces the
live MNC lookup with a fixed list for reproducible reruns.

## Tests

```
PYTHONPATH=fast-calibration/src python -m pytest fast-calibration/tests
```

Unit tests use synthetic data (solver: known gains, refant convention, SNR and minblperant rules;
model prediction; caltable write/read round trip; applycal).  `tests/integration/` compares a run
on a small real-data subset with the production CASA steps on the same subset.

## Validation

See `SPEC.md` (behaviour) and the validation summary below (filled from the 2026-12-02 runs).
