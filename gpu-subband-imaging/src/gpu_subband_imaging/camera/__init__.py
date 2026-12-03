"""gsi v6 camera mode (``mode: camera``, docs/v6_camera.md).

One streaming worker per band processes snapshots as they arrive: prep -> peel -> the streaming flagger
(TTCalX ``ttcalx_imager.camera_flag``) -> image the snapshots whose flags are final -> compact records in a
rolling band-hour store -> 10-min images as each 10 min is final, 1-h images at the end of the hour.

Modules (orchestration only; the flagger and the imager are TTCalX's):
  source    input sources: replay (tars / a manifest, real-time or faster pacing) and the stream interface
  schedule  LST hours, 10-min intervals and their completion (pure bookkeeping)
  qa        causal pilot V QA and the causal movie colour scale
  metrics   per-snapshot latency, GPU time per stage, memory high-water, band-hour summaries
  products  names and placement of the camera's 10-min / 1-h products, the band-hour provenance
  worker    CameraRun: the streaming band worker (``gsi camera``)
"""
