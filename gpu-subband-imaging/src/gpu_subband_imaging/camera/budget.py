"""GPU memory budget of a camera-mode band (docs/v6_camera.md section 7).

The stream engine holds the streaming flagger's state and runs snapshot imaging in one CuPy pool, capped at
``camera.engine_pool_gb``; the zest daemon (Julia) and the CUDA contexts share the GPU with it, and so does the
products engine when ``camera.products_gpu`` is the stream's GPU.  ``check`` compares what the band needs with
the pool limit and the device, from the flagger's own estimate (TTCalX ``camera_flag.estimate_memory``), the
snapshot imager's peak for the band's image size and the configured shares of the rest:

  pool   flagger state + the window strategy's kept work + max(the larger flagger step + the imager's resident
         share, the imager's peak) + a fragmentation allowance > ``camera.engine_pool_gb``: the stream engine runs
         out of its pool (2026-12-03, 73 MHz, store float32: 8.6 GB of state, OOM at the 22nd snapshot).  The
         flagger steps and the imaging take turns on the engine's one GPU thread, but the imager keeps its plans,
         tables and NUFFT buffers (~70 % of its peak) through a step, so the peak is the lane step's.  An error:
         ``camera.budget_check: refuse`` (default) stops the run at the first snapshot with the numbers; ``warn``
         only logs them.
  device the pool LIMIT (CuPy keeps freed blocks until the limit, so the pool can reach it whatever the need) +
         the engine's context + the cuFINUFFT arrays outside the pool + ``camera.zest_gpu_gb`` (+ the products
         engine's pool limit and context on a shared GPU) > the GPU's memory - ``DEVICE_MARGIN_GB``.  A warning:
         the daemon's share is a typical value, not a limit (its soft limit is v3.zest_soft_memory_limit).
  host   the full lane's host ring > MemAvailable: a warning.

Measured on A4000s (16.89 GB usable, cudaMemGetInfo; 61776 x 48, float16, zenith-path imaging, products engine on
the other GPU, row_batch 2048 / lane_mem_gb 2 / engine_pool_gb 14): stream pool high-water 13.62 / 13.51 / 12.04 /
10.59 GB at 73 / 82 / 41 / 32 MHz (3122 / 3122 / 2357 / 1507 px), device 16.18 / 16.04 / 15.20 / 12.88 GB; this
model gives 14.05 / 14.05 / 12.20 / 10.76 for the pool and 17.26 (the 14 GB limit) for the device.
"""
from __future__ import annotations

from typing import Dict, List, Optional

ENGINE_CONTEXT_GB = 0.51     # CUDA context + allocations outside CuPy's pool, per engine (idle products engine)
NUFFT_OUTSIDE_POOL_GB = 0.25  # cuFINUFFT's sort / index arrays (cudaMalloc, not the pool): a busy engine's 0.62-0.75
IMAGING_RESIDENT = 0.70      # share of the imager's peak still held while a flagger step runs (fit: 4 bands)
FRAGMENTATION_GB = 0.20      # pool fragmentation allowance (the fit's largest shortfall is 0.05 GB)
DEVICE_MARGIN_GB = 0.5       # free device memory kept at the worst case
BUDGET_MODES = ("refuse", "warn", "off")

# snapshot imager's GPU peak per snapshot: zenith path (TTCALX_SNAP_ZEN, part of TTCALX_V5; the larger) =
# 0.37 GB + 629 bytes per pixel, i.e. 1.8 / 3.9 / 6.5 GB at the 1507 / 2357 / 3122 px tiers (TTCalX README; the
# production path needs 1.3 / 2.3 / 3.4 GB)
IMAGING_BASE_GB = 0.37
IMAGING_BYTES_PER_PIXEL = 629.0


def imaging_peak_gb(pixels: int) -> float:
    """The snapshot imager's GPU peak for a pixels x pixels image (the zenith path's, which bounds production's)."""
    return IMAGING_BASE_GB + IMAGING_BYTES_PER_PIXEL * float(pixels) ** 2 / 1e9


def check(flagger: Dict[str, int], pool_gb: float, imaging_gb: float, zest_gb: float, products_gb: float = 0.0,
          device_total_gb: Optional[float] = None, host_available_gb: Optional[float] = None) -> Dict[str, object]:
    """The band's budget.  flagger: camera_flag.estimate_memory (bytes: device_state, device_kept, device_step,
    device_work, host; without the split, TTCalX < the camera-mem change, all of device_work counts as step);
    imaging_gb: the snapshot imager's peak (imaging_peak_gb); products_gb: the products engine's share of this GPU
    (its pool limit + context; 0 on another GPU).  Returns the numbers (GB) with ``errors`` (pool) and
    ``warnings`` (device, host) as text."""
    state = flagger["device_state"] / 1e9
    work = flagger["device_work"] / 1e9
    kept = flagger.get("device_kept", 0) / 1e9
    step = flagger["device_step"] / 1e9 if "device_step" in flagger else work - kept
    host = flagger.get("host", 0) / 1e9
    imaging = float(imaging_gb)
    resident = IMAGING_RESIDENT * imaging
    pool_need = state + kept + max(step + resident, imaging) + FRAGMENTATION_GB
    outside = ENGINE_CONTEXT_GB + NUFFT_OUTSIDE_POOL_GB
    device_need = float(pool_gb) + outside + float(zest_gb) + float(products_gb)
    device_limit = None if not device_total_gb else float(device_total_gb) - DEVICE_MARGIN_GB
    errors: List[str] = []
    warnings: List[str] = []
    if pool_need > pool_gb:
        errors.append(f"the stream engine's CuPy pool needs {pool_need:.1f} GB (flagger state {state:.1f} + kept work "
                      f"{kept:.1f} + max(flagger step {step:.1f} + imager resident {resident:.1f}, imaging peak "
                      f"{imaging:.1f}) + fragmentation {FRAGMENTATION_GB:.1f}) but camera.engine_pool_gb is "
                      f"{pool_gb:.1f}: it would run out of memory (store float32 needs twice the float16 state; use "
                      f"store: float16, a smaller camera.row_batch / lane_mem_gb, lane: binned, or a GPU with more "
                      f"memory)")
    if device_limit is not None and device_need > device_limit:
        warnings.append(f"the GPU may not hold the band with {DEVICE_MARGIN_GB:.1f} GB to spare: {device_need:.1f} GB "
                        f"(stream pool limit {pool_gb:.1f} + context and cuFINUFFT {outside:.2f} + zest {zest_gb:.1f}"
                        + (f" + products engine {products_gb:.1f}" if products_gb else "")
                        + f") of {device_total_gb:.1f} GB; lower camera.engine_pool_gb (>= the pool need "
                        f"{pool_need:.1f})")
    if host_available_gb is not None and host > host_available_gb:
        warnings.append(f"the flagger's host ring needs {host:.1f} GB, MemAvailable is {host_available_gb:.1f} GB")
    return dict(flagger_state_GB=state, flagger_work_GB=work, flagger_kept_GB=kept, flagger_step_GB=step,
                flagger_host_GB=host, imaging_GB=imaging, imaging_resident_GB=resident,
                fragmentation_GB=FRAGMENTATION_GB, pool_need_GB=pool_need, pool_limit_GB=float(pool_gb),
                outside_pool_GB=outside, zest_GB=float(zest_gb), products_GB=float(products_gb),
                device_need_GB=device_need, device_total_GB=device_total_gb, device_margin_GB=DEVICE_MARGIN_GB,
                device_free_GB=None if not device_total_gb else float(device_total_gb) - device_need,
                host_available_GB=host_available_gb, errors=errors, warnings=warnings)


def mem_available_gb() -> Optional[float]:
    """MemAvailable of /proc/meminfo in GB (None where there is none)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    return None
