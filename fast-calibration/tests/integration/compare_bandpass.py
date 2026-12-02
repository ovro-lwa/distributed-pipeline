"""Compare a fast-pipeline bandpass table with a CASA one (same input data).

usage: python compare_bandpass.py FAST.B CASA.B [--max-z-p99 1.0] [--max-flag-diff 1e-3]

Matches SPWs by first channel frequency, so a per-subband CASA reference (one SPW per table, merged
or not) can be compared with the full-band fast table.  Prints per-SPW statistics of
|g_fast - g_casa| / PARAMERR_casa, amplitude ratio, phase difference, flag and SNR agreement, and
exits non-zero if the thresholds are exceeded.
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict

import numpy as np


def _load(path: str) -> Dict[int, Dict[str, np.ndarray]]:
    from casacore.tables import table
    t = table(path, ack=False)
    cols = {c: t.getcol(c) for c in ("SPECTRAL_WINDOW_ID", "ANTENNA1", "CPARAM", "PARAMERR", "SNR", "FLAG")}
    t.close()
    s = table(path + "/SPECTRAL_WINDOW", ack=False)
    f0 = s.getcol("CHAN_FREQ")[:, 0]
    s.close()
    out = {}
    for spw in np.unique(cols["SPECTRAL_WINDOW_ID"]):
        r = np.where(cols["SPECTRAL_WINDOW_ID"] == spw)[0]
        r = r[np.argsort(cols["ANTENNA1"][r])]
        out[int(round(f0[spw] / 1e3))] = {k: v[r] for k, v in cols.items()}
    return out


def compare(fast: str, ref: str) -> Dict[str, float]:
    F, R = _load(fast), _load(ref)
    zs, nflag_diff, ntot = [], 0, 0
    for key in sorted(R):
        if key not in F:
            print(f"{key / 1e3:7.3f} MHz: missing in {fast}")
            continue
        f, r = F[key], R[key]
        ok = ~f["FLAG"] & ~r["FLAG"]
        z = np.abs(f["CPARAM"] - r["CPARAM"])[ok] / r["PARAMERR"][ok]
        amp = np.abs(f["CPARAM"][ok]) / np.abs(r["CPARAM"][ok])
        ph = np.degrees(np.angle(f["CPARAM"][ok] / r["CPARAM"][ok]))
        dif = f["FLAG"] != r["FLAG"]
        nflag_diff += int(dif.sum())
        ntot += dif.size
        zs.append(z)
        ants = np.where(dif.any(axis=(1, 2)))[0]
        print(f"{key / 1e3:7.3f} MHz  z p50 {np.median(z):.3f} p95 {np.percentile(z, 95):.3f} "
              f"p99 {np.percentile(z, 99):.3f} max {z.max():.2f}  amp-1 p99 {np.percentile(np.abs(amp - 1), 99):.1e}  "
              f"phase p99 {np.percentile(np.abs(ph), 99):.3f} deg  SNR ratio p50 "
              f"{np.median(f['SNR'][ok] / r['SNR'][ok]):.4f}  flags {int(f['FLAG'].sum())}/{int(r['FLAG'].sum())} "
              f"differ {int(dif.sum())} (antennas {ants.tolist()[:10]})")
    z = np.concatenate(zs)
    res = {"z_p50": float(np.median(z)), "z_p95": float(np.percentile(z, 95)), "z_p99": float(np.percentile(z, 99)),
           "z_max": float(z.max()), "flag_diff_frac": nflag_diff / max(ntot, 1)}
    print("ALL", " ".join(f"{k} {v:.4g}" for k, v in res.items()))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fast")
    ap.add_argument("ref")
    ap.add_argument("--max-z-p99", type=float, default=1.0)
    ap.add_argument("--max-flag-diff", type=float, default=1e-3)
    a = ap.parse_args()
    res = compare(a.fast, a.ref)
    ok = res["z_p99"] <= a.max_z_p99 and res["flag_diff_frac"] <= a.max_flag_diff
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
