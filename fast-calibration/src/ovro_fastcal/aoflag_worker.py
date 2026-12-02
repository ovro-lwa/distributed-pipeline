"""AOFlagger strategy run on a subband data directory through AOFlagger's Python bindings.

Equivalent to ``aoflagger -strategy <lua> <subband.ms>`` (what production runs on its concatenated
MS) for this data, with the same flags:

* AOFlagger flags each cross-correlation baseline as one time x frequency image set (the 4
  correlations as 8 real/imaginary images; ``aoflagger::ImageSet`` with 8 images = XX XY YX YY);
  the existing flags form the initial mask and stay set (the strategy's exclude_original_flags).
* The executable writes one mask to all correlations and leaves autocorrelations and FLAG_ROW
  unchanged (checked on production's post-AOFlagger flag version, 2026-12-02: flags identical
  across correlations, no autocorrelation flagged, FLAG_ROW only on the antenna-flagged rows).
  The flags of the 4 correlations are identical on input (antenna flags), so their OR is the mask.
* The strategy's only metadata-dependent call is ``collect_statistics`` (QUALITY tables of the MS,
  not a product); without metadata it is skipped.  Statistics do not influence the flags.
* A baseline whose time x frequency image is fully flagged is not run: AOFlagger only adds flags,
  so its output equals its input (as the gsi pipeline's AOFlagger step, v3 aoflag_hour).

The executable's equality with this module is checked bitwise on real data (fast-calibration
validation, 2026-12-02 main input, all 15 subbands).

Runs in the Python that has the ``aoflagger`` module (AOFlagger >= 3.2.1; on calim that is the
``development`` env, Python 3.6), so this module uses only numpy and the standard library and is
Python 3.6 compatible.  Usage::

    python -m ovro_fastcal.aoflag_worker <subband data dir> <strategy.lua> [<processes>]

The directory holds vis.npy (nrow, nchan, 4) complex64, flag.npy (nrow, nchan, 4) bool (updated in
place), antenna1.npy, antenna2.npy and time.npy (data.SubbandData layout).  Prints one line
``AOFLAG {json stats}``.
"""
import json
import multiprocessing
import os
import sys
import time

import numpy as np


def baseline_rows(a1, a2, t):
    """(nbl, nt) row indices of the cross-correlation baselines, each row of the result in time order.

    Every baseline must be present once per integration (true for OVRO-LWA correlator output)."""
    cross = np.flatnonzero(a1 != a2)
    order = cross[np.lexsort((t[cross], a2[cross], a1[cross]))]
    nt = np.unique(t).size
    if order.size % nt:
        raise ValueError("baselines are not all present in every integration")
    rows = order.reshape(-1, nt)
    if not (np.all(a1[rows] == a1[rows[:, :1]]) and np.all(a2[rows] == a2[rows[:, :1]])):
        raise ValueError("baselines are not all present in every integration")
    return rows


def check_bindings(aoflagger):
    """AOFlagger 3.2.0's Python FlagMask.set_buffer misreads bool buffers (fixed in 3.2.1): refuse it."""
    af = aoflagger.AOFlagger()
    m = np.random.RandomState(1).rand(7, 13) > 0.7          # (channels, times)
    mask = af.make_flag_mask(13, 7, False)
    mask.set_buffer(np.ascontiguousarray(m))
    if not np.array_equal(np.asarray(mask.get_buffer(), dtype=bool), m):
        raise RuntimeError("this AOFlagger's Python FlagMask does not round-trip a bool mask; "
                           "AOFlagger >= 3.2.1 is needed")


def _work(args):
    """Flag the baselines `rows` (nbl, nt) of one data directory (worker process)."""
    data_dir, strategy, rows = args
    import aoflagger
    af = aoflagger.AOFlagger()
    st = af.load_strategy_file(strategy)
    vis = np.load(os.path.join(data_dir, "vis.npy"), mmap_mode="r")
    flag = np.load(os.path.join(data_dir, "flag.npy"), mmap_mode="r+")
    nt, nf = rows.shape[1], vis.shape[1]
    n_run = n_skip = before = after = 0
    for r in rows:
        f = np.asarray(flag[r])                              # (nt, nf, 4)
        init = f.any(axis=2)                                 # (nt, nf)
        before += int(init.sum())
        if init.all():
            n_skip += 1
            after += init.size
            continue
        d = np.asarray(vis[r])
        iset = af.make_image_set(nt, nf, 8)
        for p in range(4):                                   # buffers are [channel][time]
            iset.set_image_buffer(2 * p, np.ascontiguousarray(d[:, :, p].real.T, dtype=np.float32))
            iset.set_image_buffer(2 * p + 1, np.ascontiguousarray(d[:, :, p].imag.T, dtype=np.float32))
        mask = af.make_flag_mask(nt, nf, False)
        mask.set_buffer(np.ascontiguousarray(init.T))
        new = np.asarray(st.run(iset, mask).get_buffer(), dtype=bool).T | init
        n_run += 1
        after += int(new.sum())
        if (new != init).any():
            flag[r] = f | new[:, :, None]
    flag.flush()
    return n_run, n_skip, before, after


def flag_subband(data_dir, strategy, procs=1):
    """Run the strategy on every cross baseline of `data_dir`, OR-ing the result into flag.npy; returns stats."""
    import aoflagger
    t0 = time.time()
    check_bindings(aoflagger)
    a1 = np.load(os.path.join(data_dir, "antenna1.npy"))
    a2 = np.load(os.path.join(data_dir, "antenna2.npy"))
    t = np.load(os.path.join(data_dir, "time.npy"))
    rows = baseline_rows(a1, a2, t)
    procs = max(1, min(int(procs), len(rows)))
    jobs = [(data_dir, strategy, rows[k::procs]) for k in range(procs)]
    if procs > 1:
        with multiprocessing.get_context("spawn").Pool(procs) as pool:
            res = pool.map(_work, jobs)
    else:
        res = [_work(jobs[0])]
    n_run, n_skip, before, after = (sum(x[i] for x in res) for i in range(4))
    n = rows.size * np.load(os.path.join(data_dir, "vis.npy"), mmap_mode="r").shape[1]
    return dict(baselines=int(len(rows)), run=n_run, skipped_fully_flagged=n_skip, procs=procs,
                flag_frac_before=before / max(1, n), flag_frac_after=after / max(1, n),
                seconds=round(time.time() - t0, 2))


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    stats = flag_subband(a[0], a[1], int(a[2]) if len(a) > 2 else 1)
    print("AOFLAG " + json.dumps(stats), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
