"""Camera-mode building blocks without a GPU: input sources, LST-hour / 10-min bookkeeping, causal QA and movie
scale, the ordered release of results, metrics."""
import json
import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from gpu_subband_imaging import hour_lst, lst
from gpu_subband_imaging.camera import products as cproducts
from gpu_subband_imaging.camera import qa as cqa
from gpu_subband_imaging.camera import schedule
from gpu_subband_imaging.camera import budget
from gpu_subband_imaging.camera.metrics import MemWatch, Metrics, high_water
from gpu_subband_imaging.camera.source import (ReplaySource, StreamSource, list_inputs, make_source, read_manifest,
                                               stamp_of)

T0 = datetime(2026, 12, 2, 4, 9, 10)


def _stamps(n, band=55, start=T0, step=10):
    return [f"{(start + timedelta(seconds=step * i)).strftime('%Y%m%d_%H%M%S')}_{band}MHz" for i in range(n)]


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, dt):
        self.slept.append(dt)
        self.t += dt


# ---------------------------------------------------------------------------------------------- sources

def test_replay_orders_dedupes_and_paces_in_real_time():
    st = _stamps(4)
    paths = [f"/d/a/{s}.ms.tar" for s in reversed(st)] + [f"/d/b/{st[1]}.ms.tar"]
    clk = Clock()
    src = ReplaySource(paths, speed=1.0, clock=clk, sleep=clk.sleep)
    got = list(src)
    assert [a.stamp for a in got] == st
    assert [a.arrival - 1000.0 for a in got] == [0.0, 10.0, 20.0, 30.0]
    assert src.describe()["n"] == 4 and src.describe()["first"] == st[0]


def test_replay_speed_factor_and_asap():
    st = _stamps(3)
    clk = Clock()
    got = list(ReplaySource([f"/x/{s}.ms.tar" for s in st], speed=5.0, clock=clk, sleep=clk.sleep))
    assert [round(a.arrival - 1000.0, 6) for a in got] == [0.0, 2.0, 4.0]
    clk = Clock()
    list(ReplaySource([f"/x/{s}.ms.tar" for s in st], speed=None, clock=clk, sleep=clk.sleep))
    assert clk.slept == []
    with pytest.raises(ValueError):
        ReplaySource([], speed=0)


def test_replay_close_stops_and_stream_is_an_interface():
    st = _stamps(5)
    src = ReplaySource([f"/x/{s}.ms.tar" for s in st], speed=None)
    out = []
    for a in src:
        out.append(a)
        src.close()
    assert len(out) == 1
    with pytest.raises(NotImplementedError):
        list(StreamSource())
    assert isinstance(make_source("stream", [], None), StreamSource)
    with pytest.raises(ValueError):
        make_source("kafka", [], None)


def test_manifest_and_listing(tmp_path):
    st = _stamps(3)
    mf = tmp_path / "m.txt"
    mf.write_text("# inputs\n\n" + "\n".join(f"/d/{s}.ms.tar" for s in st) + "\n")
    assert read_manifest(str(mf)) == [f"/d/{s}.ms.tar" for s in st]
    assert stamp_of("/a/20261202_040910_55MHz_averaged.ms.tar") == "20261202_040910_55MHz"
    with pytest.raises(ValueError):
        stamp_of("/a/readme.txt")
    root = tmp_path / "slow"
    for s in st:
        p = root / "55MHz" / "2026-12-02" / "04" / f"{s}.ms.tar"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    (root / "55MHz" / "2026-12-02" / "04" / "notes.txt").write_text("x")
    got = list_inputs(str(root), 55, "2026-12-02", "all", [], True)
    assert [stamp_of(p) for p in got] == st


# ---------------------------------------------------------------------------------------------- schedule

def test_lst_hour_bounds():
    t = T0
    start, end = schedule.lst_hour_bounds(t, 1, lst_at=1.25)
    assert abs((t - start).total_seconds() - 0.25 * 3600 / schedule.SIDEREAL_RATE) < 1e-6
    assert abs((end - start).total_seconds() - 3600 / schedule.SIDEREAL_RATE) < 1e-6
    s2, _ = schedule.lst_hour_bounds(t, 1, lst_at=0.9)          # just before the hour: it starts shortly
    assert s2 > t


def test_interval_bounds_are_hour_modes():
    for n in range(0, 400):
        assert schedule.interval_bounds(n) == [int(math.floor(k * n / 6)) for k in range(7)]


def _book(**qa):
    # LST = 1.0 at T0, so hour 01h starts at T0
    lst_of = lambda t: 1.0 + (t - T0).total_seconds() / 3600 * schedule.SIDEREAL_RATE     # noqa: E731
    return schedule.HourBook(lst_of=lst_of, **qa)


CADENCE = 10.0307                       # OVRO-LWA frames: integer-second stamps 10 s apart, an 11-s step every ~33


def _frames(n, start=T0, dt=CADENCE, offset=0.4):
    """(stem, start time) of n frames at the real cadence, stamps truncated to the second as the recorder's."""
    out = []
    for i in range(n):
        t = start + timedelta(seconds=offset + i * dt)
        t = t.replace(microsecond=0)
        out.append((f"{t.strftime('%Y%m%d_%H%M%S')}_55MHz", t))
    return out


def _hour_mode(stems):
    """10-min memberships and <mid> names of hour mode (hour_lst.place_products) for a band-hour's stems."""
    times = sorted(lst.frame_time(s) + timedelta(seconds=5) for s in stems)
    b = [int(math.floor(k * len(stems) / 6)) for k in range(7)]
    return {k: (tuple(sorted(stems)[b[k]:b[k + 1]]), hour_lst._mid(times[b[k]:b[k + 1]]))
            for k in range(6) if b[k + 1] > b[k]}


def _camera(made):
    return {k: (tuple(m), schedule.mid_time(cproducts.centre_times(m))) for k, m in made.items() if m}


def _drive(frames, skip=(), fail=(), group="01h"):
    """Push the frames into a HourBook in time order, image each at once; returns (book, interval events with the
    number of frames pushed when each came, the final membership per interval)."""
    b = _book()
    ev, final = [], {}
    for i, (st, t) in enumerate(frames):
        if st in skip:
            continue
        b.add(st, t, group, 1)
        b.done(st, st not in fail)
        for kind, h, iv in b.events():
            ev.append((i, kind, iv))
            if iv is not None:
                final[iv.index] = iv.stems
    b.close_all()
    for kind, h, iv in b.events():
        ev.append((len(frames), kind, iv))
        if iv is not None:
            final[iv.index] = iv.stems
    return b, ev, {k: v for k, v in final.items() if v}


def test_hourbook_full_hour_makes_hour_mode_intervals_early_and_once():
    """A full LST hour at the real cadence: every 10-min interval is made once, as soon as its last snapshot is
    imaged, with hour mode's snapshots and name."""
    start, end = schedule.lst_hour_bounds(T0, 1, 1.0)
    frames = [f for f in _frames(400) if f[1] < end]
    assert 357 <= len(frames) <= 359
    b, ev, final = _drive(frames)
    ivs = [(i, iv) for i, kind, iv in ev if kind == "interval"]
    assert [iv.index for _, iv in ivs] == list(range(6)) and not any(iv.replaces for _, iv in ivs)
    bnd = schedule.interval_bounds(len(frames))
    for i, iv in ivs:
        assert i == bnd[iv.index + 1] - 1                       # made when its last snapshot was imaged
    assert [kind for _, kind, _ in ev][-1] == "hour"
    assert _camera(final) == _hour_mode([st for st, _ in frames])
    assert b.hours["01h"].redone == 0
    assert abs(b.cadence() - CADENCE) < 0.01


def test_hourbook_missing_and_failed_snapshots_give_hour_mode_names():
    """Inputs missing in interval 1 and a snapshot that failed imaging in interval 4 (the 32 MHz case): the
    intervals made early whose snapshots changed are made again at the end of the hour, the rest stay; the final
    set is hour mode's on the imaged snapshots."""
    start, end = schedule.lst_hour_bounds(T0, 1, 1.0)
    frames = [f for f in _frames(400) if f[1] < end]
    stems = [st for st, _ in frames]
    skip = {stems[70], stems[71], stems[90]}
    fail = {stems[250]}
    b, ev, final = _drive(frames, skip=skip, fail=fail)
    ok = [s for s in stems if s not in skip | fail]
    assert _camera(final) == _hour_mode(ok)
    redo = [iv.index for _, kind, iv in ev if kind == "interval" and iv.replaces]
    assert redo and set(redo) <= {2, 3, 4, 5}                 # intervals 0 and 1 kept their snapshots
    h = b.hours["01h"]
    assert h.redone == len(redo)
    assert len(final) == 6


def test_hourbook_partial_hour_and_stream_end():
    """A stream that ends 13 min into an hour: hour mode splits what there is into 6; so does camera mode, making
    again at the end the intervals made under the full-hour prediction."""
    frames = _frames(78)
    b, ev, final = _drive(frames)
    assert _camera(final) == _hour_mode([st for st, _ in frames])
    early = [iv.index for i, kind, iv in ev if kind == "interval" and i < len(frames)]
    redo = [iv.index for _, kind, iv in ev if kind == "interval" and iv.replaces]
    assert early == [0] and redo == [0]                        # interval 0 (59 snapshots) made early, then again
    assert [kind for _, kind, _ in ev][-1] == "hour"
    assert b.events() == []                                    # each once
    b.forget("01h")
    assert not b.hours and not b.where


def test_hourbook_empty_interval_removes_an_early_product():
    """An hour that ends with fewer than 6 imaged snapshots: an interval made earlier that is now empty is
    removed (an event without snapshots that replaces it)."""
    frames = _frames(70)
    b = _book()
    for st, t in frames:
        b.add(st, t, "01h", 1)
        b.done(st, True)
    first = [iv for _, _, iv in b.events() if iv is not None]
    assert [iv.index for iv in first] == [0]
    b2 = _book()
    for st, t in frames[:4]:
        b2.add(st, t, "01h", 1)
        b2.done(st, True)
    b2.hours["01h"].made[3] = ("x",)                          # as if made under a larger prediction
    b2.close_all()
    ev = b2.events()                                          # 4 snapshots: bounds 0 0 1 2 2 3 4, interval 3 empty
    gone = [iv for k, _, iv in ev if k == "interval" and iv.index == 3]
    assert gone and gone[0].stems == [] and gone[0].replaces


def _qa_rms(n, seed=3):
    """Pilot V rms of a band-hour where the causal (trailing, from the hour's start) and hour-relative decisions
    disagree both ways: an outlier before the trailing reference exists (hour only), a stretch where the noise
    is low and then a mild rise the trailing reference calls high (causal only), and common outliers."""
    rng = np.random.default_rng(seed)
    rms = 1.0 + 0.01 * rng.standard_normal(n)
    rms[:120] = 0.8 + 0.005 * rng.standard_normal(120)     # quiet first 20 min
    rms[5] = 2.0                                             # before min_history: the hour rule only
    rms[125:131] = 0.95                                      # the step up: high for the trailing reference only
    rms[200] = 3.0                                           # both
    rms[300] = 0.3                                           # both (low)
    return [float(x) for x in rms]


def test_hourbook_hour_relative_qa_redoes_the_intervals_it_changes():
    """Intervals made early leave out the causal QA's rejections; at the end of the hour the hour-relative
    decision (hour mode's rule on the hour's values) is taken and every interval whose exclusions differ is made
    again, the others stay: the final 10-min set has hour mode's membership, names and exclusions."""
    start, end = schedule.lst_hour_bounds(T0, 1, 1.0)
    frames = [f for f in _frames(400) if f[1] < end]
    stems = [st for st, _ in frames]
    rms = dict(zip(stems, _qa_rms(len(stems))))
    trailing = cqa.TrailingQA(window=360, min_history=30)
    causal = {st for st in stems if trailing.decide(rms[st])["rejected"]}
    bad, _, _ = hour_lst.qa_reject([rms[st] for st in stems])
    hour = {stems[i] for i in bad}
    assert causal - hour and hour - causal                     # they disagree both ways
    asked = []

    def hour_qa(h):
        asked.append(h.group)
        return set(hour)
    b = _book(causal_qa=lambda h, mem: {s for s in mem if s in causal}, hour_qa=hour_qa)
    made_with, final = {}, {}
    for st, t in frames:
        b.add(st, t, "01h", 1)
        b.done(st, True)
        for kind, h, iv in b.events():
            assert iv is not None and not iv.final                 # all early: no missing snapshots
            assert iv.exclude == [s for s in iv.stems if s in causal]
            made_with[iv.index] = list(iv.exclude)
            final[iv.index] = iv
    assert sorted(made_with) == list(range(6)) and not asked
    b.close_all()
    ev = b.events()
    assert asked == ["01h"] and [k for k, _, _ in ev][-1] == "hour"
    redo = [iv for k, _, iv in ev if k == "interval"]
    for iv in redo:
        assert iv.final and iv.replaces and iv.qa_redo
        assert iv.stems == final[iv.index].stems                 # the same snapshots, other exclusions
        final[iv.index] = iv
    want = {k for k in range(6) if made_with[k] != [s for s in final[k].stems if s in hour]}
    assert want and {iv.index for iv in redo} == want and len(want) < 6
    h = b.hours["01h"]
    assert h.redone == h.redone_qa == len(want) and h.rejected == hour
    for k, iv in final.items():                                  # hour mode's interval and its exclusions
        assert iv.exclude == [s for s in iv.stems if s in hour]
    assert _camera({k: iv.stems for k, iv in final.items()}) == _hour_mode(stems)
    assert b.events() == []


def test_hourbook_qa_redo_with_a_count_change():
    """A snapshot that fails imaging late in the hour moves the later intervals (made again for the count); an
    earlier interval whose snapshots stay but whose exclusions change is made again for the QA only."""
    start, end = schedule.lst_hour_bounds(T0, 1, 1.0)
    frames = [f for f in _frames(400) if f[1] < end]
    stems = [st for st, _ in frames]
    fail = stems[250]
    b = _book(causal_qa=lambda h, mem: set(), hour_qa=lambda h: {stems[5]})
    for st, t in frames:
        b.add(st, t, "01h", 1)
        b.done(st, st != fail)
        b.events()
    b.close_all()
    ev = [iv for k, _, iv in b.events() if k == "interval"]
    assert [iv.index for iv in ev if iv.qa_redo] == [0] and ev[0].exclude == [stems[5]]
    assert all(iv.replaces and (iv.qa_redo or not iv.exclude) for iv in ev)
    h = b.hours["01h"]
    assert h.redone_qa == 1 and h.redone == len(ev) > 1                 # interval 0 for QA, the rest for the count
    assert _camera(h.made) == _hour_mode([s for s in stems if s != fail])
    assert h.made_excl == {k: ((stems[5],) if k == 0 else ()) for k in range(6)}


def test_qa_callbacks_never_raise(monkeypatch):
    """The worker's QA callbacks run inside HourBook.events under its lock: a failing hour decision falls back to
    the causal rejections (recorded as an hour error), an unreadable row counts as not rejected."""
    from pathlib import Path
    from types import SimpleNamespace
    from gpu_subband_imaging.camera import worker as cw
    run = cw.CameraRun.__new__(cw.CameraRun)
    run.band = 55
    run.pl = SimpleNamespace(hour_imaging=SimpleNamespace(qa_exclude=True))
    stems = _stamps(3)
    rows = {lst.timestamp(st): dict(ts=lst.timestamp(st), rms=1.0, camera_qa=dict(rejected=i == 1))
            for i, st in enumerate(stems)}
    h = cw.HourState("01h", 1, Path("."), Path("x.gsiv"), rows=rows)
    run.hours = {"01h": h}
    hour = schedule.Hour("01h", 1, T0, T0, stems=list(stems), done={st: True for st in stems})

    def boom(rows):
        raise RuntimeError("no QA")
    monkeypatch.setattr(cw, "hour_reject", boom)
    assert run._hour_rejected(hour) == {stems[1]}
    assert h.qa_hour is None and h.errors == ["hour QA: no QA"]
    h.rows[lst.timestamp(stems[0])] = "not a row"
    assert run._causal_rejected(hour, stems) == {stems[1]}
    run.pl.hour_imaging.qa_exclude = False
    assert run._hour_rejected(hour) == set() and run._causal_rejected(hour, stems) == set()


def test_hourbook_stop_ends_the_open_hours_without_events():
    """A fatal stop: the snapshots that will never be imaged are failed and the hours not emitted are marked
    incomplete, so no interval or hour event comes for them, even when their predicted count is reached."""
    b = schedule.HourBook(lst_of=lambda t: 5.0 + (t - T0).total_seconds() / 3600 * schedule.SIDEREAL_RATE)
    for i in range(20):
        b.add(f"s{i:03d}", T0 + timedelta(seconds=10 * i), "05h", 5)
    for i in range(12):
        b.done(f"s{i:03d}", True)
    assert [k for k, _, _ in b.events()] == []
    for i in range(12, 20):
        b.done(f"s{i:03d}", False)                      # in flight at the stop
    stopped = b.stop()
    assert [h.group for h in stopped] == ["05h"] and stopped[0].incomplete and stopped[0].closed
    assert b.events() == [] and b.stop() == []


def test_hourbook_new_hour_closes_the_previous():
    b = _book()
    h, new = b.add("20261202_040910_55MHz", T0, "01h", 1)
    assert new
    b.done("20261202_040910_55MHz", True)
    h2, new2 = b.add("20261202_051010_55MHz", T0 + timedelta(hours=1.01), "02h", 2)
    assert new2 and b.hours["01h"].closed
    ev = b.events()
    assert [(k, hh.group) for k, hh, _ in ev] == [("interval", "01h"), ("hour", "01h")]
    assert ev[0][2].stems == ["20261202_040910_55MHz"] and ev[0][2].final


# measured / estimated at 61776 x 48 (TTCalX camera_flag.estimate_memory, UNIFORM, row_batch 1024, lane_mem_gb 1)
F16 = dict(device_state=4_674_000_000, device_kept=1_000_000_000, device_step=1_812_000_000,
           device_work=2_812_000_000, host=9_660_000_000)
F32 = dict(device_state=8_602_000_000, device_kept=1_000_000_000, device_step=1_660_000_000,
           device_work=2_660_000_000, host=19_130_000_000)
A4000 = 16.89


def test_imaging_peak_of_the_tiers():
    """The zenith path's snapshot peaks of the TTCalX README at the three image tiers."""
    for px, gb in ((1507, 1.8), (2357, 3.9), (3122, 6.5)):
        assert abs(budget.imaging_peak_gb(px) - gb) < 0.05


def test_budget_refuses_a_flagger_that_does_not_fit_the_pool():
    img = budget.imaging_peak_gb(3122)
    ok = budget.check(F16, pool_gb=13.0, imaging_gb=img, zest_gb=2.5, device_total_gb=A4000, host_available_gb=200)
    assert not ok["errors"] and not ok["warnings"]
    # the lane step runs while the imager keeps 70 % of its peak; plus the fragmentation allowance
    want = 4.674 + 1.0 + max(1.812 + budget.IMAGING_RESIDENT * img, img) + budget.FRAGMENTATION_GB
    assert abs(ok["pool_need_GB"] - want) < 1e-9 and 12.0 < want < 12.5
    # the device: the pool LIMIT (CuPy caches up to it), context, cuFINUFFT outside the pool, zest
    assert abs(ok["device_need_GB"] - (13.0 + budget.ENGINE_CONTEXT_GB + budget.NUFFT_OUTSIDE_POOL_GB + 2.5)) < 1e-9
    assert ok["device_free_GB"] >= budget.DEVICE_MARGIN_GB
    bad = budget.check(F32, pool_gb=13.0, imaging_gb=img, zest_gb=2.5, device_total_gb=A4000, host_available_gb=200)
    assert len(bad["errors"]) == 1 and "engine_pool_gb" in bad["errors"][0] and "16.3 GB" in bad["errors"][0]
    # a 14 GB limit leaves less than the margin on an A4000: a warning naming the knob
    w14 = budget.check(F16, pool_gb=14.0, imaging_gb=img, zest_gb=2.5, device_total_gb=A4000)
    assert not w14["errors"] and len(w14["warnings"]) == 1 and "lower camera.engine_pool_gb" in w14["warnings"][0]
    # the products engine on the same GPU and a host short of RAM: warnings, not errors
    w = budget.check(F16, pool_gb=13.0, imaging_gb=img, zest_gb=2.5, products_gb=10.8, device_total_gb=A4000,
                     host_available_gb=5.0)
    assert not w["errors"] and len(w["warnings"]) == 2
    assert "products engine 10.8" in w["warnings"][0] and "host ring" in w["warnings"][1]
    # no device reading (fake backend): only the pool is checked
    assert not budget.check(F16, 13.0, img, 2.5)["warnings"]
    # an estimate without the step split (older TTCalX): all of device_work counts as step
    old = {k: v for k, v in F16.items() if k not in ("device_kept", "device_step")}
    r = budget.check(old, 13.0, img, 2.5)
    assert r["flagger_kept_GB"] == 0 and abs(r["flagger_step_GB"] - 2.812) < 1e-9
    assert abs(r["pool_need_GB"] - (4.674 + 2.812 + budget.IMAGING_RESIDENT * img + budget.FRAGMENTATION_GB)) < 1e-9


def test_memwatch_keeps_the_peak_between_takes():
    level = {"pool_GB": 0.0}
    w = MemWatch(lambda: dict(level), period_s=0.01)
    level["pool_GB"] = 6.0
    w.sample()                                                # a transient peak
    level["pool_GB"] = 0.5
    assert w.take() == {"pool_GB": 6.0}
    assert w.take() == {"pool_GB": 0.5}                       # reset to the current reading
    w.start()
    level["pool_GB"] = 3.0
    import time
    time.sleep(0.1)
    level["pool_GB"] = 0.0
    assert w.take()["pool_GB"] == 3.0                         # the thread saw it
    w.stop()
    bad = MemWatch(lambda: 1 / 0)
    assert bad.take() == {}
    r = dict(mem=dict(pool_GB=0.0, gpu_used_GB=0.5), mem_peak=dict(pool_GB=9.2, gpu_used_GB=11.0))
    assert high_water(r, "pool_GB") == 9.2 and high_water(r, "gpu_used_GB") == 11.0
    assert high_water(dict(mem=dict(pool_GB=1.0)), "pool_GB") == 1.0 and high_water({}, "pool_GB") is None


def test_mid_time():
    assert schedule.mid_time([T0, T0 + timedelta(seconds=20)]) == "20261202_040920"


# ---------------------------------------------------------------------------------------------- QA, scale, order

def test_sequencer_releases_in_order_with_skips():
    out = []
    sq = cqa.Sequencer(0, emit=lambda i, x: out.append(i))
    assert sq.put(2, "c") == [] and sq.put(1, "b") == []
    assert [i for i, _ in sq.put(0, "a")] == [0, 1, 2]
    assert sq.skip(4) == [] and [i for i, _ in sq.put(3, "d")] == [3]
    assert [i for i, _ in sq.put(5, "f")] == [5]
    assert out == [0, 1, 2, 3, 5] and sq.waiting == 0


def test_sequencer_goes_on_after_a_failed_emit():
    """An emit that raises (its own failure, handled by the caller) does not stop the indices after it."""
    out = []

    def emit(i, x):
        if i == 1:
            raise RuntimeError("cannot queue")
        out.append(i)
    sq = cqa.Sequencer(0, emit=emit)
    sq.put(1, "b")
    sq.put(0, "a")
    sq.put(2, "c")
    assert out == [0, 2] and sq.waiting == 0


def test_trailing_qa_is_the_hour_rule_over_a_trailing_window():
    from gpu_subband_imaging import hour_lst
    rng = np.random.default_rng(0)
    rms = list(1.0 + 0.05 * rng.standard_normal(100))
    rms[60] = 3.0                                                # an outlier
    rms[80] = 0.3                                                # too low
    q = cqa.TrailingQA(window=40, min_history=10)
    dec = [q.decide(x) for x in rms]
    assert not any(d["rejected"] for d in dec[:9]) and dec[0]["reason"] == "history"
    assert dec[60]["rejected"] and dec[60]["reason"] == "high" and dec[80]["rejected"] and dec[80]["reason"] == "low"
    for i in (20, 60, 99):                                       # the same rule as hour mode on the window
        win = rms[max(0, i - 39):i + 1]
        bad, med, sd = hour_lst.qa_reject(win)
        assert dec[i]["rejected"] == (len(win) - 1 in bad)
        assert dec[i]["median"] == pytest.approx(med) and dec[i]["mad_std"] == pytest.approx(sd)
    with pytest.raises(ValueError):
        cqa.TrailingQA(window=5, min_history=6)


def test_trailing_scale():
    s = cqa.TrailingScale(rms_scale=10.0, window=3)
    assert [s.vmax(x) for x in (1.0, 3.0, 2.0, 10.0)] == [10.0, 20.0, 20.0, 30.0]
    f = cqa.TrailingScale(rms_scale=10.0, window=3, mode="frame")
    assert f.vmax(0.05) == 1.0 and f.vmax(2.0) == 20.0
    with pytest.raises(ValueError):
        cqa.TrailingScale(1.0, mode="hour")


def test_write_camera_qa_is_hour_modes_decision_with_the_causal_one(tmp_path):
    """The QA files of a camera band-hour carry hour mode's hour-relative decision (hour_lst.write_qa's files
    on the same rows, byte for byte) and the causal one only in the camera-only camera_qa.jsonl."""
    rows = [dict(ts=s.split("_55MHz")[0], stamp=s, file=f"f{i}", rms=1.0 + i, peak=2.0,
                 camera_qa=dict(rejected=i == 2, median=1.5, mad_std=0.1, n_ref=i + 1, reason="high" if i == 2 else ""))
            for i, s in enumerate(_stamps(4))]
    cam, ref = tmp_path / "cam", tmp_path / "hour"
    ref.mkdir()
    bad, summ = cqa.write_camera_qa(cam, 55, list(reversed(rows)))          # any order: sorted by time
    want, hsum = hour_lst.write_qa(ref, 55, rows)
    assert bad == want == {rows[0]["ts"]} == cqa.hour_reject(rows)[0]        # 1.0 < 0.5 x median 2.5
    assert summ["rule"] == "hour" and summ["rejected"] == 1 and summ["rejected_causal"] == 1
    assert summ["causal_only"] == 1 and summ["hour_only"] == 1
    assert summ["median_rms"] == hsum["median_rms"] and summ["mad_std_rms"] == hsum["mad_std_rms"]
    import csv as _csv
    got = list(_csv.DictReader(open(cam / "snapshot_qa_55MHz.csv")))
    exp = list(_csv.DictReader(open(ref / "snapshot_qa_55MHz.csv")))
    assert got == exp and list(got[0]) == list(exp[0])                       # hour mode's columns only
    for name in ("snapshot_qa_55MHz.csv", "pilot_qa_rejected.txt"):            # hour mode's format, byte for byte
        assert (cam / name).read_bytes() == (ref / name).read_bytes(), name
    lines = [json.loads(x) for x in (cam / "camera_qa.jsonl").read_text().splitlines()]
    assert [x["rejected"] for x in lines] == [False, False, True, False]
    assert [x["rejected_hour"] for x in lines] == [True, False, False, False]
    assert cqa.write_camera_qa(tmp_path / "none", 55, []) == (set(), {"n": 0, "rule": "hour"})


# ---------------------------------------------------------------------------------------------- metrics

def test_metrics_latency_and_hour_summary(tmp_path):
    m = Metrics()
    for i, s in enumerate(("a", "b", "c")):
        base = 100.0 + 10 * i
        for k, dt in zip(("arrival", "prepped", "peeled", "pushed", "decided", "imaged", "archived"),
                         (0, 2, 2.3, 2.4, 80, 81, 81.5 + i)):
            m.mark(s, k, base + dt, group="04h")
    m.add_stage("04h", "gpu:peel", 0.3)
    m.add_stages("04h", {"window": 1.5, "lane": 4.0}, prefix="gpu:flag_")
    m.memory(device_used_GB=10.0)
    m.memory(device_used_GB=8.0, stream_pool_GB=5.0)
    s = m.hour_summary("04h", ["a", "b", "c"], dict(band=55))
    lat = s["latency_s"]["latency"]
    assert lat["n"] == 3 and lat["median"] == pytest.approx(82.5) and lat["max"] == pytest.approx(83.5)
    assert s["latency_s"]["pushed->decided"]["median"] == pytest.approx(77.6)
    assert s["gpu_s_total"] == pytest.approx(5.8) and s["memory_high_water_GB"] == dict(device_used_GB=10.0,
                                                                                        stream_pool_GB=5.0)
    with pytest.raises(ValueError):
        m.mark("a", "done")
    m.forget(["a"], group="04h")
    assert m.latencies(["a"])["latency"]["n"] == 0 and m.hour_summary("04h", [])["gpu_s_total"] == 0



def test_products_queue_runs_real_time_tasks_before_two_stage_steps():
    """The products thread: while a two-stage step runs, the real-time tasks queued behind it go before the next
    two-stage steps (which each step queues when it ends); first in, first out within a priority."""
    import threading
    from gpu_subband_imaging.camera.worker import REALTIME, TWO_STAGE, ProductsQueue
    q = ProductsQueue()
    order = []
    gate, running = threading.Event(), threading.Event()

    def step(k):
        if k == 0:
            running.set()
            gate.wait(30)
        order.append(f"ts{k}")
        if k < 2:
            q.submit(TWO_STAGE, step, k + 1)
    q.submit(TWO_STAGE, step, 0)
    assert running.wait(30)                                  # the first two-stage step is running
    q.submit(REALTIME, order.append, "rt0")
    q.submit(TWO_STAGE, order.append, "other")
    f = q.submit(REALTIME, order.append, "rt1")
    gate.set()
    q.join()
    assert order == ["ts0", "rt0", "rt1", "other", "ts1", "ts2"] and f.done()
    bad = q.submit(REALTIME, lambda: 1 / 0)
    q.shutdown()
    assert isinstance(bad.exception(), ZeroDivisionError)


def test_step_chain_lets_real_time_tasks_in_between_its_steps():
    """StepChain: one queue task per step, the next one queued when a step ends, so a real-time task queued while
    a step runs waits for that step only, and so does a task of the chain's own priority queued meanwhile (the
    next hour's interval behind the camera's hour-end steps).  done(ok) once, after the last step."""
    import threading
    from gpu_subband_imaging.camera.worker import REALTIME, TWO_STAGE, ProductsQueue, StepChain
    q = ProductsQueue()
    order, done = [], []
    gate, running = threading.Event(), threading.Event()

    def first():
        running.set()
        gate.wait(30)
        order.append("ts0")
    steps = [("s0", first), ("s1", lambda: order.append("ts1")), ("s2", lambda: order.append("ts2"))]
    StepChain(q, TWO_STAGE, steps, done=done.append).start()
    hour_steps = [(f"h{k}", lambda k=k: order.append(f"h{k}")) for k in range(2)]
    assert running.wait(30)
    q.submit(REALTIME, order.append, "rt0")
    StepChain(q, REALTIME, hour_steps, done=done.append).start()
    q.submit(REALTIME, order.append, "rt1")
    gate.set()
    q.join()
    # rt0, h0, rt1 were queued while ts0 ran; h1 is queued when h0 ends, so rt1 goes before it
    assert order == ["ts0", "rt0", "h0", "rt1", "h1", "ts1", "ts2"] and done == [True, True]
    q.shutdown()


def test_step_chain_errors():
    """A failed step goes to on_error; stop_on_error ends the chain there (done(False) once), otherwise the
    later steps still run; an empty chain is done at once."""
    from gpu_subband_imaging.camera.worker import TWO_STAGE, ProductsQueue, StepChain
    q = ProductsQueue()
    for stop, want in ((True, ["a"]), (False, ["a", "c"])):
        ran, errs, done = [], [], []
        steps = [("a", lambda: ran.append("a")), ("b", lambda: 1 / 0), ("c", lambda: ran.append("c"))]
        StepChain(q, TWO_STAGE, steps, done=done.append, on_error=lambda n, e: errs.append((n, type(e))),
                  stop_on_error=stop).start()
        q.join()
        assert ran == want and errs == [("b", ZeroDivisionError)] and done == [False]
    done = []
    StepChain(q, TWO_STAGE, [], done=done.append).start()
    assert done == [True]
    q.shutdown()


def test_product_groups_one_image_product_per_request():
    from gpu_subband_imaging.camera.products import product_groups
    deep = ["I-Deep-Taper-Robust-0", "I-Deep-Taper-Robust-0.75", "I-Deep-NoTaper-Robust-0.75",
            "I-Deep-NoTaper-Robust-0", "V-Taper-Deep"]
    assert product_groups(deep) == [["I-Deep-Taper-Robust-0", "V-Taper-Deep"], ["I-Deep-Taper-Robust-0.75"],
                                    ["I-Deep-NoTaper-Robust-0.75"], ["I-Deep-NoTaper-Robust-0"]]
    assert product_groups(["V-Taper-Deep", "I-Deep-NoTaper-Robust-0"]) == [["V-Taper-Deep"],
                                                                           ["I-Deep-NoTaper-Robust-0"]]
    assert product_groups(["I-Taper-10min", "V-Taper-10min"]) == [["I-Taper-10min", "V-Taper-10min"]]
    assert product_groups([]) == []


def test_metrics_products_waits():
    from gpu_subband_imaging.camera.metrics import Metrics
    m = Metrics()
    for w in (1.0, 3.0, 2.0):
        m.add_wait("05h", "interval", w)
    m.add_wait("06h", "interval", 7.0)
    m.add_wait("05h", "hour", 0.5)
    s = m.hour_summary("05h", [])
    assert s["products_wait_s"]["interval"]["max"] == 3.0 and s["products_wait_s"]["interval"]["n"] == 3
    assert s["products_wait_s"]["hour"]["median"] == 0.5
    assert m.wait_max == dict(interval=7.0, hour=0.5)
    m.forget([], group="05h")
    assert m.hour_summary("05h", [])["products_wait_s"] == {} and m.wait_max["interval"] == 7.0
