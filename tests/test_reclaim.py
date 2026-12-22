import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import reclaim as rc


OFF = dict(min_entry=0.0, up_min=-99.0, up_max=99.0, vol_max=99.0)   # entry filters off, the fixtures trade near 100


def sig(bars, p=None, prev_close=99.0):
    return rc.day_signal(bars, p, prev_close)


def mk(day, rows, start=(9, 15)):
    """rows: (open, high, low, close, volume) from 9:15 in 5-minute steps."""
    out = []
    m = start[0] * 60 + start[1]
    for r in rows:
        out.append((f"{day} {m // 60:02d}:{m % 60:02d}",) + tuple(r))
        m += 5
    return out


# 9:15 candle, 3 quiet candles under 101, a strong trigger candle on volume, then follow-through
BASE = [(100, 101, 99.5, 100.5, 10000), (100.4, 100.9, 100.1, 100.7, 3000), (100.7, 100.95, 100.4, 100.8, 3000),
        (100.8, 101.0, 100.5, 100.9, 3000), (100.9, 102.6, 100.8, 102.5, 8000)]


def test_signal_fires_on_first_close_above():
    bars = mk("2026-12-18", BASE + [(102.6, 103.0, 102.4, 102.8, 3000)])
    s = sig(bars)
    assert s and s["i"] == 4 and s["t"].endswith("09:35")
    assert round(s["vol_x"], 2) == round(8000 / 3000, 2)
    assert s["first_hi"] == 101


def test_no_signal_when_quiet_phase_too_short():
    rows = [BASE[0], BASE[1], BASE[2], BASE[4]]
    assert sig(mk("2026-12-18", rows)) is None


def test_no_signal_when_volume_not_quiet():
    rows = [BASE[0], (100.4, 100.9, 100.1, 100.7, 9000), (100.7, 100.95, 100.4, 100.8, 9000), (100.8, 101.0, 100.5, 100.9, 9000), (100.9, 102.6, 100.8, 102.5, 30000)]
    assert sig(mk("2026-12-18", rows)) is None


def test_no_signal_when_volume_too_small_or_candle_weak():
    weak_vol = BASE[:4] + [(100.9, 102.6, 100.8, 102.5, 5000)]
    assert sig(mk("2026-12-18", weak_vol)) is None
    weak_candle = BASE[:4] + [(100.9, 103.5, 100.8, 102.0, 8000)]  # closes mid range
    assert sig(mk("2026-12-18", weak_candle)) is None


def test_only_first_close_above_counts():
    # a close above the high that fails the rules uses up the day
    rows = BASE[:4] + [(100.9, 101.6, 100.8, 101.5, 3500)] + [(101.5, 103.5, 101.4, 103.4, 9000)]
    assert sig(mk("2026-12-18", rows)) is None


def test_window_end_blocks_late_trigger():
    rows = [BASE[0]] + [(100.4, 100.9, 100.1, 100.7, 3000)] * 14 + [BASE[4]]
    bars = mk("2026-12-18", rows)
    assert bars[-1][0].endswith("10:30")
    assert sig(bars) is None


def test_needs_the_915_candle():
    assert sig(mk("2026-12-18", BASE, start=(9, 20))) is None
    assert sig([]) is None


def test_target_hit_and_costs():
    bars = mk("2026-12-18", BASE + [(102.6, 107.0, 102.5, 105.5, 3000), (105.5, 106, 105, 105.6, 3000)])
    s = sig(bars)
    t = rc.simulate(bars, s)
    assert t["how"] == "target" and t["entry"] == 102.6 and t["stop"] == 100.8
    risk = 102.6 - 100.8
    assert abs(t["target"] - (102.6 + 2 * risk)) < 1e-9
    assert abs(t["r_gross"] - 2.0) < 1e-9
    assert t["r"] < t["r_gross"]
    assert abs((t["r_gross"] - t["r"]) - 0.001 * 102.6 / risk) < 1e-9


def test_stop_first_when_both_touched():
    bars = mk("2026-12-18", BASE + [(102.6, 107.0, 100.0, 103.0, 3000)])
    s = sig(bars)
    t = rc.simulate(bars, s)
    assert t["how"] == "stop" and t["exit"] == 100.8 and t["r_gross"] == -1.0


def test_gap_through_stop_exits_at_open_and_gap_at_entry_is_skipped():
    bars = mk("2026-12-18", BASE + [(102.6, 102.9, 102.4, 102.7, 3000), (99.0, 99.5, 98.0, 98.5, 3000)])
    t = rc.simulate(bars, sig(bars))
    assert t["how"] == "stop" and t["exit"] == 99.0 and t["r_gross"] < -1
    bars2 = mk("2026-12-18", BASE + [(100.0, 100.5, 99.0, 99.5, 3000)])
    assert rc.simulate(bars2, sig(bars2)) == "gap"


def test_end_of_day_exit_at_the_1505_open():
    rows = BASE + [(102.6, 103.0, 102.4, 102.8, 3000)] * 100
    bars = mk("2026-12-18", rows)
    s = sig(bars)
    t = rc.simulate(bars, s)
    assert t["how"] == "eod" and t["exit_t"].endswith("15:05")
    assert rc.simulate(bars[:5], s) is None  # no candle after the trigger yet


def _day(day, vol=1.0):
    bars = mk(day, BASE + [(102.6, 107.0, 102.5, 105.5, 3000), (105.5, 105.6, 99.0, 99.2, 3000)])
    return [(b[0], b[1], b[2], b[3], b[4], b[5] * vol) for b in bars]


def test_liquidity_floor_and_history_needed():
    days = ["2026-12-%02d" % d for d in range(1, 12)]
    big = sum([_day(d, 5000) for d in days], [])
    out, gaps, avg = rc.trades_for_stock("AAA", big, "2026-12-01", OFF)
    # needs 5 earlier sessions: first trade on the 6th day
    assert [t["d"] for t in out][0] == days[5] and len(out) == 6
    assert avg > 1.0
    small = sum([_day(d, 1) for d in days], [])
    assert rc.trades_for_stock("BBB", small, "2026-12-01", OFF)[0] == []
    # candles before the start date only feed the average
    out2, _, _ = rc.trades_for_stock("AAA", big, "2026-12-08", OFF)
    assert [t["d"] for t in out2] == days[7:]


def test_price_floor():
    rows = [(r[0] / 10, r[1] / 10, r[2] / 10, r[3] / 10, r[4]) for r in BASE]
    assert sig(mk("2026-12-18", rows)) is None


def test_pack_roundtrip_and_summary():
    bars = mk("2026-12-18", BASE + [(102.6, 107.0, 102.5, 105.5, 3000)])
    t = rc.simulate(bars, sig(bars))
    t.update(s="AAA", d="2026-12-18", sig_t="09:35", vol_x=2.67)
    u = rc.unpack(rc.pack(t))
    assert u["s"] == "AAA" and u["how"] == "target" and u["exit_t"] == "09:40"
    trades = [dict(u, r=r, d="2026-12-%02d" % (i + 1)) for i, r in enumerate([1.9, -1.0, -1.0, 1.9, -1.0, 1.9, -1.0, 1.9, -1.0, -1.0, 1.9, -1.0] * 2)]
    S = rc.summarise(trades)
    assert S["all"]["n"] == 24 and S["all"]["win"] == 41.7
    assert S["all"]["pf"] == round(5 * 1.9 / 7, 2)
    assert S["months"][0]["m"] == "2026-12" and S["halves"][0]["k"] == "First half"
    assert S["max_dd"] >= 2.0 and S["curve"][-1][1] == round(sum(x["r"] for x in trades), 2)
    assert rc.summarise([])["all"] == {"n": 0}


def test_low_of_the_first_candle_must_hold_before_the_trigger():
    rows = [BASE[0], (100.4, 100.9, 99.4, 100.7, 3000), BASE[2], BASE[3], BASE[4]]   # one wick under 99.5
    assert sig(mk("2026-12-18", rows)) is None
    assert sig(mk("2026-12-18", rows), {"hold_low": False}) is not None
    assert sig(mk("2026-12-18", rows), {"low_tol": 0.2}) is not None


def test_high_of_the_first_candle_must_not_be_crossed_by_a_wick():
    rows = [BASE[0], (100.4, 101.2, 100.1, 100.7, 3000), BASE[2], BASE[3], BASE[4]]  # wick over 101, closes under it
    assert sig(mk("2026-12-18", rows)) is None
    assert sig(mk("2026-12-18", rows), {"hold_high": False}) is not None


def test_first_candle_must_close_above_yesterday():
    bars = mk("2026-12-18", BASE)
    assert sig(bars, prev_close=100.5) is None      # equal is not above
    assert sig(bars, prev_close=100.4) is not None
    assert sig(bars, prev_close=None) is None
    assert sig(bars, {"first_up": False}, None) is not None


def test_day_dead_flags_days_that_can_no_longer_trigger():
    bars = mk("2026-12-18", [BASE[0], (100.4, 100.9, 99.4, 100.7, 3000)])
    assert rc.day_dead(bars, prev_close=99.0)
    assert not rc.day_dead(mk("2026-12-18", BASE[:3]), prev_close=99.0)
    assert rc.day_dead(mk("2026-12-18", BASE[:3]), prev_close=101.0)


def test_entry_filters():
    ok = rc.entry_ok
    assert ok(510.0, 500.0, 4.0)
    assert not ok(499.9, 490.0, 4.0)             # price floor
    assert not ok(507.0, 500.0, 4.0)             # only 1.4% up
    assert ok(507.5, 500.0, 4.0)                 # 1.5% is in
    assert not ok(515.0, 500.0, 4.0)             # 3% is out
    assert not ok(510.0, 500.0, 8.0) and ok(510.0, 500.0, 7.9)
    assert not ok(510.0, None, 4.0) and not ok(None, 500.0, 4.0)


def test_replay_applies_the_entry_filters():
    days = ["2026-12-%02d" % d for d in range(1, 9)]
    big = sum([_day(d, 5000) for d in days], [])      # entry 102.6, 3.4% above the previous close of 99.2
    assert rc.trades_for_stock("AAA", big, "2026-12-01")[0] == []
    assert rc.trades_for_stock("AAA", big, "2026-12-01", dict(min_entry=100.0, up_max=3.5))[0]
    assert rc.trades_for_stock("AAA", big, "2026-12-01", dict(min_entry=100.0))[0] == []
