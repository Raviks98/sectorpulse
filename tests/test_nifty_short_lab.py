import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import nifty_short_lab as NS  # noqa: E402


def test_spaced_keeps_events_a_gap_apart():
    assert list(NS.spaced(np.array([1, 2, 3, 7, 8, 12]), 5)) == [1, 7, 12]


def test_benjamini_hochberg_orders_and_caps_at_one():
    q = NS.bh([0.001, 0.04, 0.5, 0.9])
    assert q[0] <= q[1] <= q[2] <= q[3] <= 1.0 and abs(q[0] - 0.004) < 1e-9


def test_rsi_is_high_after_a_long_rise_and_low_after_a_fall():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert NS.rsi(up, 14).iloc[-1] > 95
    assert NS.rsi(up[::-1].reset_index(drop=True), 14).iloc[-1] < 5


def test_run_rule_shorts_at_the_next_open_and_covers_after_the_exit_signal():
    o = np.array([100.0, 100, 100, 98, 96, 95, 95])
    enter = np.array([True, False, False, False, False, False, False])
    exit_ = np.array([False, False, False, True, False, False, False])
    tr = NS.run_rule(o, enter, exit_, cost=0.0)
    assert len(tr) == 1 and tr[0][0] == 1 and tr[0][1] == 4
    assert abs(tr[0][2] - (100 - 96) / 100) < 1e-9


def make(plant, seed):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2016-12-01", "2026-12-18")
    T = len(d)
    r = rng.normal(0.0004, 0.009, T)
    if plant:
        for t0 in range(40, T - 15, 35):
            r[t0:t0 + 4] = 0.012            # four up-closes in a row
            r[t0 + 4] = -0.012              # then a weak close
            r[t0 + 5] = -0.02               # then the fall the next day
    c = 10000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.0005, T))
    hi = np.maximum(o, c) * 1.003
    lo = np.minimum(o, c) * 0.997
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=d)


def test_a_planted_pattern_survives_and_a_random_walk_does_not():
    res = NS.analyze(make(True, 1), None, None)
    assert any("weak close" in s["name"] or "up-closes" in s["name"] for s in res["survivors"])
    res2 = NS.analyze(make(False, 2), None, None)
    assert len(res2["survivors"]) == 0
    assert len(res["trend_rules"]) == 3 and res["tests"] > 20
