import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import daily_short_lab as DS  # noqa: E402


def test_shift_gives_the_value_k_days_later():
    a = np.array([[1.0], [2.0], [3.0], [4.0]])
    s = DS.sh(a, 2)
    assert s[0, 0] == 3.0 and s[1, 0] == 4.0 and np.isnan(s[2, 0]) and np.isnan(s[3, 0])


def one(o, h, l, c):
    return [np.array(x, float)[:, None] for x in (o, h, l, c)]


def test_stop_hit_loses_the_risk_and_target_wins_two_r():
    # signal day 0: high 102; next open 100 -> risk 2, target 96
    o, h, l, c = one([100, 100, 100, 100, 100, 100, 100], [102, 101, 103, 101, 101, 101, 101], [99, 99, 99, 99, 99, 99, 99], [100, 100, 100, 100, 100, 100, 100])
    n = DS.r_exit(o, h, l, c, 0.0)
    assert abs(n[0, 0] - (100 - 102) / 100) < 1e-9          # stopped on day 2 at 102 -> -2%
    o, h, l, c = one([100, 100, 100, 100, 100, 100, 100], [102, 101, 101, 101, 101, 101, 101], [99, 99, 95, 99, 99, 99, 99], [100, 100, 100, 100, 100, 100, 100])
    n = DS.r_exit(o, h, l, c, 0.0)
    assert abs(n[0, 0] - 0.04) < 1e-9                        # target 96 hit on day 2 -> +4%


def test_a_bar_that_touches_both_counts_the_stop_first_and_a_gap_fills_at_the_open():
    o, h, l, c = one([100, 100, 100, 100, 100, 100, 100], [102, 103, 101, 101, 101, 101, 101], [99, 90, 99, 99, 99, 99, 99], [100, 100, 100, 100, 100, 100, 100])
    n = DS.r_exit(o, h, l, c, 0.0)
    assert abs(n[0, 0] - (-0.02)) < 1e-9
    o, h, l, c = one([100, 100, 105, 100, 100, 100, 100], [102, 101, 106, 101, 101, 101, 101], [99, 99, 104, 99, 99, 99, 99], [100, 100, 105, 100, 100, 100, 100])
    n = DS.r_exit(o, h, l, c, 0.0)
    assert abs(n[0, 0] - (-0.05)) < 1e-9                     # opened at 105, above the stop


def test_time_exit_and_costs():
    o, h, l, c = one([100] * 8, [101] + [100.5] * 7, [99] * 8, [100, 100, 100, 100, 100, 98, 100, 100])
    n = DS.r_exit(o, h, l, c, 0.001)
    # signal day 0 high 101, entry 100, no stop/target hit (low 99 > target 98), exit close of day 5 = 98 -> +2% less cost
    assert abs(n[0, 0] - (0.02 - 0.001)) < 1e-9


def test_cooldown_keeps_one_signal_per_five_days_per_stock():
    m = np.zeros((20, 2), bool)
    m[[2, 3, 4, 8, 9, 12], 0] = True
    out = DS.cooldown(m)
    assert list(np.flatnonzero(out[:, 0])) == [2, 8]


def test_split_sets_are_disjoint_and_cover_all_days():
    d = pd.bdate_range("2016-12-01", "2026-12-18")
    tr, te, lk = DS.split_sets(d)
    assert not (tr & te).any() and not (te & lk).any() and not (tr & lk).any() and (tr | te | lk).all()
    assert d[tr][-1] <= pd.Timestamp("2022-12-31") and d[lk][0] >= pd.Timestamp("2025-12-18")


def test_a_planted_exhaustion_pattern_is_found_and_a_random_walk_is_not():
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2016-12-01", "2026-12-18")
    T = len(d)
    frames = {}
    for plant in (True, False):
        for s in range(40):
            r = rng.normal(0.0003, 0.012, T)
            if plant:
                for t0 in range(60, T - 12, 25):
                    r[t0:t0 + 5] = 0.035          # vertical run
                    r[t0 + 5] = -0.04             # weak close below the prior low
                    r[t0 + 6:t0 + 9] = -0.02      # then it keeps falling
            c = 300 * np.exp(np.cumsum(r))
            o = np.r_[c[0], c[:-1]]
            h = np.maximum(o, c) * 1.004
            l = np.minimum(o, c) * 0.996
            v = rng.integers(2_000_000, 4_000_000, T).astype(float)
            if plant:
                v[::25] *= 3
            frames[("P" if plant else "N") + str(s)] = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=d)
    nifty = pd.DataFrame({"open": 10000.0, "high": 10100.0, "low": 9900.0, "close": 10000 * np.exp(np.cumsum(rng.normal(0, 0.008, T)))}, index=d)
    res, P, regs = DS.analyze({k: v for k, v in frames.items() if k.startswith("P")}, nifty, "test")
    assert res["tested"]["survivors"] >= 1
    res2, _, _ = DS.analyze({k: v for k, v in frames.items() if k.startswith("N")}, nifty, "test")
    assert res2["tested"]["survivors"] == 0
