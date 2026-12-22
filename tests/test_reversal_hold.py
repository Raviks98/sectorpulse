import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import reversal_hold as RH  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def test_daily_takes_last_close_high_and_low():
    A = {"c": np.full((1, 2, 5), np.nan, np.float32), "h": np.full((1, 2, 5), np.nan, np.float32), "l": np.full((1, 2, 5), np.nan, np.float32)}
    A["c"][0, 0, :] = [1, 2, 3, np.nan, np.nan]
    A["h"][0, 0, :] = [5, 9, 4, np.nan, np.nan]
    A["l"][0, 0, :] = [2, 1, 3, np.nan, np.nan]
    c, h, l = RH.daily(A)
    assert c[0, 0] == 3 and h[0, 0] == 9 and l[0, 0] == 1 and np.isnan(c[0, 1])


def test_same_day_move_matches_the_replay_and_horizons_are_consistent():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    res = RH.analyze(syms, days, A, valid, avgval, prevc, dvol, cumv)
    allc = res["cohorts"][0]["horizons"]
    same = allc[0]["all"]
    assert same["trades"] > 0 and abs(same["avg_net_pct"] - (same["avg_move_pct"] - 0.18)) < 0.01
    for h in allc[1:]:
        s = h["all"]
        assert s.get("trades", 0) <= same["trades"]
        if s.get("trades"):
            assert s["avg_best_pct"] >= s["avg_move_pct"] - 1e-6 and s["avg_worst_dip_pct"] <= s["avg_move_pct"] + 1e-6
