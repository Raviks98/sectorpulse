import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import hedge_lab as H  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def test_hedged_result_is_buy_plus_short_minus_cost():
    b = np.array([0.01, -0.02])
    y = np.array([0.005, -0.01])
    h = H.hedged(b, y, 0.5)
    assert np.allclose(h, b + 0.5 * (-y - 0.0005))


def test_beta_size_recovers_the_link_and_is_clipped():
    rng = np.random.default_rng(1)
    y = rng.normal(0, 0.01, 300)
    buy = 0.8 * y + rng.normal(0, 0.002, 300)
    tr = np.ones(300, bool)
    assert abs(H.beta_size(buy, y, tr) - 0.8) < 0.08
    assert H.beta_size(-5 * y, y, tr) == 0.0


def test_a_market_driven_buy_book_gets_steadier_with_a_basket_hedge():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    res = H.analyze(syms, days, A, valid, avgval, prevc, dvol, cumv, {})
    assert res["cohorts"] and res["cohorts"][0]["hedges"]
    h = res["cohorts"][1]["hedges"][0]
    s = {x["size"]: x for x in h["sizes"]}
    assert s["0%"]["test"]["days"] == s["100%"]["test"]["days"] > 0
    assert h["market_part"]["corr"] > 0.3
    assert s["100%"]["test"]["spread_pct"] < s["0%"]["test"]["spread_pct"]
