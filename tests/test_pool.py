import numpy as np
import pandas as pd

import openbounce as B
import panel
import pool as P
from test_openbounce import frames


def row(s, score, seen=100.0, pick=False):
    return dict(symbol=s, score=score, seen=seen, gap=1.0, limit=round(seen * 1.003, 2), range=3.0, pick=pick)


def res(b, f, market=.3):
    return dict(ok=True, market=market, rows=[row(f"B{i}", .7 + i / 100, pick=True) for i in range(b)] + [row("N", .1)] + [row(f"F{i}", -.75 - i / 50) for i in range(f)])


def test_the_money_is_shared_but_never_too_much_in_one_stock():
    L = P.share(res(3, 1, market=0), 150000)
    assert len(L) == 3 and {r["per"] for r in L} == {P.CAP} and all(r["qty"] * r["limit"] <= P.CAP for r in L)
    L = P.share(res(14, 6, market=-.1), 150000)
    assert len(L) == P.MAX and sum(r["per"] for r in L) <= 150000 and [abs(r["score"]) for r in L] == sorted((abs(r["score"]) for r in L), reverse=True)
    assert {r["per"] for r in P.share(res(10, 5, market=-.1), 50000)} == {5000}
    assert not P.share(res(0, 0), 150000) and not P.share(dict(ok=False, rows=[]), 150000)


def test_buys_only_when_the_market_is_not_higher_and_sells_only_when_it_is():
    for m, side in ((-.2, "buy"), (0.0, "buy"), (.01, "sell"), (.6, "sell")):
        assert {r["side"] for r in P.share(res(2, 3, market=m), 150000)} == {side}


def test_a_stock_that_jumps_more_than_seven_percent_is_not_sold_and_the_next_takes_its_place():
    R = res(0, 14)
    top = sorted(R["rows"], key=lambda r: r["score"])[0]
    top["gap"] = 7.01
    L = P.share(R, 200000)
    assert len(L) == 10 and top["symbol"] not in {r["symbol"] for r in L}
    top["gap"] = 7.0
    assert P.share(R, 200000)[0]["symbol"] == top["symbol"]


def test_fills_and_results_of_both_sides():
    b, f = P.share(res(1, 1, market=-.1), 150000)[0], P.share(res(1, 1), 150000)[0]
    assert (b["side"], f["side"]) == ("buy", "sell")
    T = {t["side"]: t for t in P.fills([b, f], {b["symbol"]: 100.0, f["symbol"]: 100.0})}
    assert T["buy"]["state"] == T["sell"]["state"] == "open" and T["buy"]["stop"] < 100 < T["sell"]["stop"] and T["buy"]["qty"] == b["qty"]
    assert abs(P.net(T["buy"], 102) - 1.8) < 1e-9 and abs(P.net(T["sell"], 98) - 1.8) < 1e-9
    T = {t["side"]: t["state"] for t in P.fills([b, f], {b["symbol"]: 101.0, f["symbol"]: 99.0})}
    assert T == dict(buy="missed", sell="missed")


def test_the_past_test_sizes_by_the_orders_and_not_by_the_fills():
    d = pd.Timestamp("2024-01-01")
    Z = pd.DataFrame(dict(date=d, symbol=list("ABCDEFGHIJKL"), score=np.linspace(.7, .9, 12), side="buy", ok=[True] * 6 + [False] * 6, result=1.0, draw=0))
    T = P.sized(Z, own=10000)
    assert len(T) == 10 and set(T.money) == {0, 5000} and T.pnl.sum() == T.ok.sum() * 50


def test_replay_adds_up(monkeypatch):
    monkeypatch.setattr(P, "DRAWS", 2)
    monkeypatch.setattr(B, "FIRST", 2020)
    F = frames(n=160, days=1100, bounce=.9, seed=3)
    R = P.replay(panel.build(F))
    s = R["real"]["summary"]
    assert s["trades"] and 0 < s["used"] <= 100 and abs(R["real"]["curve"][-1][1] - sum(t["pnl"] for t in R["real"]["trades"])) <= len(R["real"]["trades"])
    assert max(pd.Series([t["date"] for t in R["real"]["trades"]]).value_counts()) <= P.MAX
