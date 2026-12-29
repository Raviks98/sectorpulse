import sys
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT / "tests")]
import openbounce as B  # noqa: E402
import openfade as F  # noqa: E402
import panel  # noqa: E402
from test_openbounce import frames  # noqa: E402


def res(market=.5, **k):
    row = lambda s, q: dict(symbol=s, score=q, seen=100.0, gap=3.0, range=2.0, limit=100.3, pick=False)
    return dict(dict(ok=True, market=market, rows=[row("UP", 1.2), row("MID", -.6), row("LOW", -.9), row("LOWEST", -1.4)]), **k)


def test_only_the_worst_scores_and_only_when_the_market_opens_higher():
    P = F.picks(res())
    assert [p["symbol"] for p in P] == ["LOWEST", "LOW"] and P[0]["limit"] == 99.7
    assert F.picks(res(market=0)) == [] and F.picks(res(market=-.4)) == [] and F.picks(dict(ok=False, rows=[])) == []
    many = res(rows=[dict(symbol=f"S{i}", score=-1.0 - i / 100, seen=50.0, gap=1, range=2) for i in range(15)])
    assert len(F.picks(many)) == F.SLOTS and F.picks(many)[0]["symbol"] == "S14"


def test_limit_is_never_rounded_below_the_allowed_price():
    for seen in (100.02, 333.33, 71.07, 1234.5):
        p = F.picks(res(rows=[dict(symbol="A", score=-1, seen=seen, gap=1, range=2)]))[0]["limit"]
        assert seen * .997 - 1e-3 <= p < seen * .997 + .051


def test_fills_and_result_run_the_right_way_round():
    P = F.picks(res())
    a, b = F.fills(P, dict(LOWEST=99.7, LOW=99.6), 7500)
    assert (a["state"], a["entry"], a["qty"], a["stop"]) == ("open", 99.7, 75, 103.69) and b["state"] == "missed"
    assert F.fills(P, {}, 7500)[0]["state"] == "no price" and F.fills([dict(P[0], limit=9000.0)], dict(LOWEST=9100.0), 7500)[0]["state"] == "too dear"
    assert abs(F.net(100, 98) - 1.8) < 1e-9 and abs(F.net(100, 103) + 3.2) < 1e-9          # price down = profit, price up = loss


def test_stuck_at_the_upper_circuit_is_charged():
    f = frames(n=40, days=320, bounce=0)
    D = panel.build(f)
    X = B.table(D)
    X = X[X.done & (X.date < X.date.max())].tail(1).reset_index(drop=True)
    d, s = X.date[0], X.symbol[0]
    t = D["c"].index.get_loc(d)
    pc, op = D["c"][s].iloc[t - 1], D["o"][s].iloc[t]
    D["c"].loc[d, s] = D["h"].loc[d, s] = pc * 1.05
    D["o"].iloc[t + 1, D["o"].columns.get_loc(s)] = pc * 1.10
    r = F.after(D, X.assign(range=50.0))
    assert bool(r.locked[0]) and abs(r.result[0] + ((pc * 1.10 / op - 1) * 100 + 1 + F.COST)) < 1e-6


def test_replay_finds_nothing_in_noise_and_something_when_it_is_there():
    a, b = (F.replay(panel.build(frames(bounce=k))) for k in (.6, 0))
    assert a["real"]["summary"]["trades"] and a["real"]["summary"]["avg_pct"] > .2 and 0 < a["real"]["filled_pct"] < 100
    assert not b["real"]["summary"].get("trades") or b["real"]["summary"]["avg_pct"] < .3
    assert "trades" not in a["worse"]
    assert {t["how"] for t in a["real"]["trades"]} <= {"stop", "circuit", "close"}
