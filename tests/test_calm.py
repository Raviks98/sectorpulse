import datetime as dt
import json

import numpy as np
import pandas as pd

import calm as C
import monthly as M
import notify
import riders as R
from test_monthly import world


def table(x):
    return R.table(x, [], {})


def test_the_two_records_are_separate():
    assert (M.CAP, M.SLOTS, M.RULE["slots"]) == (80000, 10, 10) and (C.B.CAP, C.B.SLOTS, C.B.RULE["slots"]) == (200000, 20, 20)
    assert M.step.__module__ == "monthly" and M.ranking is not C.ranking and M.decide is not C.decide


def test_later_prices_do_not_change_earlier_choices():
    x = world()
    W = table(x)
    late = W["c"].index[-60]
    y = x.copy()
    y.loc[y.d > late, ["o", "h", "l", "c", "val"]] *= np.random.default_rng(5).uniform(.8, 1.2, (int((y.d > late).sum()), 1))
    t = int(W["c"].index.get_loc(late))
    V = table(y)
    assert C.ranking(W, t, set()) and C.ranking(W, t, set()) == C.ranking(V, t, set()) and C.market(W, t) == C.market(V, t)


def test_live_matches_replay():
    x = world()
    W = table(x)
    ix, now = W["c"].index, dt.datetime(2026, 12, 24, 20, tzinfo=C.B.IST)
    full = C.B.blank(str(ix[400].date()))
    for t in range(401, len(ix)):
        C.step(full, W, t, set())
    live = C.B.blank(str(ix[400].date()))
    for cut in (450, 520, 521, 600, len(ix)):
        live = C.B.advance(live, table(x[x.d <= ix[cut - 1]]), set(), now)
    assert full["positions"] and len(full["positions"]) <= 20
    assert [p["symbol"] for p in live["positions"]] == [p["symbol"] for p in full["positions"]] and abs(R.worth(live) - R.worth(full)) < 1


def test_nothing_changes_in_a_weak_market(monkeypatch):
    W = table(world())
    st = C.B.blank("2026-01-01")
    st["positions"] = [dict(symbol="S00", go=False, qty=1, last=1.0)]
    monkeypatch.setattr(C, "market", lambda W, t: False)
    C.decide(st, W, 600, set())
    assert st["weak"] and st["free"] == 0 and not st["pending"] and not st["positions"][0]["go"]


def test_a_huge_dividend_is_not_a_profit():
    """Majesco, December 2020: 974 rupees paid on a price of 985, then a rise from 12 rupees."""
    x = world()
    W = table(x)
    ix = W["c"].index
    t = int(ix.get_loc(next(d for d in ix[450:] if d.day in range(10, 20))))
    top = W["c"].columns[C.ranking(W, t - 25, set())[0]]
    y = x.copy()
    k = (y.sym == top) & (y.d >= ix[t])
    y.loc[k, ["o", "h", "l", "c"]] *= .012
    V = table(y)
    assert C.resets(V)[t, V["c"].columns.get_loc(top)]
    st = C.B.blank(str(ix[t - 1].date()))
    st["positions"], st["cash"] = [dict(symbol=top, signal="s", entry_date="e", entry=float(V["cf"].at[ix[t - 1], top]), qty=10.0, last=float(V["cf"].at[ix[t - 1], top]), days=5, go=False)], 1000.0
    C.step(st, V, t, set())
    assert not st["positions"] and st["closed"][0]["reason"] == "reset" and abs(st["closed"][0]["pct"]) < 1


def test_message_only_when_it_is_in_the_plan(tmp_path, monkeypatch):
    now = dt.datetime(2026, 12, 31, 20, tzinfo=C.B.IST)
    (tmp_path / "calm.json").write_text(json.dumps(dict(last_date="2026-12-31", picked="2026-12-31", free=1, place=10000, pending=[dict(symbol="AAA", close=100.0)], positions=[])))
    k, m = notify.calm_items(tmp_path, now, tmp_path / "t.json")[0]
    assert k == ["calm:2026-12-31"] and "CALM TREND" in m.upper() and "AAA" in m
    monkeypatch.setattr(notify, "chosen", lambda: {"riders"})
    assert not notify.wanted(k[0])
    monkeypatch.setattr(notify, "chosen", lambda: {"calm"})
    assert notify.wanted(k[0])
