import numpy as np
import pandas as pd

import openbounce as B
import panel


def frames(n=70, days=760, bounce=0.0, seed=5):
    """Made-up prices. bounce: share of the stock's own opening gap that comes back during the day."""
    g, ix, F = np.random.default_rng(seed), pd.bdate_range("2022-01-03", periods=days), {}
    mg, md = g.normal(0, .005, days), g.normal(0, .007, days)
    for i in range(n):
        own = g.normal(0, .012, days)
        body = md + g.normal(0, .013, days) - bounce * own
        c = 300 * np.exp(np.cumsum(mg + own + body))
        o = c / np.exp(body)
        F[f"S{i}"] = pd.DataFrame(dict(open=o, high=np.maximum(o, c) * (1 + abs(g.normal(0, .004, days))), low=np.minimum(o, c) * (1 - abs(g.normal(0, .004, days))), close=c, volume=g.uniform(.6, 1.6, days) * 4e6), index=ix)
    return F


def test_facts_do_not_look_ahead():
    F = frames(days=420)
    X = B.table(panel.build(F))
    day = X.date.unique()[60]
    G = {s: d.loc[:day].copy() for s, d in F.items()}
    for d in G.values():                                        # what the day did after its open must not matter
        d.loc[day, ["high", "low", "close", "volume"]] = [d.loc[day, "open"] * 1.03, d.loc[day, "open"] * .97, d.loc[day, "open"] * 1.01, 1e6]
    a, b = (x[x.date == day].set_index("symbol")[list(B.FACTS)] for x in (X, B.table(panel.build(G))))
    assert len(a) > 5 and list(a.index) == list(b.index)
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_finds_a_real_effect_and_none_in_noise():
    got = {}
    for k in (0.0, .6):
        T = B.walk(B.table(panel.build(frames(bounce=k))), first=2024)
        got[k] = np.corrcoef(T.score, T.y)[0, 1]
    assert got[.6] > .2 and abs(got[0.0]) < .06


def test_pick_and_summary():
    X = pd.DataFrame(dict(date=pd.to_datetime(["2026-01-01"] * 4 + ["2026-01-02"]), symbol=list("ABCDE"), score=[.9, .5, 1.2, .8, .7], result=[1., 9., -2., 3., 1.], locked=False))
    T = B.pick(X, slots=2)
    assert list(T.symbol) == ["C", "A", "E"]
    assert B.summary(T)["total_pnl"] == 0 and B.summary(T)["worst_day"] == -75


def test_evening_plus_morning_gives_the_same_scores():
    """The two-step way (evening file, then opening prices) must equal the past test for the same day."""
    F = frames(days=700, bounce=.6)
    D = panel.build(F)
    X = B.table(D)
    M = B.fit(X[X.date < "2024-06-01"])
    P = B.portable(M)
    np.testing.assert_allclose(B.score_portable(P, X[list(B.FACTS)].to_numpy()), B.score(M, X), atol=1e-9)
    for day in X.date.unique()[-3:]:
        E = B.prepare(panel.build({s: d.loc[:day].iloc[:-1] for s, d in F.items()}), pd.Timestamp(day).date())
        got = {r["symbol"]: r["score"] for r in B.morning(E, P, {s: float(d.open.loc[day]) for s, d in F.items()})["rows"]}
        x = X[X.date == day]
        want = dict(zip(x.symbol, B.score(M, x)))
        assert len(want) > 5 and set(got) == set(want)
        assert max(abs(got[s] - want[s]) for s in want) < .00051


def test_morning_needs_enough_prices_and_fills_only_under_the_limit():
    P = dict(close={f"S{i}": 100.0 for i in range(10)}, stocks={}, facts=["range"])
    assert not B.morning(P, {}, {"S1": 99.0})["ok"]
    r = dict(symbol="A", limit=100.3, range=2.0, score=1.0)
    a, b, c, d = B.fills([r, dict(r, symbol="B"), dict(r, symbol="C"), dict(r, symbol="D", limit=9000.0)], dict(A=100.0, B=100.4, D=8000.0))
    assert (a["state"], a["entry"], a["qty"], a["stop"]) == ("open", 100.0, 74, 96.0)
    assert (b["state"], c["state"], d["state"]) == ("missed", "no price", "too dear")


def test_realistic_replay():
    R = B.replay(panel.build(frames(bounce=.6)))
    assert 0 < R["real"]["filled_pct"] < 100 and R["real"]["summary"]["trades"] and R["real"]["trades"][0]["date"] >= R["real"]["trades"][-1]["date"]
    assert R["real"]["lowest"] <= R["real"]["summary"]["total_pnl"] <= R["real"]["highest"]
    assert {t["how"] for t in R["real"]["trades"]} <= {"stop", "circuit", "close"}


def test_an_unfinished_day_is_left_out_of_the_past_test():
    import datetime as dt
    ix = pd.DatetimeIndex(["2026-12-28", "2026-12-29"])
    for f in (pd.DataFrame(dict(close=[1.0, 2.0]), index=ix), pd.DataFrame(dict(close=[1.0, 2.0]), index=ix.tz_localize("Asia/Kolkata"))):
        assert len(B.finished(dict(A=f), dt.datetime(2026, 12, 29, 15, 0))["A"]) == 1
        assert len(B.finished(dict(A=f), dt.datetime(2026, 12, 29, 16, 5))["A"]) == 2
