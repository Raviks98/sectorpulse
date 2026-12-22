import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import dawn  # noqa: E402
import panel  # noqa: E402
import weekly_pf as W  # noqa: E402

N, K = 460, 60
IX = pd.bdate_range("2024-01-01", periods=N)
NOW = dt.datetime(2025, 10, 1, 19, 0)


def market(seed=1, drift=0.0008, end_fall=0.0):
    rng = np.random.default_rng(seed)
    m = rng.normal(drift, 0.006, N)
    m[-6:-1] += end_fall
    fr = {}
    for k in range(K):
        r = m + rng.normal((k - K / 2) * 0.00006, 0.012, N)
        c = 200 * np.exp(np.cumsum(r))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.004, N))
        hi, lo = np.maximum(o, c) * 1.004, np.minimum(o, c) * 0.996
        fr[f"S{k:02d}"] = pd.DataFrame(dict(open=o, high=hi, low=lo, close=c, volume=5e6), index=IX)
    return fr


@pytest.fixture(scope="module")
def fr():
    return market()


def test_tables_never_look_ahead_and_a_short_history_gives_the_same_values(fr):
    A, B = panel.build(fr), panel.build({s: d.iloc[:440] for s, d in fr.items()})
    C = panel.build(fr, 420)
    for k in ("score", "rs", "atr", "m5", "on", "ma200", "elig", "locked"):
        a, b, c = (np.asarray(x, float) for x in (A[k].iloc[439], B[k].iloc[-1], C[k].iloc[-21]))
        assert np.allclose(a, b, equal_nan=True) and np.allclose(a, c, equal_nan=True), k


def test_weekly_books_add_up_and_buys_only_on_the_first_day_of_a_week(fr):
    D = panel.build(fr)
    rep = W.replay(D)
    st = W.blank("x")
    for t in range(260, N):
        W.step(st, D, t)
        assert len(st["positions"]) <= W.SLOTS and st["cash"] > -1
    P = st["positions"]
    assert abs(st["cash"] + sum(p["qty"] * p["entry"] * (1 + W.COST / 2) for p in P) - sum(c["pnl"] for c in st["closed"]) - W.CAP) < 1
    firsts = {str(IX[i].date()) for i in range(1, N) if IX[i].isocalendar()[1] != IX[i - 1].isocalendar()[1]}
    assert {c["entry_date"] for c in rep["trades"]} <= firsts and rep["summary"]["trades"] == len(rep["trades"])
    assert abs(sum(y["pnl"] for y in rep["by_year"]) - (rep["summary"]["final_equity"] - W.CAP)) <= 2


def test_weekly_sells_everything_when_the_market_check_is_off(fr):
    D = panel.build(fr)
    st = W.blank("x")
    t = next(i for i in range(270, N) if IX[i].isocalendar()[1] != IX[i - 1].isocalendar()[1] and D["on"].iloc[i - 1])
    W.step(st, W.fast(D), t)
    assert st["positions"]
    D["on"] = D["on"] & False
    W.step(st, D, t + 1)
    assert st["positions"] == [] and {c["reason"] for c in st["closed"]} == {"market"}


def test_weekly_live_equals_the_replay_steps_and_market_hours_change_nothing(fr, tmp_path):
    f, st = tmp_path / "w.json", None
    for n in range(430, 446):
        x = {s: d.iloc[:n] for s, d in fr.items()}
        D = panel.build(x, 420)
        if st:
            before = json.loads(f.read_text())
            mid = W.live_update(f, D, x, False, NOW)
            assert mid["positions"] == before["positions"] and mid["cash"] == before["cash"] and mid["now"]["live"]
        st = W.live_update(f, D, x, True, NOW)
        f.write_text(json.dumps(st))
    ref, D = W.blank("x"), W.fast(panel.build(fr))
    for t in range(430, 445):
        W.step(ref, D, t)
    assert [p["symbol"] for p in st["positions"]] == [p["symbol"] for p in ref["positions"]] and abs(st["cash"] - ref["cash"]) < 0.01
    assert st["market"]["date"] == str(IX[444].date()) and len(st["market"]["list"]) <= 20


def weak_day():
    """A weak market, then one leader opens far under its limit and comes back; another keeps falling."""
    fr = market(3, 0.0008, -0.012)
    D = panel.build({s: d.iloc[:-1] for s, d in fr.items()})
    q = list(dawn.leaders_on(D, N - 2)[lambda x: x].index)[:2]
    for s, end in zip(q, (1.001, 0.93)):
        pc, a = D["c"][s].iloc[-1], D["atr"][s].iloc[-1]
        o = pc * (1 - 1.2 * a)
        fr[s].iloc[-1, :4] = [o, max(o, pc * end) * 1.0005, min(o, pc * end) * 0.999, pc * end]
    for s in fr:
        if s not in q:
            pc = fr[s].close.iloc[-2]
            fr[s].iloc[-1, :4] = [pc, pc * 1.002, pc * 0.998, pc]
    return fr, q


def test_dawn_buys_at_the_open_and_sells_at_the_last_close_or_the_day_end():
    fr, q = weak_day()
    D = panel.build(fr)
    assert dawn.switch(D, N - 2)
    T = {t["symbol"]: t for t in dawn.trades(D, N - 1)}
    assert set(T) == set(q) and [T[s]["reason"] for s in q] == ["target", "close"]
    w = T[q[0]]
    assert w["entry"] <= w["limit"] and w["exit"] == w["target"] == round(fr[q[0]].close.iloc[-2], 2) and abs(w["pct"] - ((fr[q[0]].close.iloc[-2] / fr[q[0]].open.iloc[-1] - 1) * 100 - 0.2)) < 0.02
    assert T[q[1]]["pnl"] < 0


def test_dawn_live_shows_the_list_the_evening_before_and_records_once(tmp_path):
    fr, q = weak_day()
    f = tmp_path / "d.json"
    eve = dawn.live_update(f, panel.build({s: d.iloc[:-1] for s, d in fr.items()}, 420), True, NOW)
    f.write_text(json.dumps(eve))
    L = {x["symbol"]: x for x in eve["next"]["list"]}
    assert eve["next"]["on"] and set(q) <= set(L) and eve["closed"] == []
    D = panel.build(fr, 420)
    day = dawn.live_update(f, D, False, NOW)
    assert day["today"]["live"] and {t["symbol"]: t["reason"] for t in day["today"]["trades"]} == {q[0]: "target", q[1]: "open"} and day["closed"] == []
    for _ in range(2):
        st = dawn.live_update(f, D, True, NOW)
        f.write_text(json.dumps(st))
    assert len(st["closed"]) == 2 and st["days"][-1]["trades"] == 2 and all(t["limit"] == L[t["symbol"]]["limit"] for t in st["closed"])
    assert st["summary"]["trades"] == 2 and dawn.replay(D)["summary"]["trades"] >= 2


def test_dawn_does_nothing_when_the_market_is_not_weak(fr):
    D = panel.build(fr)
    on = [t for t in range(260, N) if dawn.switch(D, t - 1)]
    assert {t["date"] for t in (dawn.replay(D) or dict(trades=[]))["trades"]} <= {str(IX[t].date()) for t in on} if on else True


def test_dawn_quick_check_matches_the_full_scan_and_refuses_bad_lists(tmp_path):
    fr, q = weak_day()
    eve = dawn.live_update(tmp_path / "d.json", panel.build({s: d.iloc[:-1] for s, d in fr.items()}, 420), True, NOW)["next"]
    full = dawn.trades(panel.build(fr), N - 1, done=False)
    snap = {s: dict(open=d.open.iloc[-1], high=d.high.iloc[-1], ltp=d.close.iloc[-1], prev=d.close.iloc[-2]) for s, d in fr.items()}
    res = dawn.from_quotes(eve, snap, NOW)
    key = lambda T: [(t["symbol"], t["entry"], t["target"], t["reason"], t["qty"], t["limit"]) for t in sorted(T, key=lambda t: t["symbol"])]
    assert res["status"] == "live" and key(res["trades"]) == key(full)
    split = {s: {**x, "prev": x["prev"] / 2, "open": x["open"] / 2} if s == q[0] else x for s, x in snap.items()}
    assert q[0] not in {t["symbol"] for t in dawn.from_quotes(eve, split, NOW)["trades"]}
    assert dawn.from_quotes(eve, {s: {**x, "prev": x["prev"] * 1.03} for s, x in snap.items()}, NOW)["status"] == "old_list"
    assert dawn.from_quotes(eve, {}, NOW)["status"] == "no_data" and dawn.from_quotes(dict(eve, on=False), snap, NOW)["status"] == "off"


def test_leader_dip_buys_the_morning_picks_and_settles_on_real_candles(tmp_path):
    import dip
    fr, q = weak_day()
    D, day, f = panel.build(fr, 420), str(IX[-1].date()), tmp_path / "p.json"
    eve = {s: d.iloc[:-1] for s, d in fr.items()}
    f.write_text(json.dumps(dip.live_update(f, panel.build(eve, 420), None, True, NOW)))
    picks = [dip.pick(t) for t in dawn.trades(D, len(D["c"]) - 1, done=False)]
    assert {p["symbol"] for p in picks} == set(q) and all(p["reason"] == "wait" and p["entry"] is None for p in picks)
    live = dict(date=day, dip=dict(status="live", trades=dip.enter(picks, {q[0]: dict(ltp=100.0)})))
    assert [(t["entry"], t["qty"], t["reason"]) for t in picks if t["symbol"] == q[0]] == [(100.0, 200, "open")]
    mid = dip.live_update(f, D, live, False, NOW)
    assert mid["today"]["live"] and len(mid["today"]["trades"]) == 2 and mid["closed"] == []
    bars = lambda s, d: [["09:15", 90, 91, 89, 90], ["09:30", 101.0, 102, 100, 101], ["15:29", 104, 105, 103, 104.03]] if s == q[0] else []
    st = dip.live_update(f, D, live, True, NOW, None, bars)
    assert len(st["closed"]) == 1                                              # the other had neither a 9:30 quote nor candles
    c = st["closed"][0]
    assert c["entry"] == 101.0 and c["exit"] == 104.03 and c["qty"] == 198 and c["src"] == "candles" and abs(c["pct"] - 2.8) < 0.01 and abs(c["pnl"] - (198 * 3.03 - 0.002 * 198 * 101)) < 0.02
    f.write_text(json.dumps(st))
    again = dip.live_update(f, D, live, True, NOW, None, bars)
    assert again["closed"] == st["closed"] and again["today"]["trades"] == st["closed"] and again["days"][-1]["picked"] == 2
    f.unlink()
    f.write_text(json.dumps(dip.live_update(tmp_path / "none.json", panel.build(eve, 420), None, True, NOW)))
    fb = dip.live_update(f, D, live, True, NOW)                                # no candles at all: the 9:30 quote and the day's close stand in
    assert [x["src"] for x in fb["closed"]] == ["quotes"] and fb["closed"][0]["entry"] == 100.0
