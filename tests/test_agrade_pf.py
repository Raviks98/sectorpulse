import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import agrade_pf as A  # noqa: E402
import leaders  # noqa: E402
import portfolio as P  # noqa: E402

IX = pd.bdate_range("2024-01-01", periods=80)


def frame(px, o=None, h=None, l=None, ix=IX, vol=1e6):
    px = np.asarray(px, float)
    return pd.DataFrame(dict(open=px if o is None else o, high=px * 1.002 if h is None else h, low=px * 0.998 if l is None else l, close=px, volume=vol), index=ix[:len(px)])


def table(n):
    """n signals on one day. Even ones run to 2R, odd ones fall through the stop."""
    fr, rows = {}, []
    for k in range(n):
        px = np.full(80, 100.0)
        px[11:] = 100 * (1 + 0.03 * np.arange(1, 70)) if k % 2 == 0 else 90.0
        px[11] = 101.0 if k % 2 else px[11]
        fr[f"S{k:02d}"] = frame(px)
        rows.append(dict(tf="1d", date=IX[10], symbol=f"S{k:02d}", stop=92.0, risk=8.0, ext=2.0, wick=30.0, stance="Full Size", rs=50))
    return pd.DataFrame(rows), fr


def flat_scores(fr, best):
    return pd.DataFrame({s: 100.0 if s in best else 10.0 for s in fr}, index=IX)


def test_replay_fills_twenty_places_strongest_first_and_adds_up():
    t, fr = table(30)
    best = {f"S{k:02d}" for k in range(10, 30)}
    rep = A.replay(t, fr, score=flat_scores(fr, best))
    got = {c["symbol"] for c in rep["trades"]} | {o["symbol"] for o in rep["open"]}
    assert got == best
    m = rep["summary"]
    assert m["final_equity"] == round(A.CAP + sum(c["pnl"] for c in rep["trades"]), 0) or rep["open"]
    c = [x for x in rep["trades"] if x["reason"] == "stop"][0]
    assert abs(c["pnl"] - (c["qty"] * (c["exit"] - c["entry"]) - 0.002 * c["qty"] * (c["exit"] + c["entry"]))) < 0.02
    w = [x for x in rep["trades"] if x["reason"] == "target"][0]
    assert w["target"] == 116.0 and w["pct"] < (w["exit"] / w["entry"] - 1) * 100       # 2R from the signal close, after costs
    assert sum(y["pnl"] for y in rep["by_year"]) == m["total_pnl"]


def test_locked_close_is_left_out():
    assert A.locked(105.0, 105.0, 100.0) and A.locked(119.98, 119.98, 100.0)
    assert not A.locked(105.0, 106.0, 100.0) and not A.locked(107.0, 107.0, 100.0) and not A.locked(105.0, 105.0, None)


def test_buy_uses_whole_shares_and_skips_what_does_not_fit():
    s = dict(symbol="X", signal="2024-01-01", stop=90.0, target=120.0)
    p = A.buy(s, 101.0, "2024-01-02", 200000, 200000)
    assert p["qty"] == 99 and A.buy(s, 90.0, "d", 200000, 200000) is None and A.buy(s, 121.0, "d", 200000, 200000) is None
    assert A.buy(dict(s, stop=9000.0, target=20000.0), 12000.0, "d", 200000, 200000) is None
    assert A.buy(s, 101.0, "d", 400000, 400000)["qty"] == 198                                # profits are reinvested
    assert A.buy(s, 101.0, "d", 200000, 5000)["qty"] == 49                                   # never more than the cash left


def trig(sym, stop=90.0, close=101.0):
    return dict(symbol=sym, close=close, trigger=99.0, stop=stop, risk=10.0, wick=2.0, pressure=3, rs=95, group="G")


def test_live_archives_the_old_record_once_and_starts_again(tmp_path):
    p = tmp_path / "portfolio.json"
    p.write_text(json.dumps(dict(P._blank("2023-12-14"), closed=[dict(pnl=-1040)])))
    d = frame([100, 100, 100, 101])
    now = dt.datetime(2024, 1, 4, 19, 0)
    st = A.live_update(p, {"1d": {"triggers": [trig("AAA")]}}, {"AAA": d}, "Full Size", True, now, {"AAA": 88.0})
    old = json.loads((tmp_path / "portfolio_v1.json").read_text())
    assert old["closed"][0]["pnl"] == -1040 and st["ver"] == 2 and st["closed"] == [] and st["slots"] == 20
    assert [x["symbol"] for x in st["pending"]] == ["AAA"] and st["pending"][0]["ls"] == 88.0
    p.write_text(json.dumps(st))
    again = A.live_update(p, {"1d": {"triggers": [trig("AAA")]}}, {"AAA": d}, "Full Size", True, now, {"AAA": 88.0})
    assert len(again["pending"]) == 1 and json.loads((tmp_path / "portfolio_v1.json").read_text()) == old


def test_live_buys_next_day_and_keeps_the_books(tmp_path):
    p = tmp_path / "portfolio.json"
    d = frame([100, 100, 100, 101, 102, 125], o=[100, 100, 100, 101, 103, 118])
    now = dt.datetime(2024, 1, 4, 19, 0)
    run = lambda n, tr, fin=True: A.live_update(p, {"1d": {"triggers": tr}}, {"AAA": d.iloc[:n]}, "Full Size", fin, now, {})
    p.write_text(json.dumps(run(4, [trig("AAA")])))
    day = run(5, [], fin=False)
    assert day["today"][0]["prov"] and day["positions"] == [] and day["pending"]              # during the day: on screen only
    st = run(5, [])
    q = st["positions"][0]
    assert q["entry"] == 103.0 and q["qty"] == int(10000 // 103) and q["target"] == 123.0 and not st["pending"]
    assert st["summary"]["equity_now"] == round(200000 - 0.002 * q["qty"] * 103 + q["qty"] * (102 - 103), 0)
    p.write_text(json.dumps(st))
    end = run(6, [])
    c = end["closed"][0]
    assert c["reason"] == "target" and c["exit"] == 123.0 and end["summary"]["total_pnl"] == round(c["pnl"], 0) and end["summary"]["free"] == 20


def test_live_takes_the_highest_scores_and_nothing_on_stand_aside(tmp_path):
    names = [f"T{k:02d}" for k in range(25)]
    fr = {n: frame([100, 100, 100, 101]) for n in names}
    sc = {n: float(k) for k, n in enumerate(names)}
    now = dt.datetime(2024, 1, 4, 19, 0)
    st = A.live_update(tmp_path / "a.json", {"1d": {"triggers": [trig(n) for n in names]}, "1w": {"triggers": [trig("WWW")]}}, fr, "Reduced", True, now, sc)
    assert [x["symbol"] for x in st["pending"]] == names[:4:-1]
    assert A.live_update(tmp_path / "b.json", {"1d": {"triggers": [trig(names[0])]}}, fr, "Stand Aside", True, now, sc)["pending"] == []


def test_leaders_score_ranks_and_never_looks_ahead():
    ix = pd.bdate_range("2023-01-02", periods=400)
    rng = np.random.default_rng(0)
    fr = {f"S{k}": frame(100 * np.exp(np.cumsum(rng.normal(0.0001 * k, 0.01, 400))), ix=ix, vol=1e7) for k in range(30)}
    fr["THIN"] = frame(np.linspace(100, 300, 400), ix=ix, vol=10)
    now = leaders.latest(fr)
    assert "THIN" not in now and max(now.values()) == 100.0 and 20 < len(now) <= 30
    C, V = leaders.wide(fr)
    a, b = leaders.table(C, V).iloc[300], leaders.table(C.iloc[:301], V.iloc[:301]).iloc[-1]
    assert np.allclose(a.fillna(-1), b.fillna(-1))
    assert np.mean([now[s] for s in ("S27", "S28", "S29") if s in now]) > np.mean([now[s] for s in ("S0", "S1", "S2") if s in now])


def test_a_split_is_never_a_loss(tmp_path):
    t, fr = table(4)
    fr["S00"].iloc[13:, :4] /= 5                                                              # the feed did not adjust the past
    c = [x for x in A.replay(t, fr, score=flat_scores(fr, set()))["trades"] if x["symbol"] == "S00"][0]
    assert c["reason"] == "data" and abs(c["pct"]) < 10
    p = tmp_path / "portfolio.json"
    d = frame([100, 100, 100, 101, 102, 103], o=[100, 100, 100, 101, 103, 102])
    now = dt.datetime(2024, 1, 4, 19, 0)
    run = lambda x, tr: A.live_update(p, {"1d": {"triggers": tr}}, {"AAA": x}, "Full Size", True, now, {})
    for n, tr in ((4, [trig("AAA")]), (5, [])):
        p.write_text(json.dumps(run(d.iloc[:n], tr)))
    before = json.loads(p.read_text())["positions"][0]
    x = d.copy()
    x[["open", "high", "low", "close"]] /= 2                                                  # the feed rewrote the past after a 1:2 split
    st = run(x, [])
    q = st["positions"][0]
    assert q["qty"] == before["qty"] * 2 and abs(q["stop"] - 45) < 1e-9 and st["closed"] == [] and "split" in st["log"][0]["t"]
    assert abs(st["summary"]["equity_now"] - (200000 + before["qty"] * (103 - 103) - 0.002 * before["qty"] * 103)) <= 1
