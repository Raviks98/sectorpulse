import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import notify  # noqa: E402
import riders as R  # noqa: E402

NOW = dt.datetime(2026, 12, 23, 20, 0, tzinfo=R.IST)
DAYS = pd.bdate_range(end="2026-12-22", periods=320)
MEET = len(DAYS) - 40                                                    # session of the results meeting


def raw(jump=1.08, deliv=5.0, after=1.002, last=len(DAYS), split=None):
    """60 plain stocks and STAR, which jumps on its results with heavy delivery at its high."""
    rng, rows = np.random.default_rng(3), []
    for k in range(61):
        s = "STAR" if k == 0 else f"P{k:02d}"
        g = np.exp(rng.normal(0, .004 if k == 0 else .01, len(DAYS)) + (.001 if k == 0 else 0))
        dq = np.full(len(DAYS), 4e5)
        if k == 0:
            g[MEET:] = np.exp(np.random.default_rng(1).normal(0, .001, len(DAYS) - MEET)) * after
            g[MEET] = jump
            dq[MEET:MEET + 2] *= deliv
        c = 200 * np.cumprod(g)
        o = c / g * (1 + (g - 1) * .3)
        c, o = c.copy(), o.copy()
        if split and k == 0:
            c[split:] /= 2
            o[split:] /= 2
        rows.append(pd.DataFrame(dict(d=DAYS, sym=s, ser="EQ", o=o, h=np.maximum(o, c) * 1.004, l=np.minimum(o, c) * .996, c=c, qty=1e6, val=20.0 + k * .01 + np.arange(len(DAYS)) * .001, dq=dq)))
    x = pd.concat(rows, ignore_index=True)
    return x[x.d <= DAYS[last - 1]]


def meet(day, s="STAR"):
    return [dict(bm_symbol=s, bm_date=f"{day:%d-%b-%Y}", bm_purpose="Quarterly Results", bm_desc="")]


def go(x, rows=None, st=None, acts=()):
    W = R.table(x, list(acts), {})
    return R.advance(st, W, rows or meet(DAYS[MEET]), {}, NOW), W


def test_price_factors():
    assert R.factor("Bonus- 1:2") == 2 / 3 and R.factor("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share") == .2
    assert R.factor("Interim Dividend - Rs 5 Per Share") == 1 and R.factor(None) == 1


def test_a_rewarded_result_is_bought_at_the_next_open_and_sold_after_the_50_day_average():
    st, W = go(raw(last=MEET + 1))
    assert st["pending"] == [] and any(r["symbol"] == "STAR" and r["ok"] is None for r in st["recent"])     # only the first of the two sessions is known
    st, W = go(raw(last=MEET + 2), st=st)
    assert [p["symbol"] for p in st["pending"]] == ["STAR"] and st["positions"] == []
    st, W = go(raw(last=MEET + 3), st=json.loads(json.dumps(st)))
    p = st["positions"][0]
    assert p["entry_date"] == str(DAYS[MEET + 2].date()) and abs(p["entry"] - W["o"]["STAR"].iloc[-1]) < .01 and p["qty"] == int(10000 // W["rawo"]["STAR"].iloc[-1])
    st, W = go(raw(after=.985), st=st)
    c = st["closed"][0]
    cl, m = W["cf"]["STAR"], W["ma50"]["STAR"]
    out = next(d for d in cl.index[cl.index > DAYS[MEET + 1]] if cl[d] < m[d])
    assert c["reason"] == "ma50" and pd.Timestamp(c["exit_date"]) == cl.index[cl.index.get_loc(out) + 1] and c["pct"] < 0 and st["positions"] == []


def test_no_signal_without_the_jump_the_delivery_or_the_results():
    for kw, rows in ((dict(jump=1.02), None), (dict(deliv=1.2), None), (dict(), meet(DAYS[MEET + 12]))):
        st, _ = go(raw(last=MEET + 2, **kw), rows)
        assert st["pending"] == []


def test_steps_one_day_at_a_time_equal_one_long_run_and_a_replay():
    st, _ = go(raw(last=MEET + 1))
    a = json.loads(json.dumps(st))
    for n in range(MEET + 2, len(DAYS) + 1, 3):
        st, _ = go(raw(last=n, after=.99), st=json.loads(json.dumps(st)))
    st, _ = go(raw(after=.99), st=st)
    b, W = go(raw(after=.99), st=a)
    assert st["closed"] == b["closed"] and abs(st["cash"] - b["cash"]) < .01 and len(st["closed"]) == 1
    rep = R.replay(W, R.events(W, {(MEET, W["c"].columns.get_loc("STAR"))}), since="2026-01-01", split="2026-06-01")
    assert rep["trades"][0]["pct"] == st["closed"][0]["pct"] and rep["summary"]["final"] == rep["curve"][-1][1]


def test_a_split_while_held_changes_shares_and_not_the_value():
    s = MEET + 10
    st, _ = go(raw(last=s))
    st, _ = go(raw(last=MEET + 1))
    st, _ = go(raw(last=s), st=st)
    q, e, v = st["positions"][0]["qty"], st["positions"][0]["entry"], R.worth(st)
    acts = [dict(symbol="STAR", exDate=f"{DAYS[s]:%d-%b-%Y}", subject="Bonus 1:1")]
    st, _ = go(raw(last=s + 1, split=s), st=json.loads(json.dumps(st)), acts=acts)
    p = st["positions"][0]
    assert p["qty"] == 2 * q and abs(p["entry"] - e / 2) < .02 and abs(R.worth(st) - v) < 100


def test_market_hours_prices_change_nothing_in_the_record(tmp_path):
    st, _ = go(raw(last=MEET + 1))
    st, _ = go(raw(last=MEET + 2), st=st)
    (tmp_path / "riders.json").write_text(json.dumps(st, default=float))
    d = DAYS[MEET + 2]
    now = dt.datetime(d.year, d.month, d.day, 9, 40, tzinfo=R.IST)
    fr = dict(STAR=pd.DataFrame(dict(open=[250.0], close=[255.0]), index=[d]))
    r = R.mark(fr, now, tmp_path)
    assert r["rows"] == [dict(symbol="STAR", kind="buy", open=250.0, last=255.0, qty=40)] and json.loads((tmp_path / "riders.json").read_text())["positions"] == []
    assert R.mark(dict(STAR=fr["STAR"].set_axis([DAYS[MEET + 1]])), now, tmp_path) is None


def test_telegram_messages_are_sent_once(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    sent = []
    post = lambda t: sent.append(t) or True
    st = dict(last_date="2026-12-22", place=10000, pending=[dict(symbol="STAR", signal="2026-12-22", close=250.0, x=8.1, dr=5.2, near=-.5)],
              positions=[dict(symbol="OLD&CO", go=True, last=90.0, entry=100.0, entry_date="2026-11-02", ma50=95.0), dict(symbol="KEEP", go=False, last=90.0, entry=80.0, entry_date="2026-11-02")])
    (tmp_path / "riders.json").write_text(json.dumps(st))
    assert notify.riders(tmp_path, NOW, post) == 3 and notify.riders(tmp_path, NOW, post) == 0          # hello, buys, sells
    t = "\n".join(sent)
    assert "STAR" in t and "about 40 shares" in t and "OLD&amp;CO" in t and "KEEP" not in t
    (tmp_path / "riders_live.json").write_text(json.dumps(dict(date="2026-12-23", after="2026-12-22", rows=[dict(symbol="STAR", kind="buy", open=251.0, last=252.0, qty=39), dict(symbol="OLD&CO", kind="sell", open=89.0, last=88.0)])))
    sent.clear()
    assert notify.riders(tmp_path, NOW, post) == 2 and notify.riders(tmp_path, NOW, post) == 0
    assert "39 shares at ₹251.00" in sent[0] and "-11.0%" in sent[1]
