"""Calm Trend: stocks that rise steadily, on strong buying volume, with shallow falls. Checked once a month, held for months. Paper only, educational use only.

On the last session of a month, among the 500 most traded stocks (the same list as Monthly Momentum) three marks are added, each a rank:
  trend    the rise from 126 to 5 and from 250 to 21 sessions ago, each over the usual daily move
  volume   the share of the traded value of 126 sessions that came on rising days, less the falling days (On-Balance Volume), and rising over falling days for 50 sessions
  calm     how small the falling days of the last 126 sessions were
A held stock is sold when it is no longer among the first 60. Free places go to the best stocks that are not held. All at the next open.
While the average liquid stock is below its own 200-day average nothing is changed: no buying and no selling.
One exception, once: when the live record is new and the market is weak at its first check, the best 5 are bought (half of the places). The rest follows when the market is no longer weak.
1,30,000 rupees in 10 equal places, its part of the plan (config/plan.json). Money, costs and orders exactly as in monthly.py, whose code is used here.
A stock whose price is reset by a very large dividend or a demerger is counted as sold at the last price before it, and is left alone for 126 sessions.
How it was chosen (December 2026): 56 indicators and 19 combinations on 2011 to 2018 only, then one look at the later years. It does not beat Monthly Momentum's profit; it falls less.
It was tested as a replacement for A-Grade Daily and Weekly Leaders.

  evening(...)                      called by riders.py after its own work
  python backend/calm.py replay     every past trade for Results Lab, from NSE's daily files since 2010, stocks that later died included"""
import importlib.util
import json
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

spec = importlib.util.find_spec("monthly")                            # a second copy of monthly.py with its own numbers, so the two records never touch
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
R, OUT = B.R, B.OUT
B.CAP, B.SLOTS, B.BUFFER, B.RULE = 130000, 10, 60, dict(B.RULE, capital=130000, slots=10)
HALF = 5                                                              # places filled at the start of the live record in a weak market
money, REST = B.step, 126


def market(W, t):
    """Is the average liquid stock above its own 200-day average?"""
    level = (1 + W["mkt"].values[:t + 1]).cumprod()
    return len(level) >= 200 and level[-1] > level[-200:].mean()


def resets(W):
    """Days on which a price was reset by something that is not a bonus or a split."""
    if "reset" not in W:
        a = W["adj"]
        W["reset"] = ((a / a.shift(1) - 1).abs() > 1e-4) & ((W["o"] / W["cf"].shift(1) - 1).abs() < 1e-5)
    return W["reset"].values


def ranking(W, t, funds):
    """Column numbers, best first, as they stand at the close of session t."""
    if t < 252:
        return []
    c, cols = W["cf"].values[t - 252:t + 1], W["c"].columns
    r, v = np.clip(np.nan_to_num(W["r"].values[t - 249:t + 1]), -.4, .4), np.nan_to_num(W["val"].values[t - 125:t + 1])
    ok = (W["c"].values[t] > 0) & (c[0] > 0) & W["eq"].values[t] & ~np.array([s in funds or bool(B.FUND.search(s)) for s in cols])
    m = np.where(ok, np.median(v, axis=0), 0)
    U = np.argsort(-m, kind="stable")[:B.LIST]
    U = np.sort(U[m[U] > .3])
    r, v, half = r[:, U], v[:, U], r[-126:, U]
    with np.errstate(all="ignore"):
        marks = [(.5, (c[-6, U] / c[-127, U] - 1) / half.std(axis=0, ddof=1)), (.5, (c[-22, U] / c[-251, U] - 1) / r.std(axis=0, ddof=1)),
                 (.5, (np.sign(half) * v).sum(axis=0) / v.sum(axis=0)), (.5, np.where(r[-50:] > 0, v[-50:], 0).sum(axis=0) / np.where(r[-50:] < 0, v[-50:], 0).sum(axis=0)),
                 (1, -np.sqrt((np.minimum(half, 0) ** 2).mean(axis=0)))]
    g = np.all([np.isfinite(x) for _, x in marks], axis=0)
    s = sum(w * x[g].argsort().argsort() for w, x in marks)
    return list(U[g][np.argsort(-s, kind="stable")])


plain = B.decide


def decide(st, W, t, funds, slots=10, buffer=60):
    first = st.pop("first", False)                                    # only a new live record has this mark, never a replay
    st["picked"], st["weak"] = str(W["c"].index[t].date()), not market(W, t)
    if st["weak"]:
        st["free"] = 0
        if first and not st["positions"]:
            plain(st, W, t, funds, slots, buffer)
            st["free"] = st["half"] = min(HALF, len(st["pending"]))
        return
    plain(st, W, t, funds, slots, buffer)


def fits(W, t, s, place):
    """Can one place buy this stock at the open of session t? The same questions monthly.step asks."""
    at = lambda k: float(W[k].iat[t, W["c"].columns.get_loc(s)]) if s in W["c"].columns else float("nan")
    return at("o") > 0 and place >= at("rawo") and not (at("h") == at("l") and at("r") > .018)


def step(st, W, t, funds, slots=10, buffer=60, cost=B.COST):
    Z, cols, day = resets(W), W["c"].columns, str(W["c"].index[t].date())
    for p in list(st["positions"]):
        if p["symbol"] in cols and Z[t, cols.get_loc(p["symbol"])]:
            got, paid = p["qty"] * p["last"] * (1 - cost / 2), p["qty"] * p["entry"] * (1 + cost / 2)
            st["cash"] += got
            st["positions"].remove(p)
            st["closed"].append(dict(symbol=p["symbol"], signal=p["signal"], entry_date=p["entry_date"], entry=p["entry"], qty=p["qty"], exit_date=day, exit=round(p["last"], 2), reason="reset",
                                     pnl=round(got - paid - B.FEE, 2), pct=round((got / paid - 1) * 100, 2), days=p["days"] + 1))
    fresh = Z[max(0, t - REST + 1):t + 1].any(axis=0)
    st["pending"] = [q for q in st["pending"] if q["symbol"] in cols and not fresh[cols.get_loc(q["symbol"])]]
    half = st.pop("half", 0)
    if half:
        place = min(R.worth(st) / slots, st["cash"] / (1 + cost / 2))
        st["pending"] = [q for q in st["pending"] if fits(W, t, q["symbol"], place)][:half]
    money(st, W, t, funds, slots, buffer, cost)


def run(W, funds, since, slots=10, buffer=60, cost=B.COST):
    return first(W, funds, since, slots, buffer, cost)


first = B.run
B.ranking, B.decide, B.step, B.run = ranking, decide, step, run


def evening(W, now, funds=None, out=OUT):
    path = out / "calm.json"
    st = B.advance(R.load(path), W, funds if funds is not None else B.fund_names(W["c"].index[-1].date()), now)
    st["market_on"] = bool(market(W, len(W["c"]) - 1))
    path.write_text(json.dumps(st, separators=(",", ":"), default=float))
    print("calm trend:", st["last_date"], "value", st["summary"]["value"], "held", len(st["positions"]), "to buy", [p["symbol"] for p in st["pending"][:st.get("free", 0)]], "next check", st["next_check"], "market on", st["market_on"])


def replay():
    with tempfile.TemporaryDirectory() as d:                          # monthly.py writes its own file names: they go to an empty folder first
        B.OUT = pathlib.Path(d)
        res = B.replay()
        live = R.load(B.OUT / "monthly.json")
    names = ("This account: 10 stocks", "Double costs", "10 stocks, sold as soon as they leave the first 10", "20 stocks", "30 stocks")
    res["checks"] = [dict(c, name=n) for c, n in zip(res["checks"], names) if "first 10" not in n]
    (OUT / "calm_replay.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    if not R.load(OUT / "calm.json"):
        (OUT / "calm.json").write_text(json.dumps(live, separators=(",", ":"), default=float))


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        replay()
    else:
        print("use: python backend/calm.py replay (the evening step runs from riders.py)")
