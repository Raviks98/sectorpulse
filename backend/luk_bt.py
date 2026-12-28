"""Past replay of a champion trader's pullback method (as described in public interviews) on NSE daily files, dead stocks included.
Buy a strong, fast stock when it dips under its rising 9-day average and closes back above it. Stop under that day's low. Long only, no margin.
Every decision uses only data up to that day. Rules were fixed before the first run. Educational use only.

  python backend/luk_bt.py       writes docs/data/luk_bt.json"""
import datetime as dt
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

import monthly as M
import riders as R
import vcp_bt as V

CAP, FEE, SINCE, SPLIT = 100000., 15.34, "2012-01-02", "2019-07-01"
BASE = dict(sup="e9", entry="close", trail="e9", part=0, ext=0, mk="ema", adr=4., run=.30, liq=10., wmax=5., wadr=1., timing=True, hold=60, cost=.4, risk=.5)
RUNS = {"base": {}, "no market filter": dict(mk=None), "market above 50-day line": dict(mk="e50"), "dip to 21-day line": dict(sup="e21"), "exit on 21-day line": dict(trail="e21"),
        "sell a third at 3R": dict(part=3), "sell when far above 9-day line": dict(ext=3), "buy next day above the high": dict(entry="high"), "buy next morning": dict(entry="open"),
        "daily range 3%+": dict(adr=3.), "daily range 5%+": dict(adr=5.), "turnover 1 crore+": dict(liq=1.), "turnover 50 crore+": dict(liq=50.),
        "stop within half the daily range": dict(wadr=.5), "no dip needed (any day)": dict(timing=False), "costs 0.25%": dict(cost=.25), "costs 0.6%": dict(cost=.6), "risk 1%": dict(risk=1.)}
G = {}


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def prep(d):
    a = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close", "v20", "raw")}
    c = a["close"]
    for n in (9, 21, 50, 150):
        a[f"e{n}"] = ema(c, n)
    a["adr"] = ((d.high / d.low - 1) * 100).rolling(20).mean().to_numpy()
    a["r1"], a["r3"] = d.close.pct_change(21, fill_method=None).to_numpy(), d.close.pct_change(63, fill_method=None).to_numpy()
    return a


def dips(a, mk, c):
    """Rows where the setup is complete at the close."""
    o, h, l, x = a["open"], a["high"], a["low"], a["close"]
    e = a[c["sup"]]
    p = np.r_[np.nan, e[:-1]]                                          # yesterday's line: known before the day starts
    up = np.r_[False, e[1:] > e[:-1]]
    rng = np.where(h > l, h - l, np.nan)
    with np.errstate(all="ignore"):
        ok = (x > a["e50"]) & (x > a["e150"]) & (a["e9"] > a["e21"]) & (a["e21"] > a["e50"]) & (a["adr"] >= c["adr"]) & (np.fmax(a["r1"], a["r3"]) >= c["run"]) & (a["v20"] >= c["liq"]) & (a["raw"] >= 30)
        ok &= (x - l) / rng >= .4
        if c["timing"]:
            ok &= up & (l <= p) & (x > p) & (l >= p * (1 - a["adr"] / 100))
        ok &= ~((x == h) & (x > np.r_[np.nan, x[:-1]] * 1.047))           # closed at the upper circuit: cannot be bought
    if c["mk"]:
        ok &= mk[c["mk"]]
    ok[:150] = False
    return np.flatnonzero(ok)


def ride(a, t, c):
    """One trade. The stop counts before anything good in the same bar. None when nothing could be bought. (entry row, entry, stop, legs, reason)"""
    o, h, l, x, n = a["open"], a["high"], a["low"], a["close"], len(a["close"])
    if c["entry"] == "close":
        j, e, first = t, x[t], t + 1
    else:
        j = first = t + 1
        if j >= n or h[j] == l[j]:
            return None
        e = o[j]
        if c["entry"] == "high":
            if h[j] <= h[t]:
                return None
            e = max(o[j], h[t])
    st = min(l[t], e * .985)
    w = (e - st) / e * 100
    if not 0 < w <= min(c["wmax"], a["adr"][t] * c["wadr"]):
        return None
    legs, left, out = [], 1., False
    for k in range(first, n):
        if h[k] == l[k] and k > j and x[k] < x[k - 1] * .982:               # locked at the lower circuit: no buyer
            continue
        if out and k > j:
            return j, e, st, legs + [(k, o[k], left)], out
        if l[k] <= st:
            return j, e, st, legs + [(k, min(o[k], st) if k > j else st, left)], "stop"
        if c["part"] and left == 1. and h[k] >= e + c["part"] * (e - st):
            legs, left = [(k, max(o[k], e + c["part"] * (e - st)), 1 / 3)], 2 / 3
        if x[k] < a[c["trail"]][k]:
            out = "line"
        elif c["ext"] and x[k] > a["e9"][k] * (1 + c["ext"] * a["adr"][k] / 100):
            out = "strength"
        elif k - j >= c["hold"]:
            out = "time"
    return j, e, st, legs + [(n - 1, x[-1], left)], "open"


def work(s):
    d = V.frame(G["W"], s)
    if len(d) < 160:
        return {}
    a, day = prep(d), [str(t.date()) for t in d.index]
    at = G["ix"].get_indexer(d.index)
    mk = {k: v[at] for k, v in G["mk"].items()}
    dead, s0, res = len(G["ix"]) - 1 - at[-1] >= 15, d.index.searchsorted(pd.Timestamp(SINCE)), {}
    for name, ch in RUNS.items():
        c, free, L = dict(BASE, **ch), -1, []
        for t in dips(a, mk, c):
            if t < s0 or t <= free:
                continue
            r = ride(a, t, c)
            if not r:
                continue
            j, e, st, legs, why = r
            if why == "open" and dead:
                why, legs = "gone", legs[:-1] + [(legs[-1][0], legs[-1][1] * .8, legs[-1][2])]
            free = legs[-1][0]
            g = sum(px * f for _, px, f in legs) / e
            L.append(dict(s=s, d=day[j], x=day[legs[-1][0]], e=float(e), st=float(st), w=float((e - st) / e * 100), pct=float((g - 1) * 100 - c["cost"]), why=why, days=int(free - j + 1), run=float(a["r3"][t]),
                          legs=[(day[k], float(px), float(f)) for k, px, f in legs], v=float(a["v20"][t])))
        res[name] = L
    return res


def summ(L):
    D = [x for x in L if x["why"] != "open"]
    if not D:
        return dict(trades=0)
    p, rr = np.array([x["pct"] for x in D]), np.array([x["pct"] / x["w"] for x in D])
    a, b, q = p[p > 0], p[p <= 0], np.sort(p)[::-1]
    return dict(trades=len(D), win=round((p > 0).mean() * 100, 1), avg=round(p.mean(), 2), median=round(float(np.median(p)), 2), avg_win=round(a.mean(), 1) if len(a) else None, avg_loss=round(b.mean(), 1) if len(b) else None,
                pf=round(a.sum() / -b.sum(), 2) if b.sum() else None, avg_r=round(rr.mean(), 2), best_r=round(rr.max(), 1), best=round(p.max(), 1), worst=round(p.min(), 1), days=round(np.mean([x["days"] for x in D]), 1), stop_pct=round(np.mean([x["w"] for x in D]), 1),
                avg_without_best_1pct=round(q[max(1, len(q) // 100):].mean(), 2) if len(q) > 1 else None, stopped=round(np.mean([x["why"] == "stop" for x in D]) * 100, 1))


def account(L, W, c, slots=8, big=.25):
    """Risk a fixed part of the account per trade, at most a quarter in one stock, eight places, own cash only. Fastest 3-month riser first."""
    ix, cf = W["c"].index, W["cf"]
    col = {s: i for i, s in enumerate(cf.columns)}
    P = cf.to_numpy()
    by, cash, held, eq, won, n, skip, half = {}, CAP, [], [], 0, 0, 0, c["cost"] / 200
    for x in L:
        by.setdefault(x["d"], []).append(x)
    v0 = CAP
    for t in range(ix.searchsorted(pd.Timestamp(SINCE)), len(ix)):
        day, keep = str(ix[t].date()), []
        for p in held:                                                 # today's new buys never pay for each other's sales
            while p["legs"] and p["legs"][0][0] <= day and p["x"]["why"] != "open":
                _, px, f = p["legs"].pop(0)
                g = p["q"] * f * px * (1 - half) - FEE
                cash, p["got"], p["f"] = cash + g, p["got"] + g, p["f"] - f
            if p["legs"]:
                keep.append(p)
            else:
                n, won = n + 1, won + (p["got"] > p["paid"])
        held = keep
        for x in sorted(by.get(day, []), key=lambda x: -x["run"]):
            m = min(v0 * c["risk"] / x["w"], v0 * big, cash / (1 + half))
            if len(held) >= slots or m < 2000:
                skip += 1
                continue
            cash -= m * (1 + half)
            held.append(dict(x=x, q=m / x["e"], legs=list(x["legs"]), paid=m * (1 + half), got=0., f=1.))
        keep = []
        for p in held:                                                 # a buy at the day's price can be stopped the same day
            if p["legs"][0][0] == day and p["x"]["d"] == day and p["x"]["why"] != "open":
                _, px, f = p["legs"].pop(0)
                g = p["q"] * f * px * (1 - half) - FEE
                cash, p["got"], p["f"] = cash + g, p["got"] + g, p["f"] - f
            if p["legs"]:
                keep.append(p)
            else:
                n, won = n + 1, won + (p["got"] > p["paid"])
        held = keep
        v0 = cash + sum(p["q"] * p["f"] * (P[t, col[p["x"]["s"]]] if P[t, col[p["x"]["s"]]] > 0 else p["x"]["e"]) for p in held)
        eq.append(dict(d=day, eq=v0, used=1 - cash / v0))
    out = R.curve(eq, CAP)
    yr = pd.Series([e["eq"] for e in eq], pd.to_datetime([e["d"] for e in eq])).resample("YE").last()
    out.update(final=round(eq[-1]["eq"]), trades=n, win=round(won / n * 100, 1) if n else None, skipped=skip, invested=round(np.mean([e["used"] for e in eq]) * 100), years={str(k.year): round(v * 100, 1) for k, v in (yr / yr.shift(1).fillna(CAP) - 1).items()})
    return out, eq


def study(W, funds, procs=None):
    ix = W["c"].index
    m = (1 + W["mkt"]).cumprod().to_numpy()
    G.update(W=W, ix=ix, mk=dict(ema=ema(m, 9) > ema(m, 21), e50=m > ema(m, 50)))
    names = [s for s in W["c"].columns if s not in funds and not M.FUND.search(s) and W["c"][s].notna().sum() >= 160]
    with mp.get_context("fork").Pool(procs) as pool:
        got = pool.map(work, names, chunksize=8)
    out = dict(generated=dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST"), since=SINCE, until=str(ix[-1].date()), stocks=len(names), runs={})
    i0 = ix.searchsorted(pd.Timestamp(SINCE))
    out["market"] = R.curve([dict(d=str(ix[t].date()), eq=float(m[t] / m[i0 - 1] * CAP)) for t in range(i0, len(ix))], CAP)
    for name, ch in RUNS.items():
        L = [x for r in got for x in r.get(name, [])]
        acc, eq = account(L, W, dict(BASE, **ch))
        out["runs"][name] = dict(all=summ(L), first=summ([x for x in L if x["d"] < SPLIT]), second=summ([x for x in L if x["d"] >= SPLIT]), account=acc)
        if name == "base":
            out["curve"] = [[e["d"], round(e["eq"])] for e in eq[::5]]
            out["trades"] = [[x["s"], x["d"], round(x["e"], 2), round(x["st"], 2), x["x"], x["why"], round(x["pct"], 2), x["days"]] for x in sorted(L, key=lambda x: x["d"], reverse=True)]
        print(name, json.dumps(out["runs"][name], default=float), flush=True)
    return out


if __name__ == "__main__":
    now, t0 = dt.datetime.now(R.IST), time.time()
    W, funds = V.load(dt.date(2010, 6, 1), now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1))
    print("loaded", round(time.time() - t0), "s", flush=True)
    (R.OUT / "luk_bt.json").write_text(json.dumps(study(W, funds), separators=(",", ":"), default=float))
