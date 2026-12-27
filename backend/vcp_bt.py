"""Past replay of the Contractions (VC) breakouts that the Live record logs. Uses the scanner's own functions, day by day, on NSE's
daily files with stocks that later died included. Every decision uses only data up to that day. Educational use only.

  python backend/vcp_bt.py       writes docs/data/vcp_bt.json

Two views, both fixed before the first run:
  record   every stock, bought at the close of the breakout day, as the Live record counts it
  real     20-day middle traded value of 1 crore or more and price 20 or more, bought at the next open, no buy when locked at the upper circuit,
           no sale while locked at the lower circuit
Costs are 0.4% a round trip in both. A stock that stops trading while held is closed 20% under its last price."""
import concurrent.futures as cf
import datetime as dt
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import yaml

import ledger
import monthly as M
import patterns as P
import riders as R

COST, H, CAP, SLOTS, FEE = .004, 60, 100000, 10, 15.34
CONF = P.cfg(yaml.safe_load((R.OUT.parents[1] / "config" / "settings.yaml").read_text()).get("patterns"))
G = {}


def signals(d, c=CONF, start=0):
    """Rows of d where the scanner would log a fresh breakout: (row, stop, trigger)."""
    if len(d) < 131:
        return []
    d = d.copy()
    d["e50"], d["e200"] = d.close.ewm(span=50, adjust=False).mean(), d.close.ewm(span=200, adjust=False).mean()
    x, out = d.close.to_numpy(), []
    up = (x > d.e50.to_numpy()) & (d.e50 > d.e200).to_numpy()
    for t in range(max(130, start), len(d)):
        if not up[t] or x[t] <= x[t - 1]:
            continue
        v = P._vcp(d.iloc[max(0, t - 399):t + 1], c)
        if not v:
            continue
        ce, sl = P.vc_level(v, c), v["lo"]
        if not (x[t] > ce >= x[t - 1]) or not 0 < sl < x[t] or not P.vc_pass(v, 2, c):
            continue
        if P.vc_pass(v, P.stage(P.weekly(d.iloc[:t + 1][["open", "high", "low", "close", "volume"]])), c):
            out.append((t, sl, ce))
    return out


def follow(o, h, l, c, j, stop):
    """Bought at the open of row j. The stop counts first; a bar that opens beyond a level fills at its open. (reason, price, row)"""
    e = o[j]
    tp, end = e + 2 * (e - stop), j + H - 1
    for k in range(j, min(end, len(c) - 1) + 1):
        shut = h[k] == l[k] and k > j and c[k] < c[k - 1] * .982     # locked at the lower circuit: no buyer
        if shut:
            continue
        if l[k] <= stop or (k > j and c[k - 1] <= stop):
            return "stop", min(o[k], stop) if k > j else stop, k
        if h[k] >= tp:
            return "target", max(o[k], tp), k
        if k >= end:
            return "timeout", c[k], k
    for k in range(end + 1, len(c)):
        if h[k] != l[k]:
            return "timeout", o[k], k
    return "open", c[-1], len(c) - 1


def frame(W, s):
    d = pd.DataFrame({k: W[a][s] for k, a in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("volume", "vol"), ("v20", "v20"), ("raw", "raw"))})
    d = d[d.close > 0]
    d["open"] = d.open.where(d.open > 0, d.close)
    return d


def work(s):
    d, last, since = frame(G["W"], s), G["last"], G["since"]
    a = dict(o=d.open.to_numpy(), h=d.high.to_numpy(), l=d.low.to_numpy(), c=d.close.to_numpy())
    a["e9"], a["e21"] = d.close.ewm(span=9, adjust=False).mean().to_numpy(), d.close.ewm(span=21, adjust=False).mean().to_numpy()
    n, day = len(d), [str(t.date()) for t in d.index]
    dead = n and (len(G["ix"]) - 1 - G["ix"].get_loc(d.index[-1])) >= 15
    rec, real, free1, free2 = [], [], -1, -1
    for t, sl, ce in signals(d, start=int(d.index.searchsorted(pd.Timestamp(since)))):
        e = a["c"][t]
        base = dict(symbol=s, signal=day[t], stop=sl, value_cr=round(float(d.v20.iloc[t]), 2))
        if t > free1:                                                 # the record keeps one open entry per stock
            x = ledger.exits(a, t, e, sl, e + 2 * (e - sl), e + 3 * (e - sl), H)
            risk = (e - sl) / e * 100
            why, r, nb = x["A"][:3]
            if why == "open" and dead:
                why, r = "gone", (a["c"][-1] * .8 - e) / (e - sl)
            free1 = t + max([nb] if why != "open" else [n])
            alt = {k: (None if x[k][1] is None else round(x[k][1] * risk - COST * 100, 2)) for k in "BCDEFG"}
            rec.append(dict(base, entry_date=day[t], entry=e, risk=risk, reason=why, days=nb, exit_date=day[min(t + nb, n - 1)],
                            r=r, pct=None if r is None else r * risk - COST * 100, alt=alt))
        if t > free2 and t + 1 < n and d.v20.iloc[t] >= 1 and d.raw.iloc[t] >= 20:
            j = t + 1
            q = a["o"][j]
            if (a["h"][j] == a["l"][j] and q > e * 1.018) or q <= sl:
                real.append(dict(base, reason="locked" if q > sl else "gap", pct=None))
                continue
            why, px, k = follow(a["o"], a["h"], a["l"], a["c"], j, sl)
            if why == "open" and dead:
                why, px = "gone", a["c"][-1] * .8
            free2 = k
            real.append(dict(base, entry_date=day[j], entry=q, risk=(q - sl) / q * 100, reason=why, exit=px, exit_date=day[k], days=k - j + 1,
                             pct=(px / q - 1) * 100 - COST * 100, mom=float(e / a["c"][max(0, t - 126)] - 1)))
    return rec, real


def summ(L):
    D = [x for x in L if x.get("pct") is not None and x["reason"] != "open"]
    if not D:
        return dict(trades=0)
    p = np.array([x["pct"] for x in D])
    a, b = p[p > 0], p[p <= 0]
    f = lambda k: round(sum(x["reason"] == k for x in D) / len(D) * 100, 1)
    return dict(trades=len(D), win_rate=round(len(a) / len(D) * 100, 1), avg=round(p.mean(), 2), median=round(float(np.median(p)), 2), avg_win=round(a.mean(), 2) if len(a) else None, avg_loss=round(b.mean(), 2) if len(b) else None,
                pf=round(a.sum() / -b.sum(), 2) if len(b) else None, best=round(p.max(), 1), worst=round(p.min(), 1), days=round(np.mean([x["days"] for x in D]), 1),
                target=f("target"), stop=f("stop"), timeout=f("timeout"), gone=f("gone"), avg_risk=round(np.mean([x["risk"] for x in D]), 1))


def account(T, W, since):
    """Ten equal places, next-open buys, the strongest 6-month rise first when there are more signals than places."""
    ix, cash, held, eq, C = W["c"].index, float(CAP), [], [], []
    by = {}
    for x in T:
        if x.get("entry_date"):
            by.setdefault(x["entry_date"], []).append(x)
    skip = 0
    val = lambda: cash + sum(p["q"] * p["last"] for p in held)
    for t in range(ix.searchsorted(pd.Timestamp(since)), len(ix)):
        day, v0 = str(ix[t].date()), val()
        for x in sorted(by.get(day, []), key=lambda x: -x["mom"]):
            m = min(v0 / SLOTS, cash / (1 + COST / 2))
            if len(held) >= SLOTS or m < v0 / SLOTS / 2:
                skip += 1
                continue
            cash -= m * (1 + COST / 2)
            held.append(dict(x=x, q=m / x["entry"], last=x["entry"]))
        keep = []
        for p in held:
            if p["x"]["exit_date"] <= day and p["x"]["reason"] != "open":
                g = p["q"] * p["x"]["exit"] * (1 - COST / 2) - FEE
                cash += g
                C.append(g - p["q"] * p["x"]["entry"] * (1 + COST / 2))
            else:
                c = float(W["cf"].at[ix[t], p["x"]["symbol"]])
                p["last"] = c if c > 0 else p["last"]
                keep.append(p)
        held = keep
        eq.append(dict(d=day, eq=round(val(), 0)))
    return dict(R.curve(eq, CAP), final=eq[-1]["eq"], trades=len(C), skipped=skip, win_rate=round(np.mean([c > 0 for c in C]) * 100, 1) if C else None), eq


def load(first, last):
    days = [d.date() for d in pd.bdate_range(first, last)]

    def one(d):
        for n in range(6):
            time.sleep(.35 + 25 * n)
            try:
                return M.bhav(d)
            except RuntimeError as e:
                err = e
        raise err
    with cf.ThreadPoolExecutor(3) as ex:
        got = [x for x in ex.map(one, days) if x is not None]
    x = pd.concat(got, ignore_index=True)
    x = x[x.ser.isin(["EQ", "BE", "BZ"])].copy()
    funds = set(x.sym[x["isin"].str.startswith("INF")])
    x["dq"] = x.qty                                                   # table() carries this column, used here for the volume
    print("files", x.d.nunique(), "of", len(days), "stocks", x.sym.nunique(), flush=True)
    acts, a = [], days[0]
    while a <= last:
        acts += R.api("corporates-corporateActions?index=equities", "corporate-filings-actions", a, min(a + dt.timedelta(days=29), last))
        a += dt.timedelta(days=30)
        time.sleep(.3)
    ren = R.renames((R.grab(R.A + "content/equities/symbolchange.csv") or b"").decode("latin1"))
    W = R.table(x.drop(columns="isin"), acts, ren)
    W["vol"] = W["dq"] / W["adj"]
    return W, funds | {ren.get(s, s) for s in funds}


def study(W, funds, since, split="2019-07-01", procs=None):
    ix = W["c"].index
    G.update(W=W, ix=ix, last=ix[-1], since=since)
    names = [s for s in W["c"].columns if s not in funds and not M.FUND.search(s) and W["c"][s].notna().sum() > 130]
    t0 = time.time()
    with mp.get_context("fork").Pool(procs) as pool:
        res = pool.map(work, names, chunksize=8)
    rec, real = [x for a, _ in res for x in a], [x for _, b in res for x in b]
    mk = (1 + W["mkt"]).cumprod()
    for L in (rec, real):
        for x in L:
            if x.get("pct") is not None:
                i, k = ix.get_loc(pd.Timestamp(x["entry_date"])), ix.get_loc(pd.Timestamp(x["exit_date"]))
                x["mkt"] = float(mk.iloc[k] / mk.iloc[i if L is rec else i - 1] - 1) * 100
    print("stocks", len(names), "seconds", round(time.time() - t0), flush=True)
    acc, eq = account(real, W, since)
    done = lambda L: [x for x in L if x.get("pct") is not None and x["reason"] != "open"]
    out = dict(generated=dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST"), since=since, until=str(ix[-1].date()), stocks=len(names), cost_pct=COST * 100)
    for n, L in (("record", rec), ("real", real)):
        out[n] = dict(all=dict(summ(L), market=round(float(np.mean([x["mkt"] for x in done(L)])), 2) if done(L) else None, open=sum(x["reason"] == "open" for x in L)),
                      first=summ([x for x in L if x["signal"] < split]), second=summ([x for x in L if x["signal"] >= split]),
                      years={y: summ([x for x in L if x["signal"][:4] == y]) for y in sorted({x["signal"][:4] for x in L})})
    out["real"]["not_bought"] = {k: sum(x["reason"] == k for x in real) for k in ("locked", "gap")}
    big = [x for x in real if x["value_cr"] >= 10]
    out["real"]["over_10cr"] = summ(big)
    alt = {}
    for k, n in zip("BCDEFG", ("target 3x", "half at 2x, rest 9-day line", "half at 2x, rest 21-day line", "21-day line only", "2x, stop to cost after 1x", "half at 1x, rest 3x")):
        p = np.array([x["alt"][k] for x in rec if x["alt"][k] is not None])
        alt[n] = dict(trades=len(p), win_rate=round((p > 0).mean() * 100, 1), avg=round(p.mean(), 2), pf=round(p[p > 0].sum() / -p[p <= 0].sum(), 2)) if len(p) else {}
    out["other_exits"] = alt
    out["account"] = dict(acc, curve=[[e["d"], e["eq"]] for e in eq[::8]])
    out["trades"] = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in x.items() if k not in ("mom", "alt")} for x in sorted(real, key=lambda x: x["signal"], reverse=True)]
    out["record_trades"] = [[x["symbol"], x["signal"], round(x["entry"], 2), x["reason"], None if x["pct"] is None else round(x["pct"], 2)] for x in sorted(rec, key=lambda x: x["signal"], reverse=True)]
    return out


if __name__ == "__main__":
    now = dt.datetime.now(R.IST)
    W, funds = load(dt.date(2010, 6, 1), now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1))
    res = study(W, funds, "2012-01-02")
    (R.OUT / "vcp_bt.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("trades", "record_trades")}, indent=1, default=float)[:9000])
