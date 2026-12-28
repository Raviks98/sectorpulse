"""Second replay of the pullback method, with the stricter stock filters from a study manual. Swing trades on NSE daily files, dead stocks included.
Rules were fixed before the first run. Every decision uses only data up to that day. Educational use only.

  python backend/luk2_bt.py       writes docs/data/luk2_bt.json

Buy side, all four needed: a flat base of about five months, then a gap up on the highest volume of a year that still holds the upper half of the gap,
the 9, 21 and 50 day averages close together lately and now rising in order, and a 3-month rise in the best fifth of all stocks.
Buy at the close of a day that dips under the rising 9 or 21 day average and closes back above it. Stop under that day's low.
Short side (stock futures only, a share cannot be held short overnight): a former leader that gaps up into a falling average and closes back under it,
and a stock far above its 9 week average that gaps up once more on heavy volume and closes weak."""
import datetime as dt
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

import luk_bt as L
import monthly as M
import riders as R
import vcp_bt as V

SINCE, SPLIT = L.SINCE, L.SPLIT
GAP, BASE_N, BASE_W, LIVE, PINCH_N, PINCH, RS, EARLY = 1.03, 100, 1.6, 60, 30, 1., .8, 40
BASE = dict(gap=True, flat=True, pinch=True, rs=True, res=False, sup=("e9", "e21"), exit="cycle", mk=None, adr=3., liq=50., raw=30., wmax=6., wadr=1., hold=120, cost=.4, risk=.5, entry="close", part=0, ext=0, trail="e9")
RUNS = {"all four filters": {}, "gap after results only": dict(res=True), "without the gap filter": dict(gap=False), "without the base filter": dict(flat=False), "without the averages filter": dict(pinch=False), "without the strength filter": dict(rs=False),
        "dip to 9-day only": dict(sup=("e9",)), "dip to 21-day only": dict(sup=("e21",)), "exit on 9-day line": dict(exit="e9"), "exit on 21-day line": dict(exit="e21"), "exit on 50-day line": dict(exit="e50"),
        "only when the market rises": dict(mk="ema"), "turnover 10 crore+": dict(liq=10.), "turnover 200 crore+": dict(liq=200.), "costs 0.6%": dict(cost=.6)}
SHORT = {"bounce short": dict(kind="bounce", liq=100., mk=False), "bounce short, weak market only": dict(kind="bounce", liq=100., mk=True), "bounce short, no gap needed": dict(kind="bounce", liq=100., mk=False, nogap=True),
         "run-up short 6x": dict(kind="para", liq=50., far=6.), "run-up short 8x": dict(kind="para", liq=50., far=8.), "run-up short 10x": dict(kind="para", liq=50., far=10.), "run-up short 6x, any volume": dict(kind="para", liq=50., far=6., vol=0.)}
G = {}


def filters(d, a, rs, res):
    """What is known at each close. gap: 1 = live year-high-volume gap, flat: the same after a flat base, res: the same and within a day of a results meeting."""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    f = {k: np.zeros(n, bool) for k in ("gap", "flat", "res", "flatres")}
    top = pd.Series(v).rolling(250, min_periods=200).max().shift(1).to_numpy()
    with np.errstate(all="ignore"):
        ev = np.flatnonzero(np.r_[False, (o[1:] >= c[:-1] * GAP) & (c[1:] >= (c[:-1] + o[1:]) / 2)] & (v > top))
    for g in ev:
        mid, w = (c[g - 1] + o[g]) / 2, c[max(0, g - BASE_N):g]
        flat = len(w) >= BASE_N and w.max() <= w.min() * BASE_W
        for t in range(g, min(n, g + LIVE + 1)):
            if c[t] < mid:
                break
            if t >= g + 2:
                f["gap"][t] = True
                f["flat"][t] |= flat
                f["res"][t] |= bool(res[g])
                f["flatres"][t] |= bool(res[g] and flat)
    E = np.vstack([a["e9"], a["e21"], a["e50"]])
    near = (E.max(0) / E.min(0) - 1) * 100 <= PINCH * a["adr"]
    up = lambda x: np.r_[False, x[1:] > x[:-1]]
    f["pinch"] = (pd.Series(near).rolling(PINCH_N).max().fillna(0).to_numpy() > 0) & up(a["e9"]) & up(a["e21"]) & up(a["e50"])
    f["rs"] = np.nan_to_num(rs) >= RS
    f["trend"] = (c > a["e50"]) & (c > a["e150"]) & (a["e9"] > a["e21"]) & (a["e21"] > a["e50"])
    return f


def picks(f, c):
    ok = f["trend"].copy()
    if c["gap"]:
        ok &= f["flatres" if c["res"] and c["flat"] else "res" if c["res"] else "flat" if c["flat"] else "gap"]
    if c["pinch"]:
        ok &= f["pinch"]
    if c["rs"]:
        ok &= f["rs"]
    return ok


def dips(a, f, mk, c):
    o, h, l, x = a["open"], a["high"], a["low"], a["close"]
    ok, hit = picks(f, c), np.zeros(len(x), bool)
    with np.errstate(all="ignore"):
        for k in c["sup"]:
            e = a[k]
            p = np.r_[np.nan, e[:-1]]
            hit |= np.r_[False, e[1:] > e[:-1]] & (l <= p) & (x > p) & (l >= p * (1 - a["adr"] / 100))
        ok &= hit & (a["adr"] >= c["adr"]) & (a["v20"] >= c["liq"]) & (a["raw"] >= c["raw"]) & ((x - l) / np.where(h > l, h - l, np.nan) >= .4)
        ok &= ~((x == h) & (x > np.r_[np.nan, x[:-1]] * 1.047))
    if c["mk"]:
        ok &= mk[c["mk"]]
    ok[:260] = False
    return np.flatnonzero(ok)


def ride_short(a, t, st, goal, hold):
    """Sold at the close of row t. Stop first, then the goal (a price per row), then time. Locked at the upper circuit: nobody sells."""
    o, h, l, x, n, e = a["open"], a["high"], a["low"], a["close"], len(a["close"]), a["close"][t]
    for k in range(t + 1, n):
        if h[k] == l[k] and x[k] > x[k - 1] * 1.018:
            continue
        if h[k] >= st:
            return k, max(o[k], st), "stop"
        if l[k] <= goal[k]:
            return k, min(o[k], goal[k]), "goal"
        if k - t >= hold:
            return k, x[k], "time"
    return n - 1, x[-1], "open"


def shorts(a, d, mk, c):
    o, h, l, x, v = a["open"], a["high"], a["low"], a["close"], d["volume"].to_numpy(float)
    pv = np.r_[np.nan, x[:-1]]
    prev = lambda z: np.r_[np.nan, z[:-1]]
    with np.errstate(all="ignore"):
        ok = (prev(a["v20"]) >= c["liq"]) & (a["raw"] >= 50) & (x < o) & (h > l)
        if c["kind"] == "bounce":
            hi, lo = pd.Series(x).rolling(120).max().to_numpy(), pd.Series(x).rolling(250).min().to_numpy()
            ok &= (prev(hi) >= prev(lo) * 1.6) & (pv <= prev(hi) * .85) & (pv < prev(a["e50"])) & (prev(a["e9"]) < prev(a["e21"]))
            hit = np.zeros(len(x), bool)
            for k in ("e9", "e21", "e50"):
                e, q = prev(a[k]), prev(prev(a[k]))
                hit |= (e < q) & (pv < e) & (h >= e) & (x < e)
            ok &= hit
            if not c.get("nogap"):
                ok &= o >= pv * 1.005
            if c["mk"]:
                ok &= ~mk["ema"]
            goal = np.full(len(x), np.nan)
        else:
            far = (x / a["e45"] - 1) * 100 / a["adr"]
            av = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
            ok &= (prev(far) >= c["far"]) & (o >= pv * 1.01) & (np.fmax(prev(v / av), v / av) >= c.get("vol", 2.))
            goal = prev(a["e21"])
    ok[:260] = False
    for t in np.flatnonzero(ok):
        yield t, max(h[t], x[t] * 1.01), (np.full(len(x), l[t - 20:t].min()) if c["kind"] == "bounce" else goal)


def work(s):
    d = V.frame(G["W"], s)
    if len(d) < 300:
        return {}
    a, day = L.prep(d), [str(t.date()) for t in d.index]
    a["e45"] = L.ema(a["close"], 45)
    at = G["ix"].get_indexer(d.index)
    mk = {k: v[at] for k, v in G["mk"].items()}
    rs, rset = G["rs"][s].to_numpy()[at], G["res"].get(s, set())
    f = filters(d, a, rs, np.array([i in rset or i - 1 in rset for i in at]))
    age = G["age"][at]
    dead, s0, res = len(G["ix"]) - 1 - at[-1] >= 15, d.index.searchsorted(pd.Timestamp(SINCE)), {}
    for name, ch in RUNS.items():
        c, free, out = dict(BASE, **ch), -1, []
        for t in dips(a, f, mk, c):
            if t < s0 or t <= free:
                continue
            q = dict(c)
            if c["exit"] == "cycle":                                   # early in a market rise be patient, later sell into strength
                q.update(dict(trail="e21") if 0 < age[t] <= EARLY else dict(trail="e9", part=3, ext=3))
            else:
                q["trail"] = c["exit"]
            r = L.ride(a, t, q)
            if not r:
                continue
            j, e, st, legs, why = r
            if why == "open" and dead:
                why, legs = "gone", legs[:-1] + [(legs[-1][0], legs[-1][1] * .8, legs[-1][2])]
            free = legs[-1][0]
            g = sum(px * w for _, px, w in legs) / e
            out.append(dict(s=s, d=day[j], x=day[legs[-1][0]], e=float(e), st=float(st), w=float((e - st) / e * 100), pct=float((g - 1) * 100 - c["cost"]), why=why, days=int(free - j + 1), run=float(a["r3"][t]), early=bool(0 < age[t] <= EARLY),
                            legs=[(day[k], float(px), float(w)) for k, px, w in legs], v=float(a["v20"][t])))
        res[name] = out
    for name, c in SHORT.items():
        free, out = -1, []
        for t, st, goal in shorts(a, d, mk, c):
            e = a["close"][t]
            w = (st / e - 1) * 100
            if t < s0 or t <= free or w > min(8., 1.5 * a["adr"][t]):
                continue
            k, px, why = ride_short(a, t, st, goal, 15)
            free = k
            out.append(dict(s=s, d=day[t], x=day[k], e=float(e), st=float(st), w=float(w), pct=float((1 - px / e) * 100 - .25), why=why, days=int(k - t), run=0.))
        res[name] = out
    return res


def tstat(T):
    """How far the average is from zero, counting each month once (trades of one month move together)."""
    if len(T) < 10:
        return None
    m = pd.Series([x["pct"] for x in T]).groupby([x["d"][:7] for x in T]).mean()
    return round(float(m.mean() / m.std() * len(m) ** .5), 2) if len(m) > 5 and m.std() else None


def study(W, funds, meet, procs=None):
    ix = W["c"].index
    m = (1 + W["mkt"]).cumprod().to_numpy()
    up, age = L.ema(m, 9) > L.ema(m, 21), np.zeros(len(ix), int)
    for t in range(1, len(ix)):
        age[t] = age[t - 1] + 1 if up[t] else 0
    r3 = W["cf"].pct_change(63, fill_method=None).where(W["el"])
    G.update(W=W, ix=ix, mk=dict(ema=up), age=age, rs=r3.rank(axis=1, pct=True), res=meet)
    names = [s for s in W["c"].columns if s not in funds and not M.FUND.search(s) and W["c"][s].notna().sum() >= 300]
    with mp.get_context("fork").Pool(procs) as pool:
        got = pool.map(work, names, chunksize=8)
    out = dict(generated=dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST"), since=SINCE, until=str(ix[-1].date()), stocks=len(names), meetings=sum(map(len, meet.values())), runs={}, short={})
    i0 = ix.searchsorted(pd.Timestamp(SINCE))
    out["market"] = R.curve([dict(d=str(ix[t].date()), eq=float(m[t] / m[i0 - 1] * L.CAP)) for t in range(i0, len(ix))], L.CAP)
    for name in list(RUNS) + list(SHORT):
        T = sorted((x for r in got for x in r.get(name, [])), key=lambda x: x["d"])
        z = dict(all=L.summ(T), t=tstat(T), first=L.summ([x for x in T if x["d"] < SPLIT]), second=L.summ([x for x in T if x["d"] >= SPLIT]))
        if name in RUNS:
            z["early"], z["late"] = L.summ([x for x in T if x["early"]]), L.summ([x for x in T if not x["early"]])
            if T:
                z["account"], eq = L.account(T, W, dict(BASE, **RUNS[name]))
            if name == "all four filters":
                out["curve"] = [[e["d"], round(e["eq"])] for e in eq[::5]] if T else []
        out["runs" if name in RUNS else "short"][name] = z
        if name in ("all four filters", "without the base filter", "bounce short", "run-up short 6x"):
            out.setdefault("trades", {})[name] = [[x["s"], x["d"], round(x["e"], 2), round(x["st"], 2), x["x"], x["why"], round(x["pct"], 2), x["days"]] for x in T]
        print(name, json.dumps(z, default=float), flush=True)
    return out


def results(W, first, last, ren):
    rows, a, bad = [], first, 0
    while a <= last:
        b = min(a + dt.timedelta(days=6), last)
        try:
            rows += R.api("corporate-board-meetings?index=equities", "corporate-filings-board-meetings", a, b)
        except Exception as e:
            bad += 1
            print("no meetings list from", a, type(e).__name__, flush=True)
        a = b + dt.timedelta(days=1)
        time.sleep(.25)
    out, cols = {}, W["c"].columns
    for t, j in R.meetings(rows, ren, W):
        out.setdefault(cols[j], set()).add(t)
    print("meetings", sum(map(len, out.values())), "lists missing", bad, flush=True)
    return out


if __name__ == "__main__":
    now, t0 = dt.datetime.now(R.IST), time.time()
    first, last = dt.date(2010, 6, 1), now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1)
    W, funds = V.load(first, last)
    print("loaded", round(time.time() - t0), "s", flush=True)
    ren = R.renames((R.grab(R.A + "content/equities/symbolchange.csv") or b"").decode("latin1"))
    (R.OUT / "luk2_bt.json").write_text(json.dumps(study(W, funds, results(W, first, last, ren)), separators=(",", ":"), default=float))
