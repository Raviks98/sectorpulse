"""Unusual volume in a 5-minute candle: does joining it pay? Written before looking. Real Angel One 5-minute candles, read-only, 2024 to Dec 2026.
300 stocks drawn at random (seed 11) from those that traded 2 crore+ a day in the second half of 2023, so later winners are not favoured.
Spike = volume of the candle / average 5-minute volume of the previous 20 sessions. Buying = candle closes above its open, in its top 30%, and 0.5%+ above the last candle. Selling = the mirror.
Only the first spike of a stock on a day. Spike candle worth 25 lakh+. Entry = open of the NEXT candle. No entry when the next candle does not move at all (locked at the limit).
Costs: same day 0.2%, overnight 0.4%. Exits: 5, 15, 30, 60 minutes, 15:15, next day's open, close after 1, 3, 5 days, and SL at the spike candle's other end with a target of twice the risk, out at 15:15.
First half = 2024 to June 2025, second half = July 2025 on. Pass mark: profit factor 1.3+ in both halves with 60+ trades each."""
import json, pathlib, random, sys, time
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "backend"))
EX = ["5m", "15m", "30m", "60m", "15:15", "next open", "1 day", "3 days", "5 days", "SL/target"]
X = (5, 10, 20, 50, 100)


def fetch(D):
    import angel_data as A, reclaim_data as RD
    st = json.loads((ROOT / "stage.json").read_text()); v = D["val"]; m = v[(v.index >= "2023-07-01") & (v.index <= "2023-12-31")].median(); uni = RD.load_universe()
    S = sorted(s for s in m[m >= 2].index if s in uni); random.Random(11).shuffle(S); S = S[:int(st.get("stocks", 300))]
    api, pc, t0 = A.login(), RD.Pacer(base=.36, top=1.5), time.time(); cut = pd.date_range("2023-11-20", "2026-12-24", freq="95D"); bad = 0
    for n, s in enumerate(S):
        if time.time() - t0 > 60 * float(st.get("minutes", 65)): break
        R = {}
        for a in cut:
            b = min(a + pd.Timedelta(days=94), pd.Timestamp("2026-12-24"))
            try:
                for x in RD.candles5(api, uni[s], f"{a.date()} 09:15", f"{b.date()} 15:30", pc, waits=(0, 2, 5)): R[x[0][:16]] = x[1:6]
            except Exception: bad += 1
        if len(R) > 3000:
            q = pd.DataFrame.from_dict(R, orient="index", columns=list("ohlcv")).astype(float).sort_index(); q.index = pd.to_datetime(q.index.str.replace("T", " ")); yield s, q
        if n % 20 == 19: print(n + 1, "stocks", bad, "failed", round(time.time() - t0), "s", flush=True)


def events(s, q):
    q = q[(q.index.strftime("%H:%M") >= "09:15") & (q.index.strftime("%H:%M") <= "15:25")]; d = q.index.normalize(); G = {k: g for k, g in q.groupby(d)}; days = sorted(G); out = []
    vol = np.array([G[x].v.sum() / 75 for x in days]); cl = np.array([G[x].c.iloc[-1] for x in days]); op = np.array([G[x].o.iloc[0] for x in days]); jump = np.r_[0, np.abs(op[1:] / cl[:-1] - 1)]
    for i in range(20, len(days)):
        if days[i] < pd.Timestamp("2024-01-01") or jump[i - 19:i + 1].max() > .22: continue
        base = vol[i - 20:i].mean(); g = G[days[i]]
        if base <= 0 or len(g) < 30: continue
        o, h, l, c, v = (g[k].values for k in "ohlcv"); hm = g.index.strftime("%H:%M"); pc = np.r_[cl[i - 1], c[:-1]]; x = v / base; pos = np.where(h > l, (c - l) / np.where(h > l, h - l, 1), .5); mv = c / pc - 1; val = v * c / 1e7
        up = (c > o) & (pos >= .7) & (mv >= .005) & (val >= .25); dn = (c < o) & (pos <= .3) & (mv <= -.005) & (val >= .25); last = max(k for k, z in enumerate(hm) if z <= "15:15")
        for side, m in ((1, up), (-1, dn)):
            for t in X:
                k = np.nonzero(m & (x >= t))[0]; k = k[k < last - 1]
                if not len(k): continue
                k = k[0]; e = k + 1; lock = h[e] == l[e]; p = o[e]; r = lambda z, cost: side * (z / p - 1) * 100 - cost; f = lambda j: r(o[min(e + j, last)], .2); fut = lambda a, w: r(w[i + a], .4) if i + a < len(days) and jump[i + 1:i + a + 1].max(initial=0) < .22 else np.nan
                sl = l[k] if side > 0 else h[k]; risk = side * (p - sl); z = np.nan
                if risk / p > .002:
                    tg = p + side * 2 * risk; z = o[last]
                    for j in range(e, last):
                        if (l[j] <= sl if side > 0 else h[j] >= sl): z = min(sl, o[j]) if side > 0 else max(sl, o[j]); break
                        if (h[j] >= tg if side > 0 else l[j] <= tg): z = tg; break
                    z = r(z, .2)
                out.append((s, days[i], hm[k], side, t, round(float(x[k]), 1), bool(lock), round(float(side * (p / cl[i - 1] - 1) * 100), 2), round(float(vol[i - 20:i].mean() * 75 * cl[i - 1] / 1e7), 1), f(1), f(3), f(6), f(12), r(o[last], .2), r(op[i + 1], .4) if i + 1 < len(days) and jump[i + 1] < .22 else np.nan, fut(1, cl), fut(3, cl), fut(5, cl), z))
    return out


def st(r):
    r = r.dropna()
    if len(r) < 10: return dict(n=len(r))
    l = -r[r <= 0].sum(); return dict(n=len(r), win=round(float((r > 0).mean() * 100), 1), avg=round(float(r.mean()), 2), med=round(float(r.median()), 2), pf=round(float(r[r > 0].sum() / l), 2) if l else None)


def run(D, src=None):
    E, n, bars = [], 0, 0
    for s, q in (src or fetch(D)): E += events(s, q); n += 1; bars += len(q)
    T = pd.DataFrame(E, columns=["s", "d", "hm", "side", "x", "ratio", "lock", "moved", "turn"] + EX); H = T.d < "2025-07-01"; R = dict(stocks=n, candles=bars, tests={})
    for side, nm in ((1, "buy the buying spike"), (-1, "sell the selling spike")):
        for t in X:
            A = T[(T.side == side) & (T.x == t)]; B = A[~A["lock"]]; o = dict(events=len(A), locked=int(A["lock"].sum()), moved=round(float(A.moved.median()), 2) if len(A) else None)
            for lab, w in (("all", B), ("after 9:30", B[B.hm >= "09:30"]), ("bigger stocks 20cr+", B[B.turn >= 20])):
                o[lab] = {e: dict(first=st(w[e][H]), second=st(w[e][~H]), every=st(w[e])) for e in EX}
            o["opposite side, all"] = {e: st(-B[e] - (.4 if e in EX[:5] + ["SL/target"] else .8)) for e in EX if e != "SL/target"}
            R["tests"][f"{nm} | {t}x"] = o
    R["biggest"] = [[a, str(b.date()), c, e, f, None if pd.isna(g) else round(g, 2)] for a, b, c, e, f, g in T[(T.side == 1) & (T.x == 100)].sort_values("ratio", ascending=False).head(12)[["s", "d", "hm", "ratio", "moved", "15:15"]].values.tolist()]
    return R
