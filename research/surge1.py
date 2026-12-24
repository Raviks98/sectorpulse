"""Unusual volume in a ONE-minute candle: does joining it pay when we are faster? Written before looking. Real Angel One 1-minute candles, read-only, 22 Dec 2025 to 24 Dec 2026 (first 20 sessions only set the average).
Stocks drawn at random (seed 12) from those that traded 2 crore+ a day in July to November 2025.
Spike = volume of the minute / average volume per minute of the previous 20 sessions. Buying = closes above its open, in its top 30%, 0.3%+ above the last minute, worth 10 lakh+. First one of a stock on a day.
Entry A = open of the next minute (instant). Entry B = one minute later (alert, open the app, order). Costs 0.2% same day, 0.4% overnight.
Looks fixed now: all; after 9:30; 20 crore+ stocks; early (stock less than 3% above yesterday's close at entry). Halves: to June 2026, from July 2026. Pass mark: profit factor 1.3+ in both halves, 60+ trades each."""
import json, pathlib, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "backend"))
EX = ["1m", "3m", "5m", "10m", "30m", "60m", "15:15", "next open", "1 day", "3 days", "SL/target"]
X = (5, 10, 20, 50, 100, 200)
STORE = pathlib.Path("/tmp/m5/min1")


def fetch(D):
    import angel_data as A, reclaim_data as RD
    st = json.loads((ROOT / "stage.json").read_text()); v = D["val"]; m = v[(v.index >= "2025-07-01") & (v.index <= "2025-11-30")].median(); uni = RD.load_universe()
    S = sorted(s for s in m[m >= 2].index if s in uni); random.Random(12).shuffle(S); S = S[:int(st.get("stocks", 300))]; print("pool", int((m >= 2).sum()), "asked", len(S), flush=True)
    api, t0, lock, nxt, bad = A.login(), time.time(), threading.Lock(), [0.], [0]; cut = pd.date_range("2025-12-22", "2026-12-24", freq="28D"); STORE.mkdir(parents=True, exist_ok=True); end = 60 * float(st.get("minutes", 55))

    def ask(s, a):
        b = min(a + pd.Timedelta(days=27), pd.Timestamp("2026-12-24"))
        for w in (0, 2, 5, 10):
            time.sleep(w)
            with lock:
                d = nxt[0] - time.time(); nxt[0] = max(time.time(), nxt[0]) + .45
            if d > 0: time.sleep(d)
            try:
                r = api.getCandleData(dict(exchange="NSE", symboltoken=uni[s], interval="ONE_MINUTE", fromdate=f"{a.date()} 09:15", todate=f"{b.date()} 15:30"))
                if r and r.get("status") and r.get("data") is not None: return r["data"]
            except Exception: pass
        bad[0] += 1; return None

    def one(s):
        if time.time() - t0 > end: return None
        R = {}; miss = 0
        for a in cut:
            z = ask(s, a); miss += z is None
            for x in z or []: R[x[0][:16]] = x[1:6]
        if len(R) < 5000 or miss > 2: return None
        q = pd.DataFrame.from_dict(R, orient="index", columns=list("ohlcv")).astype("float32").sort_index(); q.index = pd.to_datetime(q.index.str.replace("T", " ")); q.to_parquet(STORE / f"{s}.parquet"); return s
    with ThreadPoolExecutor(4) as P:
        for n, s in enumerate(P.map(one, S)):
            if n % 20 == 19: print(n + 1, "stocks", bad[0], "failed", round(time.time() - t0), "s", flush=True)
            if s: yield s, pd.read_parquet(STORE / f"{s}.parquet").astype(float)


def events(s, q):
    mi = q.index.hour * 60 + q.index.minute; q = q[(mi >= 555) & (mi < 930)]; G = {k: g for k, g in q.groupby(q.index.normalize())}; days = sorted(G); out = []
    vol = np.array([G[x].v.sum() / 375 for x in days]); cl = np.array([G[x].c.iloc[-1] for x in days]); op = np.array([G[x].o.iloc[0] for x in days]); jump = np.r_[0, np.abs(op[1:] / cl[:-1] - 1)]
    for i in range(20, len(days)):
        if jump[i - 19:i + 1].max() > .22: continue
        base = vol[i - 20:i].mean(); g = G[days[i]]
        if base <= 0 or len(g) < 60: continue
        o, h, l, c, v = (g[k].values for k in "ohlcv"); t = (g.index.hour * 60 + g.index.minute).values; pc = np.r_[cl[i - 1], c[:-1]]; x = v / base; pos = np.where(h > l, (c - l) / np.where(h > l, h - l, 1), 1.); mv = c / pc - 1; val = v * c / 1e7
        up = (c > o) & (pos >= .7) & (mv >= .003) & (val >= .1); last = np.searchsorted(t, 915)
        if last >= len(t): last = len(t) - 1
        for th in X:
            k = np.nonzero(up & (x >= th))[0]; k = k[k < last - 3]
            if not len(k): continue
            k = k[0]
            for en, e in (("A", k + 1), ("B", k + 2)):
                lock = bool((h[e:e + 3] == l[e:e + 3]).all()); p = o[e]; at = lambda n: o[min(np.searchsorted(t, t[e] + n), last)]; r = lambda z, w: (z / p - 1) * 100 - w
                sl = l[k]; z = np.nan
                if 1 - sl / p > .002:
                    tg = p + 2 * (p - sl); z = o[last]
                    for j in range(e, last):
                        if l[j] <= sl: z = min(sl, o[j]); break
                        if h[j] >= tg: z = max(tg, o[j]); break
                    z = r(z, .2)
                fut = lambda a: r(cl[i + a], .4) if i + a < len(days) and jump[i + 1:i + a + 1].max() < .22 else np.nan
                out.append((s, days[i], int(t[k]), th, en, round(float(x[k]), 1), lock, round(float((p / cl[i - 1] - 1) * 100), 2), round(float((p / c[k] - 1) * 100), 2), round(float(base * 375 * cl[i - 1] / 1e7), 1)) + tuple(r(at(n), .2) for n in (1, 3, 5, 10, 30, 60)) + (r(o[last], .2), r(op[i + 1], .4) if i + 1 < len(days) and jump[i + 1] < .22 else np.nan, fut(1), fut(3), z))
    return out


def st(r):
    r = r.dropna()
    if len(r) < 10: return dict(n=len(r))
    l = -r[r <= 0].sum(); return dict(n=len(r), win=round(float((r > 0).mean() * 100), 1), avg=round(float(r.mean()), 2), pf=round(float(r[r > 0].sum() / l), 2) if l else None)


def run(D, src=None):
    E, n, bars = [], 0, 0
    for s, q in (src or fetch(D)):
        E += events(s, q); n += 1; bars += len(q)
    T = pd.DataFrame(E, columns=["s", "d", "t", "x", "en", "ratio", "lock", "moved", "slip", "turn"] + EX); H = T.d < "2026-07-01"; R = dict(stocks=n, candles=bars, first=str(T.d.min())[:10], tests={})
    for th in X:
        for en in "AB":
            A = T[(T.x == th) & (T.en == en)]; B = A[~A["lock"]]; o = dict(events=len(A), locked=int(A["lock"].sum()), per_day=round(len(A) / max(1, A.d.nunique()), 1), moved=round(float(A.moved.median()), 2) if len(A) else None, slip=round(float(A.slip.mean()), 2) if len(A) else None)
            for lab, w in (("all", B), ("after 9:30", B[B.t >= 570]), ("20cr+", B[B.turn >= 20]), ("early", B[B.moved < 3]), ("early 20cr+", B[(B.moved < 3) & (B.turn >= 20)])):
                o[lab] = {e: dict(first=st(w[e][H]), second=st(w[e][~H]), every=st(w[e])) for e in EX}
            o["sell instead"] = {lab: {e: dict(first=st(-w[e][H] - .4), second=st(-w[e][~H] - .4), every=st(-w[e] - .4)) for e in ("5m", "30m", "15:15")} for lab, w in (("all", B), ("20cr+", B[B.turn >= 20]))}
            R["tests"][f"{th}x {en}"] = o
    return R
