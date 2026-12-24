"""Gold and silver futures, SELL side only. Written before looking. Same prices, costs, periods and pass marks as gold_lab.py and gold_two.py; a seller receives the carry.
Note: the two time-of-day rules (H1, H2) come from the 2009-17 hour table already seen, so only 2018-22 counts for them. 2023-26 stays closed."""
import sys, time, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import gold_data as G, gold_lab as A, gold_two as B
CFG = json.loads((pathlib.Path(__file__).resolve().parent / "stage.json").read_text())


def intraday(s, T, y):
    c, cost, R = T.c, A.COST[s], {}; nights = pd.Series(T.index, T.index).diff().dt.days.shift(-1); nx = T.p900.shift(-1) / c - 1
    up = (c - c.shift()) / T.atr.shift(); pos = (c - T.l) / (T.h - T.l); dn = c < c.rolling(50).mean(); S = lambda k: (-nx - cost + A.CARRY * nights)[k]
    R["N1 sell every night 23:15 to 9:00"] = S(up.notna()); R["N2 sell the night when below 50-day average"] = S(dn); R["N3 sell the night after a strong day"] = S((up >= .4) & (pos >= .85))
    R["N4 sell the night after a weak day"] = S((up <= -.4) & (pos <= .15)); R["N5 weak day and below average"] = S((up <= -.4) & (pos <= .15) & dn)
    d = -(T.p2315 / T.p900 - 1) - cost; g = (T.p900 - c.shift()) / T.atr.shift(); pdn = dn.shift(1, fill_value=False)
    R["D1 sell the day when below 50-day average"] = d[pdn]; R["D2 sell the day after a gap up at 9:00"] = d[g > .2]; R["D3 sell the day after a gap down at 9:00"] = d[g < -.2]
    R["D4 sell the day after a strong day"] = d[((up >= .4) & (pos >= .85)).shift(1, fill_value=False)]; R["D5 sell the day after a weak day"] = d[((up <= -.4) & (pos <= .15)).shift(1, fill_value=False)]
    R["H1 sell 12:00 to 17:30"] = -(T.p1730 / T.p1200 - 1) - cost; R["H2 sell 19:00 to 21:30"] = -(T.p2130 / T.p1900 - 1) - cost
    mv = (T.p1830 - c.shift()) / T.atr.shift(); e = -(T.p2315 / T.p1830 - 1) - cost; R["E1 fallen by 18:30, sell to 23:15"] = e[mv < -.5]; R["E2 risen by 18:30, sell to 23:15"] = e[mv > .5]
    H = {k: {} for k in ("B1 falls under the 9:00-17:30 range in US hours", "B2 same, below 50-day average", "B3 false rise: above the range, then back inside")}
    for dd, z in y.groupby("d"):
        if dd not in T.index: continue
        q = T.loc[dd]; hm = z.index.hour * 100 + z.index.minute; w = z[(hm >= 1730) & (hm < 2315)]; hi, lo = q.ah, q.al; mid = (hi + lo) / 2
        if not hi > lo or not np.isfinite(q.atr): continue
        V = w[["o", "h", "l", "c"]].values; K = [t.hour * 100 + t.minute for t in w.index]
        def walk(i, e, stop, first):                                    # i: bar of entry; stop above; out at 23:15
            for j in range(i, len(V)):
                if j == i and first:
                    if V[j][3] > stop: return -(stop / e - 1) - cost
                    continue
                if V[j][1] >= stop: return -(max(V[j][0], stop) / e - 1) - cost
            return -(q.p2315 / e - 1) - cost
        for i, b in enumerate(V):
            if K[i] >= 2130: break
            if b[2] < lo:
                r = walk(i, min(b[0], lo), mid, True); H["B1 falls under the 9:00-17:30 range in US hours"][dd] = r
                if bool(pdn.get(dd, False)): H["B2 same, below 50-day average"][dd] = r
                break
        top, seen = hi, False
        for i, b in enumerate(V[:-1]):
            if K[i] >= 2130: break
            if b[1] > hi: seen = True; top = max(top, b[1])
            if seen and b[3] < hi:
                H["B3 false rise: above the range, then back inside"][dd] = walk(i + 1, V[i + 1][0], top, False); break
    R.update({k: pd.Series(v, dtype=float) for k, v in H.items()}); return R


def daily(s, M, X, Ret):
    m, r = M[s], Ret[s]; a = lambda k: m.rolling(k).mean(); size = (.15 / (r.rolling(40).std() * 252 ** .5)).clip(upper=1); dn, R, h = m < a(200), {}, B.hold
    R["0 simply stay sold"] = size * 0 + 1; R["T1 20-day low, out at 10-day high"] = h(m <= m.rolling(20).min(), m >= m.rolling(10).max()) * size; R["T2 55-day low, out at 20-day high"] = h(m <= m.rolling(55).min(), m >= m.rolling(20).max()) * size
    R["T3 below 200-day average"] = dn * size; R["T4 below 50-day, 50 below 200-day average"] = ((m < a(50)) & (a(50) < a(200))) * size; R["T5 lower than 3 months ago"] = (m < m.shift(63)) * size
    R["T6 1, 3, 6, 12-month direction, sell part"] = (-sum(np.sign(m / m.shift(k) - 1) for k in (21, 63, 126, 252)) / 4).clip(lower=0) * size
    rs = B.rsi(m, 2); R["P1 jump in a downtrend: RSI(2) over 90, out under 5-day average"] = h((rs > 90) & dn, m < a(5), 10); R["P2 10-day high in a downtrend, out under 10-day average"] = h((m >= m.rolling(10).max()) & dn, m < a(10), 15)
    R["P3 three rising days in a downtrend, out on first down day"] = h((m > m.shift()) & (m.shift() > m.shift(2)) & (m.shift(2) > m.shift(3)) & dn, m < m.shift(), 10)
    R["X1 overheated: 15% over 200-day average, then under 20-day average, out at 200-day or 60 days"] = h(((m / a(200) - 1).rolling(20).max() > .15) & (m < a(20)) & (m.shift() >= a(20).shift()), m <= a(200), 60) * size
    R["C1 strong dollar and below 100-day average"] = ((m < a(100)) & (X.dxy > X.dxy.rolling(100).mean())) * size; R["C2 rising US rates and below 100-day average"] = ((m < a(100)) & (X.tnx > X.tnx.rolling(100).mean())) * size
    rt = M["gold"] / M["silver"]; R["F1 silver weaker than gold, and below 100-day average"] = ((rt > rt.rolling(100).mean()) & (m < a(100))) * size
    return R


def run(D):
    import yfinance as yf
    out = dict(daily={}, intraday={}, data={}); stop = time.time() + 60 * CFG.get("fetch", 0)
    get = lambda q: (lambda x: x.set_axis(pd.DatetimeIndex(x.index).tz_localize(None)))(yf.download(q, start="2000-08-01", end="2026-12-24", progress=False, auto_adjust=False)["Close"].squeeze().dropna())
    X = {k: get(v) for k, v in dict(gold="GC=F", silver="SI=F", inr="INR=X", dxy="DX-Y.NYB", tnx="^TNX").items()}; ix = X["gold"].index.intersection(X["silver"].index); X = pd.DataFrame({k: v.reindex(ix, method="ffill") for k, v in X.items()})
    X["inr"] = X.inr.where((X.inr / X.inr.rolling(11, min_periods=3).median() - 1).abs() < .05).ffill().bfill(); days = pd.Series(ix, ix).diff().dt.days.fillna(1); M, Ret = {}, {}
    for s in ("gold", "silver"):
        M[s] = X[s] * X.inr; g = M[s].pct_change(); Ret[s] = g.where(g.abs() < .25, 0).fillna(0) - .065 / 365 * days
    for s in M: out["daily"][s] = {k: dict(B.show(-v.astype(float), Ret[s], B.COST[s]), twice_cost={n: z["sharpe"] for n, z in B.show(-v.astype(float), Ret[s], B.COST[s], 2).items()}) for k, v in daily(s, M, X, Ret).items()}
    for s in A.COST:
        x, i = G.fetch(s, "2026-12-23", stop); out["data"][s] = dict(i, bars=len(x), last=str(x.index[-1])); T, y = A.table(x); out["intraday"][s] = {k: A.stats(v) for k, v in intraday(s, T, y).items()}
    return out
