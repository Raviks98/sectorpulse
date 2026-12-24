"""Gold and silver futures, second set: daily prices since 2001 in rupees (COMEX future x USDINR, long pays the Indian carry, short receives it).
Written before looking. Choose: 2002-2014, confirm: 2015-2022, 2023-26 stays closed. Position decided at the close, held from the next close (one full day of delay, so no look-ahead).
Pass marks: in BOTH periods a yearly Sharpe of 0.5 or more after cost and carry, and more than simply holding the metal; the same rule must also be above 0 on the other metal; twice the cost must not break it."""
import numpy as np, pandas as pd
COST = dict(gold=.0004, silver=.0007)                                  # per side
P = (("2002-14", "2002", "2014"), ("2015-22", "2015", "2022"))


def show(pos, r, cost, k=1):
    """pos: wanted position -1..1 at each close; r: next-day futures return belongs to the day after"""
    w = pos.shift(2).fillna(0); x = w * r - w.diff().abs().fillna(0) * cost * k; o = {}
    for n, a, b in P:
        z, q = x[a:b], w[a:b]; c = z.cumsum(); y = z.groupby(z.index.year).sum()
        o[n] = dict(yr=round(z.mean() * 252 * 100, 1), vol=round(z.std() * 252 ** .5 * 100, 1), sharpe=round(z.mean() / z.std() * 252 ** .5, 2) if z.std() else 0, dd=round(float((c.cummax().clip(lower=0) - c).max()) * 100, 1),
                    good_years=f"{int((y > 0).sum())}/{len(y)}", in_market=round(float(q.abs().mean()) * 100), changes=round(float(q.diff().abs().sum()) / len(y), 1))
    return o


def hold(ent, ex, most=999):
    e, x, o, st, n = ent.values, ex.values, np.zeros(len(ent)), 0, 0
    for i in range(len(o)):
        if st: n += 1; st = 0 if x[i] or n >= most else 1
        elif e[i]: st, n = 1, 0
        o[i] = st
    return pd.Series(o, ent.index)


def rsi(c, n):
    d = c.diff(); u, v = d.clip(lower=0).ewm(alpha=1 / n).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n).mean(); return 100 - 100 / (1 + u / v)


def run(D):
    import yfinance as yf
    get = lambda s: (lambda x: x.set_axis(pd.DatetimeIndex(x.index).tz_localize(None)))(yf.download(s, start="2000-08-01", end="2026-12-24", progress=False, auto_adjust=False)["Close"].squeeze().dropna())
    X = {k: get(s) for k, s in dict(gold="GC=F", silver="SI=F", inr="INR=X", dxy="DX-Y.NYB", tnx="^TNX").items()}; out = dict(data={k: [len(v), str(v.index[0].date()), str(v.index[-1].date()), round(float(v.iloc[-1]), 2)] for k, v in X.items()}, rules={})
    ix = X["gold"].index.intersection(X["silver"].index); A = pd.DataFrame({k: v.reindex(ix, method="ffill") for k, v in X.items()})
    A["inr"] = A.inr.where((A.inr / A.inr.rolling(11, min_periods=3).median() - 1).abs() < .05).ffill().bfill(); days = pd.Series(ix, ix).diff().dt.days.fillna(1); M, Ret = {}, {}
    for s in ("gold", "silver"):
        m = A[s] * A.inr; g = m.pct_change(); g = g.where(g.abs() < .25, 0).fillna(0); Ret[s] = g - .065 / 365 * days; M[s] = m
    for s in ("gold", "silver"):
        m, r, a = M[s], Ret[s], (lambda k: M[s].rolling(k).mean()); R = {}; vol = r.rolling(40).std() * 252 ** .5; size = (.15 / vol).clip(upper=1); q = 1 / np.sqrt(1)
        R["0 simply hold"] = pd.Series(1., m.index); R["0 hold, smaller size when wild"] = size
        up = m > a(200)
        R["A1 dip in uptrend: RSI(2) under 10, out above 5-day average"] = hold((rsi(m, 2) < 10) & up, m > a(5), 10)
        R["A2 dip in uptrend: RSI(2) under 25, out above 5-day average"] = hold((rsi(m, 2) < 25) & up, m > a(5), 10)
        R["A3 lowest close of 10 days in uptrend, out at a 10-day average"] = hold((m <= m.rolling(10).min()) & up, m > a(10), 15)
        tr = sum(np.sign(m / m.shift(k) - 1) for k in (21, 63, 126, 252)) / 4
        R["B1 blend of 1, 3, 6, 12-month direction, both sides, sized"] = tr * size; R["B2 same, buy side only"] = tr.clip(lower=0) * size
        R["B3 above 200-day average, buy side, sized"] = up * size; R["B4 100-day high to 50-day low, buy side, sized"] = hold(m >= m.rolling(100).max(), m <= m.rolling(50).min()) * size
        wd = A.dxy < A.dxy.rolling(100).mean(); ty = A.tnx < A.tnx.rolling(100).mean()
        R["C1 weak dollar and metal above 100-day average"] = ((m > a(100)) & wd) * size; R["C2 falling US rates and metal above 100-day average"] = ((m > a(100)) & ty) * size
        R["C3 weak dollar, falling rates, uptrend: one third each"] = (wd * 1. + ty * 1. + (m > a(100)) * 1.) / 3 * size
        R["C4 C3 with selling when at most one is good"] = ((wd * 1. + ty * 1. + (m > a(100)) * 1.) - 1.5) / 1.5 * size
        w = pd.Series(m.index.weekday, m.index); R["E1 hold only Thursday close to Friday close"] = (w == 2) * 1.                 # shift(2) below: decided Wednesday, held on Friday's return
        rt = M["gold"] / M["silver"]; R["F1 ratio falling (silver leading) and gold above 100-day average"] = ((rt < rt.rolling(100).mean()) & (M["gold"] > M["gold"].rolling(100).mean())) * size
        sq = (m.rolling(20).std() / a(20)); R["G1 quiet market then a 20-day high, out at 10-day low"] = hold((sq.shift() < sq.shift().rolling(250).quantile(.3)) & (m >= m.rolling(20).max()), m <= m.rolling(10).min()) * size
        out["rules"][s] = {k: dict(show(v.astype(float), r, COST[s]), twice_cost={n: x["sharpe"] for n, x in show(v.astype(float), r, COST[s], 2).items()}) for k, v in R.items()}
    return out
