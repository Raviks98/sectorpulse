"""Gold and silver futures: rules written down before looking at any result. 2009-17 to choose, 2018-22 to confirm, 2023-26 stays closed (only counted).
Prices: international price x USDINR, which is what MCX follows. A long future also pays the carry (6.5% a year), a short one receives it.
Times are IST. MCX 9:00 to 23:30, so the last trade is taken at 23:15. Costs per round trip: gold 0.06%, silver 0.10% (Zerodha charges plus slippage)."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import gold_data as G
COST = dict(XAUUSD=.0006, XAGUSD=.0010); CARRY = .065 / 365
SPLIT = (("2009-17", 2009, 2017), ("2018-22", 2018, 2022))


def stats(r, yr=True):
    """r: Series of net returns per trade, index = entry day"""
    o = {}
    for n, a, b in SPLIT:
        x = r[(r.index.year >= a) & (r.index.year <= b)].dropna()
        if len(x) < 10: o[n] = dict(n=len(x)); continue
        w, l, c = x[x > 0].sum(), -x[x <= 0].sum(), x.cumsum()
        o[n] = dict(n=len(x), win=round((x > 0).mean() * 100, 1), avg=round(x.mean() * 100, 3), pf=round(w / l, 2) if l else None, t=round(x.mean() / x.std() * len(x) ** .5, 2),
                    yr=round(x.sum() * 100 / (b - a + 1), 1), dd=round((c.cummax().clip(lower=0) - c).max() * 100, 1), pos=f"{int((x.groupby(x.index.year).sum() > 0).sum())}/{x.index.year.nunique()}")
    o["held back"] = int((r.dropna().index.year >= 2023).sum())
    return o


def table(x):
    """one row per IST day with the prices the rules need"""
    y = x.copy(); y.index = y.index.tz_convert("Asia/Kolkata"); y["d"] = y.index.normalize().tz_localize(None); hm = y.index.hour * 100 + y.index.minute
    y = y[(hm >= 900) & (hm < 2330)]; hm = y.index.hour * 100 + y.index.minute
    T = pd.DataFrame(index=sorted(y.d.unique())); at = lambda t: y[hm == t].set_index("d").o
    for t in (900, 1200, 1500, 1730, 1830, 1900, 2000, 2130, 2315): T[f"p{t}"] = at(t)
    a = y[hm < 2315].groupby("d"); T["h"], T["l"], T["n"] = a.h.max(), a.l.min(), a.size()
    b = y[hm < 1730].groupby("d"); T["ah"], T["al"] = b.h.max(), b.l.min()
    T = T[(T.index.weekday < 5) & (T.n > 40)].dropna(subset=["p900", "p2315"])
    T["c"] = T.p2315; pc = T.c.shift(); T["atr"] = pd.concat([T.h - T.l, (T.h - pc).abs(), (T.l - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    return T, y


def rules(s, T, y, inr):
    c, O, cost = T.c, {}, COST[s]; R = {}
    fx = inr.reindex(T.index, method="ffill"); m = c * fx; nights = pd.Series(T.index, T.index).diff().dt.days.shift(-1)
    nx = T.p900.shift(-1) / c - 1                                   # 23:15 to 9:00 of the next session, dollar price
    up = (c - c.shift()) / T.atr.shift(); pos = (c - T.l) / (T.h - T.l); tr = c > c.rolling(50).mean()
    L = lambda k: (nx - cost - CARRY * nights)[k]; S = lambda k: (-nx - cost + CARRY * nights)[k]
    R["N1 every night, buy"] = L(up.notna()); R["N2 night, buy when above 50-day average"] = L(tr); R["N3 night, buy after a strong day (Night Call rule)"] = L((up >= .4) & (pos >= .85))
    R["N4 night, sell after a weak day (mirror)"] = S((up <= -.4) & (pos <= .15)); R["N5 night, strong day and above average"] = L((up >= .4) & (pos >= .85) & tr); R["N6 night, buy after a weak day"] = L((up <= -.4) & (pos <= .15))
    # day session
    d = T.p2315 / T.p900 - 1; g = T.p900 / c.shift() - 1; sg = lambda q: np.sign(q)
    R["D1 day, sell 9:00 to 23:15"] = -d - cost
    mv = T.p1830 / c.shift() - 1; late = T.p2315 / T.p2130 - 1; R["D2 follow the day's direction 21:30 to 23:15"] = (sg(T.p2130 / c.shift() - 1) * late - cost)[(T.p2130 / c.shift() - 1).abs() > .5 * T.atr.shift() / c]
    R["D3 follow the day's direction 18:30 to 23:15"] = (sg(mv) * (T.p2315 / T.p1830 - 1) - cost)[mv.abs() > .5 * T.atr.shift() / c]
    # breakout of the 9:00-17:30 range during the US hours: entry at the level, stop at the middle, out at 23:15
    for nm, flt in (("B1 US-hours breakout, both sides", None), ("B2 US-hours breakout with the 50-day trend", tr.shift()), ("B3 US-hours breakout after a narrow day session", "narrow")):
        out = {}
        for dd, z in y.groupby("d"):
            if dd not in T.index: continue
            q = T.loc[dd]; hm = z.index.hour * 100 + z.index.minute; w = z[(hm >= 1730) & (hm < 2315)]; hi, lo = q.ah, q.al; mid = (hi + lo) / 2
            if not hi > lo or not np.isfinite(q.atr): continue
            if isinstance(flt, str) and (hi - lo) > .5 * q.atr: continue
            side = 0
            for tm, b in zip(w.index, w[["o", "h", "l", "c"]].values):
                if not side:
                    if tm.hour * 100 + tm.minute >= 2130: break
                    u, v = b[1] > hi, b[2] < lo
                    if u and v: break
                    if not (u or v): continue
                    side = 1 if u else -1; e = max(b[0], hi) if u else min(b[0], lo)
                    if flt is not None and not isinstance(flt, str) and bool(flt.get(dd, False)) != (side > 0): side = 0; break
                    if (b[3] - mid) * side < 0: out[dd] = side * (mid / e - 1) - cost; break
                    continue
                if (b[2] <= mid if side > 0 else b[1] >= mid):
                    out[dd] = side * ((min(b[0], mid) if side > 0 else max(b[0], mid)) / e - 1) - cost; break
            else:
                if side: out[dd] = side * (q.p2315 / e - 1) - cost
        R[nm] = pd.Series(out, dtype=float)
    # swing: decided and traded at 23:15 on the rupee price, risk 2 x average range
    def swing(ent_l, ex_l, ent_s=None, ex_s=None, stop=None):
        out, st = {}, 0; M, H, LO, A = m.values, (T.h * fx).values, (T.l * fx).values, (T.atr * fx).values; ix = T.index
        for i in range(1, len(M)):
            if st:
                hit = stop and ((LO[i] <= sl) if st > 0 else (H[i] >= sl))
                if hit or (ex_l.iat[i] if st > 0 else ex_s.iat[i]) or i == len(M) - 1:
                    px = (min(sl, T.p900.iat[i] * fx.iat[i]) if st > 0 else max(sl, T.p900.iat[i] * fx.iat[i])) if hit else M[i]
                    out[ix[e]] = st * (px / M[e] - 1) - cost - st * CARRY * (ix[i] - ix[e]).days; st = 0
                    if hit: continue
            if not st:
                st = 1 if ent_l.iat[i] else -1 if ent_s is not None and ent_s.iat[i] else 0; e = i
                if st: sl = M[i] - st * (stop or 0) * A[i]
        return pd.Series(out, dtype=float)
    hh, ll = (lambda k: m > m.shift().rolling(k).max()), (lambda k: m < m.shift().rolling(k).min()); a = lambda k: m.rolling(k).mean()
    R["T1 20-day breakout, out at 10-day low, both sides"] = swing(hh(20), ll(10), ll(20), hh(10), 2); R["T2 20-day breakout, buy side only"] = swing(hh(20), ll(10), stop=2)
    R["T3 55-day breakout, out at 20-day low, both sides"] = swing(hh(55), ll(20), ll(55), hh(20), 2); R["T4 55-day breakout, buy side only"] = swing(hh(55), ll(20), stop=2)
    R["T5 above 50 and 200-day average, buy side"] = swing((m > a(50)) & (a(50) > a(200)), m < a(50)); r3 = m / m.shift(63) - 1; R["T6 3-month direction, both sides"] = swing(r3 > 0, r3 < 0, r3 < 0, r3 > 0)
    dn3 = (c < c.shift()) & (c.shift() < c.shift(2)) & (c.shift(2) < c.shift(3)); R["P1 buy 3 falling days in an uptrend, out on first up day"] = swing(dn3 & (m > a(100)), c > c.shift())
    return R


def run(D):
    import yfinance as yf
    out, stop, X = dict(data={}, rules={}), time.time() + 60 * 55, {}
    for s in COST:
        X[s], i = G.fetch(s, "2026-12-23", stop); x = X[s]
        out["data"][s] = dict(i, bars=0 if x is None else len(x), per_year=None if x is None else {int(k): int(v) for k, v in x.groupby(x.index.year).size().items()}, last=None if x is None else [str(x.index[-1]), float(x.c.iat[-1])])
    inr = yf.download("INR=X", start="2008-12-01", progress=False, auto_adjust=False)["Close"].squeeze().dropna(); inr.index = pd.DatetimeIndex(inr.index).tz_localize(None); inr = inr[(inr / inr.rolling(11, center=True, min_periods=5).median() - 1).abs() < .05]
    out["data"]["USDINR"] = [len(inr), str(inr.index[0].date()), float(inr.iat[-1])]; T = {}
    for s in COST:
        if X[s] is None or len(X[s]) < 100000: continue
        T[s], y = table(X[s]); z = T[s]; out["data"][s]["days"] = len(z)
        out["rules"][s] = {k: stats(v) for k, v in rules(s, z, y, inr).items()}
        y1 = y[(y.index.year <= 2017)]; q = np.log(y1.c / y1.o); hm = y1.index.strftime("%H") ; out["rules"][s]["hour of day, 2009-17, average % per hour"] = {h: round(v * 400, 4) for h, v in q.groupby(hm).mean().items()}
    if len(T) == 2:
        a, b = T["XAUUSD"].c.align(T["XAGUSD"].c, join="inner"); r = np.log(a / b); zz = (r - r.rolling(60).mean()) / r.rolling(60).std(); o, st = {}, 0
        for i in range(60, len(r)):
            if st and (zz.iat[i] * st <= .0 or i - e >= 40): o[r.index[e]] = -st * (r.iat[i] - r.iat[e]) - .0016; st = 0
            elif not st and abs(zz.iat[i]) > 2: st, e = int(np.sign(zz.iat[i])), i
        out["rules"]["pair"] = {"R1 gold-silver ratio back to average": stats(pd.Series(o, dtype=float))}
    return out
