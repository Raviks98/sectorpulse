"""Index option buying, stage 2, still only sessions before 2023. Two faults of stage 1 are taken out:
 - the first trade of an option is often stale after a gap (dear puts look cheap on a gap down). Volatility is now taken from the call AND the put of the strike together, where that error cancels;
   no rule buys or sells at the opening trade any more.
 - the official close is the average of the last half hour. A rule that waits for a strong close cannot buy at that average, so the price at 15:20 itself is worked out.
Night rule: decided at 15:20 on what is known then, call bought at 15:21, sold the next session at 9:20 or later. Costs 3% for the night rule, 2% inside the day."""
import numpy as np, pandas as pd
import opt_lab as L

NIGHT = 3.0


class M2(L.Market):
    def vols(self, i, exp, k):
        """(vol at the open, vol at the close) from call and put together"""
        key = ("v", i, exp, k)
        if key not in self.memo:
            d = self.ix[i]; T0 = ((exp - d).days + 375 / 1440) / 365.; T1 = ((exp - d).days + 15 / 1440) / 365.
            A, B = [], []
            for t, cp in (("C", 1), ("P", -1)):
                b = (self.book.get((d, t)) or {}).get(exp)
                if b is None or k not in b.index: continue
                r = b.loc[k]
                A.append(L.iv(cp, self.o[i], k, T0, r.o)); B.append(L.iv(cp, self.last30[i], k, T1, r.c))
            f = lambda q: float(np.mean(q)) if len(q) == 2 and all(v is not None for v in q) else None
            self.memo[key] = (f(A), f(B))
        return self.memo[key]

    def at(self, i, cp, exp, k, m, mode="mix"):
        """price at minute m. mix: vol moves from the open's to the close's; close: only the close's vol"""
        b = (self.book.get((self.ix[i], "C" if cp > 0 else "P")) or {}).get(exp)
        if b is None or k not in b.index: return None
        r = b.loc[k]; a, z = self.vols(i, exp, k)
        if z is None: return None
        v = z if mode == "close" or a is None else a + (z - a) * m / 374
        return float(min(max(L.bs(cp, self.Cv[i, m], k, ((exp - self.ix[i]).days + (375 - m) / 1440) / 365., v), r.l), r.h))

    def strike(self, i, cp, spot, itm, after):
        b = self.book.get((self.ix[i], "C" if cp > 0 else "P")) or {}
        e = [x for x in sorted(b) if x > after]
        k = round(spot / L.STEP[self.sym]) * L.STEP[self.sym] - cp * itm * L.STEP[self.sym]
        return (e[0], k) if e and k in b[e[0]].index and b[e[0]].loc[k].vol >= 100 else None


def night(M, cp=1, cl=.85, mv=.4, itm=0, dec=365, out=5, mode="mix", cost=NIGHT, days=None, detail=False, real=False):
    T = []
    for i in range(20, len(M.ix) - 1):
        a = M.atr[i]
        if not a > 0: continue
        hi, lo, c = M.Hv[i, :dec + 1].max(), M.Lv[i, :dec + 1].min(), M.Cv[i, dec]
        pos, up = (c - lo) / max(hi - lo, 1e-9), (c - M.pc[i]) / a
        if cl is not None and not ((pos >= cl and up >= mv) if cp > 0 else (pos <= 1 - cl and up <= -mv)): continue
        if days is not None and M.ix[i].weekday() not in days: continue
        z = M.strike(i, cp, c, itm, M.ix[i + 1])
        if z is None: continue
        p, q = M.at(i, cp, *z, dec + 1, mode), M.at(i + 1, cp, *z, out, mode)
        if real:
            b = M.book.get((M.ix[i + 1], "C" if cp > 0 else "P")); q = float(b[z[0]].loc[z[1]].o) if b and z[0] in b and z[1] in b[z[0]].index else None
        if not p or p < 5 or q is None: continue
        T.append((M.ix[i + 1], (q / p - 1) * 100 - cost, cp * (M.Cv[i + 1, out] - M.Cv[i, dec + 1]) / a, z[1], p, q))
    return T if detail else L.rep(T)


def day(M, sig, itm, mode="mix"):
    T = []
    for i, sg, m in sig:
        z = M.strike(i, sg, M.Cv[i, m + 1], itm, M.ix[i])
        if z is None: continue
        b = M.book[(M.ix[i], "C" if sg > 0 else "P")][z[0]].loc[z[1]]
        p = M.at(i, sg, *z, m + 1, mode)
        if p and p >= 5: T.append((M.ix[i], (b.c / p - 1) * 100 - L.COST, sg * (M.last30[i] - M.Cv[i, m + 1]) / M.atr[i]))
    return L.rep(T)


def run(D):
    R = dict(info={}, res={})
    for s in ("NIFTY", "BANKNIFTY"):
        M = M2(s, pd.Timestamp("2018-01-01"), L.LOCK); X = R["res"]
        S = L.signals(M)
        for nm in ("4 trend at 11:15 and gap agree: follow", "4 trend at 10:15 and gap agree: follow", "3 opening range break in the gap's direction", "3 opening range break after a quiet day", "4 trend at 11:15, 0.4+ ATR: follow", "6 yesterday's low or high broken and won back", "0 every day, call or put at 10:15"):
            for mode in ("mix", "close"):
                X[f"{s} | {nm} | 2 in the money, vol {mode}"] = day(M, S[nm], 2, mode)
        V = {"base": {}, "vol from closes only": dict(mode="close"), "sold at the real opening trade": dict(real=True), "strikes 2 in the money": dict(itm=2), "2 in the money, vol from closes only": dict(itm=2, mode="close"), "strikes 4 in the money": dict(itm=4),
             "decided 15:00": dict(dec=345), "decided 14:30": dict(dec=315), "sold 9:16": dict(out=1), "sold 9:30": dict(out=15), "sold 10:00": dict(out=45), "sold 11:15": dict(out=120), "sold 15:15": dict(out=360),
             "close in top 30%": dict(cl=.7), "close in top 10%": dict(cl=.9), "up 0.2+ ATR": dict(mv=.2), "up 0.6+ ATR": dict(mv=.6), "up 0.8+ ATR": dict(mv=.8), "not over a weekend": dict(days=(0, 1, 2, 3)), "only over a weekend": dict(days=(4,)),
             "every day, call": dict(cl=None), "mirror: weak close, put": dict(cp=-1), "every day, put": dict(cp=-1, cl=None), "double costs": dict(cost=6.)}
        for k, p in V.items():
            X[f"{s} | night | {k}"] = night(M, **p)
        # index only, in percent: the same nights against all nights
        n = len(M.ix); g = (M.Cv[1:, 5] / M.Cv[:-1, 366] - 1) * 100
        R["info"][s] = dict(all_nights_pct=round(float(np.nanmean(g)), 3), up=round(float((g > 0).mean() * 100), 1))
    return R
