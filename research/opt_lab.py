"""Index option buying, stage 1. Rules written before any result was seen. Only sessions before 2023 are loaded.

One option is bought per signal: the at the money strike of the nearest expiry that is at least one day away (expiry day itself is avoided), call for up, put for down.
Prices. The option's opening trade, its high and low and its official close (average of the last half hour) are real, from NSE's files.
A price inside the day is worked out: the implied volatility of the real opening price and of the real closing price is found first and moved evenly through the day with the
real index minute; the result is kept inside the option's real high and low.  Costs: 2% of the premium for a round trip (charges about 0.7%, the rest is the bid-ask gap).
Everything is measured against buying the same option at the same time on every day, so a rule has to beat plain option buying too."""
import math, pathlib
import numpy as np, pandas as pd

P = pathlib.Path("/tmp/m5/nse")
LOCK = pd.Timestamp("2023-01-01")
COST = 2.0
STEP = dict(NIFTY=50, BANKNIFTY=100)


def ncdf(x):
    return .5 * (1 + math.erf(x / math.sqrt(2)))


def bs(cp, s, k, T, v):
    if T <= 0 or v <= 0:
        return max(0., (s - k) * cp)
    q = v * math.sqrt(T); d1 = (math.log(s / k) + .5 * q * q) / q
    return cp * (s * ncdf(cp * d1) - k * ncdf(cp * (d1 - q)))


def iv(cp, s, k, T, p):
    if p <= max(0., (s - k) * cp) + .01 or T <= 0:
        return None
    a, b = .01, 3.
    if bs(cp, s, k, T, b) < p:
        return None
    for _ in range(40):
        m = (a + b) / 2
        if bs(cp, s, k, T, m) < p: a = m
        else: b = m
    return (a + b) / 2


class Market:
    """one index: minute grid (session x 375) and the option table"""
    def __init__(self, sym, lo, hi):
        x = pd.read_parquet(P / f"m1_{sym}.parquet"); x = x[(x.t >= lo) & (x.t < hi)]
        d, m = x.t.dt.normalize(), x.t.dt.hour * 60 + x.t.dt.minute - 555
        x = x.assign(d=d, m=m)[(m >= 0) & (m < 375)]
        g = {k: x.pivot(index="d", columns="m", values=k).reindex(columns=range(375)) for k in "ohlc"}
        ok = g["c"].notna().sum(axis=1) >= 340
        self.C = g["c"][ok].ffill(axis=1).bfill(axis=1); self.ix = self.C.index
        self.O = g["o"][ok].where(g["o"][ok].notna(), self.C); self.H = g["h"][ok].where(g["h"][ok].notna(), self.C); self.L = g["l"][ok].where(g["l"][ok].notna(), self.C)
        self.o, self.h, self.l, self.c = self.O.values[:, 0], self.H.values.max(1), self.L.values.min(1), self.C.values[:, -1]
        self.Cv, self.Hv, self.Lv, self.Ov = self.C.values, self.H.values, self.L.values, self.O.values
        self.last30 = self.Cv[:, 345:].mean(1)
        pc = np.r_[np.nan, self.c[:-1]]; self.pc = pc; self.ph = np.r_[np.nan, self.h[:-1]]; self.pl = np.r_[np.nan, self.l[:-1]]
        tr = np.fmax(self.h, pc) - np.fmin(self.l, pc)
        self.atr = pd.Series(tr).rolling(14).mean().shift(1).values
        f = pd.concat([pd.read_parquet(P / f"fo_{y}.parquet") for y in range(lo.year, hi.year + (hi.month > 1 or hi.day > 1))], ignore_index=True)
        f = f[(f.sym == sym) & (f.d >= lo) & (f.d < hi)].drop_duplicates(["d", "typ", "exp", "k"])
        self.sym = sym
        self.fut = f[f.typ == "F"].sort_values(["d", "exp"]).drop_duplicates("d").set_index("d")
        op = f[(f.typ != "F") & (f.o > 0) & (f.c > 0)]
        self.book = {}
        for (d, t), q in op.groupby(["d", "typ"]):
            self.book[(d, t)] = {e: r.set_index("k")[["o", "h", "l", "c", "vol"]] for e, r in q.groupby("exp")}
        self.memo = {}

    def pick(self, i, cp, spot, itm=0):
        d = self.ix[i]; b = self.book.get((d, "C" if cp > 0 else "P"))
        if not b:
            return None
        e = [x for x in sorted(b) if x > d]
        if not e:
            return None
        k = round(spot / STEP[self.sym]) * STEP[self.sym] - cp * itm * STEP[self.sym]
        q = b[e[0]]
        if k not in q.index:
            return None
        r = q.loc[k]
        return None if r.vol < 100 else (e[0], k, r)

    def price(self, i, cp, exp, k, r, m):
        """premium at minute m of session i"""
        key = (i, cp, exp, k)
        if key not in self.memo:
            yr = 365.
            basis = 0.
            d = self.ix[i]
            T0 = ((exp - d).days + (930 - 555) / 1440) / yr; T1 = ((exp - d).days + 15 / 1440) / yr
            so, sc = self.o[i], self.last30[i]
            # the option follows the forward: half the put-call gap is unknown, so the vol simply absorbs it
            self.memo[key] = (iv(cp, so, k, T0, r.o), iv(cp, sc, k, T1, r.c))
        a, b = self.memo[key]
        if a is None and b is None:
            return None
        a, b = a or b, b or a
        T = ((exp - self.ix[i]).days + (930 - 555 - m) / 1440) / 365.
        p = bs(cp, self.Cv[i, m], k, T, a + (b - a) * m / 374)
        return float(min(max(p, r.l), r.h))

    def trade(self, i, cp, m, itm=0, out=None):
        """buy at minute m (0 = the real opening trade), sell at the real close, or at minute out"""
        spot = self.o[i] if m == 0 else self.Cv[i, m]
        z = self.pick(i, cp, spot, itm)
        if z is None:
            return None
        e, k, r = z
        a = float(r.o) if m == 0 else self.price(i, cp, e, k, r, m)
        b = float(r.c) if out is None else self.price(i, cp, e, k, r, out)
        if not a or a < 5 or b is None:
            return None
        return (b / a - 1) * 100 - COST


def rep(tr):
    """tr: (date, pct, index move in ATR in the bet's direction)"""
    if len(tr) < 25:
        return dict(n=len(tr))
    p = np.array([t[1] for t in tr]); g, l = p[p > 0].sum(), -p[p <= 0].sum(); y = pd.Series(p).groupby([t[0].year for t in tr])
    s = np.sort(p)
    return dict(n=len(p), win=round(float((p > 0).mean() * 100), 1), avg=round(float(p.mean()), 2), med=round(float(np.median(p)), 1), pf=round(float(g / max(l, 1e-9)), 2), pf_no5=round(float(s[:-5][s[:-5] > 0].sum() / max(l, 1e-9)), 2),
                t=round(float(p.mean() / (p.std() / len(p) ** .5 + 1e-9)), 1), mv=round(float(np.mean([t[2] for t in tr])), 3), yr={int(k): [int(len(v)), round(float(v.mean()), 1)] for k, v in y})


def signals(M):
    """name -> list of (session, direction, minute of the decision). Bought at the next minute."""
    n = len(M.ix); S = {}; A, o, pc = M.atr, M.o, M.pc
    r5 = np.r_[[np.nan] * 6, M.c[5:-1] / M.c[:-6] - 1] if n > 6 else np.full(n, np.nan)
    ok = [i for i in range(20, n) if A[i] > 0]
    gap = (o - pc) / A
    rng = (M.h - M.l) / A
    add = lambda k, v: S.setdefault(k, []).append(v)
    for i in ok:
        C, H, L = M.Cv[i], M.Hv[i], M.Lv[i]; a = A[i]
        # 1 dawn: weak week and a big gap down, or the mirror
        for th in (.4, .8):
            if gap[i] <= -th:
                add(f"1 gap down {th}+ ATR: call at the open", (i, 1, -1)); add(f"1 gap down {th}+ ATR: put at the open", (i, -1, -1))
                if r5[i] < -.015: add(f"1 gap down {th}+ after a weak week: call at the open", (i, 1, -1))
            if gap[i] >= th:
                add(f"1 gap up {th}+ ATR: put at the open", (i, -1, -1)); add(f"1 gap up {th}+ ATR: call at the open", (i, 1, -1))
        # 2 reversal: a fall of 0.6+ ATR from the last close, then back over the high of the last 15 minutes, before 13:00
        for sg in (1, -1):
            lo, st = None, False
            for m in range(15, 225):
                ext = (pc[i] - L[:m + 1].min()) / a if sg > 0 else (H[:m + 1].max() - pc[i]) / a
                if ext >= .6:
                    x = L[:m + 1].argmin() if sg > 0 else H[:m + 1].argmax()
                    if m - x >= 15 and (C[m] > H[x:x + 15].max() if sg > 0 else C[m] < L[x:x + 15].min()):
                        add("2 reversal after a 0.6 ATR move", (i, sg, m)); break
        # 3 opening range of 30 minutes broken before noon; and after a quiet day
        h30, l30 = H[:30].max(), L[:30].min()
        for m in range(30, 165):
            sg = 1 if C[m] > h30 else -1 if C[m] < l30 else 0
            if sg:
                add("3 opening range break", (i, sg, m))
                if rng[i - 1] < .7: add("3 opening range break after a quiet day", (i, sg, m))
                if (h30 - l30) / a < .35: add("3 opening range break, narrow range", (i, sg, m))
                if sg * gap[i] > .2: add("3 opening range break in the gap's direction", (i, sg, m))
                break
        # 4 trend day: the move from the open at 10:15 / 11:15 is followed to the close
        for m, nm in ((59, "10:15"), (119, "11:15")):
            mv = (C[m] - o[i]) / a
            if abs(mv) >= .4:
                sg = 1 if mv > 0 else -1
                add(f"4 trend at {nm}, 0.4+ ATR: follow", (i, sg, m)); add(f"4 trend at {nm}, 0.4+ ATR: against", (i, -sg, m))
                if sg * gap[i] > .1: add(f"4 trend at {nm} and gap agree: follow", (i, sg, m))
        # 5 last hour: follow the day's move from the last close
        mv = (C[314] - pc[i]) / a
        if abs(mv) >= .5: add("5 last hour: follow a 0.5+ ATR day", (i, 1 if mv > 0 else -1, 314))
        # 6 yesterday's low broken and won back (call), yesterday's high broken and lost (put), before 13:00
        for sg in (1, -1):
            lv = M.pl[i] if sg > 0 else M.ph[i]; br = False
            for m in range(5, 225):
                if not br: br = L[m] < lv - .05 * a if sg > 0 else H[m] > lv + .05 * a
                elif (C[m] > lv + .05 * a if sg > 0 else C[m] < lv - .05 * a):
                    add("6 yesterday's low or high broken and won back", (i, sg, m)); break
            for m in range(5, 225):
                if (C[m] < lv - .1 * a if sg > 0 else C[m] > lv + .1 * a):
                    add("6 yesterday's low or high broken: follow", (i, -sg, m)); break
        # plain option buying, to compare with
        for sg in (1, -1):
            add("0 every day, call or put at the open", (i, sg, -1)); add("0 every day, call or put at 10:15", (i, sg, 59))
    return S


def nights(M):
    """bought at the real close, sold at the real opening trade of the next session (same strike and expiry)"""
    S = {}; n = len(M.ix); a = M.atr
    for i in range(20, n - 1):
        cl = (M.c[i] - M.l[i]) / max(M.h[i] - M.l[i], 1e-9); mv = (M.c[i] - M.pc[i]) / a[i]
        for nm, sg in (("7 night: strong close at the high, call", 1 if cl > .85 and mv > .4 else 0), ("7 night: weak close at the low, put", -1 if cl < .15 and mv < -.4 else 0),
                       ("7 night: weak close at the low, call", 1 if cl < .15 and mv < -.4 else 0), ("7 night: every day, call", 1), ("7 night: every day, put", -1)):
            if not sg: continue
            d, d1 = M.ix[i], M.ix[i + 1]; b, b1 = M.book.get((d, "C" if sg > 0 else "P")), M.book.get((d1, "C" if sg > 0 else "P"))
            if not b or not b1: continue
            e = [x for x in sorted(b) if x > d1 and x in b1]
            k = round(M.c[i] / STEP[M.sym]) * STEP[M.sym]
            if e and k in b[e[0]].index and k in b1[e[0]].index:
                p, q = b[e[0]].loc[k].c, b1[e[0]].loc[k].o
                if p >= 5: S.setdefault(nm, []).append((d1, (q / p - 1) * 100 - COST, sg * (M.o[i + 1] - M.c[i]) / a[i]))
    return S


def run(D):
    R = dict(info={}, res={})
    for s in ("NIFTY", "BANKNIFTY"):
        M = Market(s, pd.Timestamp("2018-01-01"), LOCK)
        # how good is the worked-out price: the 12:30 price is only checked against the day's range, the opening one against the real opening trade
        chk = []
        for i in range(20, len(M.ix), 5):
            z = M.pick(i, 1, M.o[i])
            if z: chk.append(M.price(i, 1, z[0], z[1], z[2], 0) / z[2].o - 1)
        R["info"][s] = dict(sessions=len(M.ix), first=str(M.ix[0].date()), last=str(M.ix[-1].date()), open_price_error_pct=round(float(np.median(np.abs(chk)) * 100), 2), option_days=len({k[0] for k in M.book}))
        for nm, L in signals(M).items():
            for itm in (0, 2):
                T = []
                for i, sg, m in L:
                    q = M.trade(i, sg, m + 1, itm)
                    if q is not None:
                        e = M.o[i] if m < 0 else M.Cv[i, m + 1]; T.append((M.ix[i], q, sg * (M.last30[i] - e) / M.atr[i]))
                R["res"][f"{s} | {nm} | {'at the money' if not itm else '2 strikes in the money'}"] = rep(T)
        for nm, T in nights(M).items():
            R["res"][f"{s} | {nm}"] = rep(T)
    return R
