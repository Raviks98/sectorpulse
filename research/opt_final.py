"""The night call, frozen on 23 Dec 2026 before any session after 2022 was looked at.
RULE, for NIFTY and BANKNIFTY each. At 15:00 the index is at least 0.4 of its 14-day average daily range above yesterday's close and stands in the top 15% of the day's range.
At 15:01 buy one at the money call of the nearest expiry that lies after the next session. Sell it the next session at 9:20. No other exit. Costs 3% of the premium.
Prices: the forward comes from the real closing call and put of the strike, the volatility from both together; everything stays inside the option's real high and low of the day.
Three ways to price the sale: worked out at 9:20 (main), the option's real first trade of the day (real), and with volatility from closing prices only (strict: it takes away the usual morning rise in volatility).
STEP 1 repeats 2018 to 2022 with the forward put right. The later years are opened only when both indexes keep a profit factor of 1.5+ (real) and 1.1+ (strict).
PASS MARKS 2023 to Dec 2026, both indexes: real 1.4+ and average +3%, strict above 1.0, better than buying a call every night, 3 of 4 years positive (real)."""
import numpy as np, pandas as pd
import opt_lab as L

A0, A1, A2 = pd.Timestamp("2018-01-01"), L.LOCK, pd.Timestamp("2026-12-24")


class M3(L.Market):
    def state(self, i, exp, k):
        """(vol early, vol late, forward premium over the spot) of a strike on session i, from the call and the put"""
        key = ("s", i, exp, k)
        if key in self.memo: return self.memo[key]
        d, out = self.ix[i], None
        C, Q = ((self.book.get((d, t)) or {}).get(exp) for t in "CP")
        if C is not None and Q is not None and k in C.index and k in Q.index:
            c, p = C.loc[k], Q.loc[k]; days = max((exp - d).days, 1)
            bz = (k + c.c - p.c) / self.last30[i] - 1; bz = float(np.clip(bz, -.004, .012 * days / 30 + .003))
            T1, T0 = ((exp - d).days + 15 / 1440) / 365., ((exp - d).days + 375 / 1440) / 365.
            z = L.iv(1, self.last30[i] * (1 + bz), k, T1, c.c)
            u = [L.iv(1, self.o[i] * (1 + bz), k, T0, c.o), L.iv(-1, self.o[i] * (1 + bz), k, T0, p.o)]
            if z: out = (float(np.mean(u)) if all(u) else z, z, bz)
        self.memo[key] = out
        return out

    def at(self, i, cp, exp, k, m, strict=False):
        s = self.state(i, exp, k)
        if s is None: return None
        r = self.book[(self.ix[i], "C" if cp > 0 else "P")][exp].loc[k]
        v = s[1] if strict else s[0] + (s[1] - s[0]) * m / 374
        return float(min(max(L.bs(cp, self.Cv[i, m] * (1 + s[2]), k, ((exp - self.ix[i]).days + (375 - m) / 1440) / 365., v), r.l), r.h))


def nights(M, cp=1, cl=.85, mv=.4, itm=0, dec=345, out=5, lo=None):
    T = []
    for i in range(20, len(M.ix) - 1):
        a = M.atr[i]
        if not a > 0 or (lo is not None and M.ix[i] < lo): continue
        hh, ll, c = M.Hv[i, :dec + 1].max(), M.Lv[i, :dec + 1].min(), M.Cv[i, dec]
        pos, up = (c - ll) / max(hh - ll, 1e-9), (c - M.pc[i]) / a
        if cl is not None and not ((pos >= cl and up >= mv) if cp > 0 else (pos <= 1 - cl and up <= -mv)): continue
        b, b1 = M.book.get((M.ix[i], "C" if cp > 0 else "P")), M.book.get((M.ix[i + 1], "C" if cp > 0 else "P"))
        if not b or not b1: continue
        e = [x for x in sorted(b) if x > M.ix[i + 1] and x in b1]; k = round(c / L.STEP[M.sym]) * L.STEP[M.sym] - cp * itm * L.STEP[M.sym]
        if not e or k not in b[e[0]].index or k not in b1[e[0]].index or b[e[0]].loc[k].vol < 100: continue
        p, ps = M.at(i, cp, e[0], k, dec + 1), M.at(i, cp, e[0], k, dec + 1, True)
        q, qs, qr = M.at(i + 1, cp, e[0], k, out), M.at(i + 1, cp, e[0], k, out, True), float(b1[e[0]].loc[k].o)
        if not p or not ps or p < 5 or q is None or qs is None: continue
        T.append(dict(d=str(M.ix[i].date()), s=str(M.ix[i + 1].date()), k=float(k), exp=str(e[0].date()), p=p, q=q, main=(q / p - 1) * 100 - 3, real=(qr / p - 1) * 100 - 3, strict=(qs / ps - 1) * 100 - 3,
                      mv=cp * (M.Cv[i + 1, out] - M.Cv[i, dec + 1]) / a, idx=(M.Cv[i + 1, out] / M.Cv[i, dec + 1] - 1) * 100))
    return T


def rp(T, w):
    x = L.rep([(pd.Timestamp(t["s"]), t[w], t["mv"]) for t in T])
    if "pf" in x and w == "real":
        r = np.array([t[w] for t in T]) * 100; e = np.cumsum(r)                       # 10,000 rupees of premium in every trade
        x["rupees_10k"] = round(float(e[-1])); x["fall_10k"] = round(float((np.maximum.accumulate(np.r_[0, e]) - np.r_[0, e]).max())); x["worst"] = round(float(min(t[w] for t in T)), 1); x["best"] = round(float(max(t[w] for t in T)), 1)
        s = (r <= 0).astype(int); x["losing_run"] = int(pd.Series(s).groupby((pd.Series(s) != pd.Series(s).shift()).cumsum()).sum().max())
    return x


VAR = {"rule": {}, "every night, call": dict(cl=None), "every night, put": dict(cl=None, cp=-1), "decided 15:20": dict(dec=365), "decided 14:30": dict(dec=315), "sold 9:30": dict(out=15), "sold 10:00": dict(out=45), "top 30%": dict(cl=.7), "up 0.2+": dict(mv=.2), "up 0.6+": dict(mv=.6), "2 in the money": dict(itm=2), "mirror: put": dict(cp=-1)}


def table(M, lo=None):
    return {k: {w: rp(T, w) for w in ("main", "real", "strict")} for k, p in VAR.items() for T in [nights(M, lo=lo, **p)]}


def run(D):
    R = dict(old={}, new=None)
    for s in ("NIFTY", "BANKNIFTY"):
        R["old"][s] = table(M3(s, A0, A1))
    ok = all(R["old"][s]["rule"]["real"]["pf"] >= 1.5 and R["old"][s]["rule"]["strict"]["pf"] >= 1.1 for s in R["old"])
    R["opened"] = ok
    if ok:
        R["new"], R["trades"], R["last12"], R["index_moves"] = {}, {}, {}, {}
        for s in ("NIFTY", "BANKNIFTY"):
            M = M3(s, pd.Timestamp("2022-11-01"), A2)
            R["new"][s] = table(M, A1)
            T = nights(M, lo=A1); R["trades"][s] = T
            y = [t for t in T if t["s"] > "2025-12-23"]; R["last12"][s] = {w: rp(y, w) for w in ("main", "real", "strict")} if len(y) >= 25 else dict(n=len(y), **{w: round(float(np.mean([t[w] for t in y])), 2) for w in ("main", "real", "strict") if y})
            allT = nights(M, lo=A1, cl=None); R["index_moves"][s] = dict(rule_pct=round(float(np.mean([t["idx"] for t in T])), 3), all_pct=round(float(np.mean([t["idx"] for t in allT])), 3))
    return R
