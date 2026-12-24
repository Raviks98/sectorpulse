"""Option spreads with a fixed largest loss, on NIFTY and BANKNIFTY. Written before looking. Real NSE closing prices of every option (average of the last half hour), so the exact minute does not matter.
Sell one option outside the expected move and buy one further out as protection. Expiry: the nearest one 5 to 35 days away. One trade at a time. Settled at the index on expiry.
Expected move = 14-day average range x square root of the trading days left x 0.8. Cost for every option bought or sold: 1% of its price, at least 0.4 points, plus 0.35 points brokerage.
Choose 2018-20, confirm 2021-22, 2023-26 stays closed unless both have profit factor 1.3+ and both indexes agree. Results are in % of the largest possible loss of the trade."""
import numpy as np, pandas as pd
import opt_lab as L

W = dict(NIFTY=200, BANKNIFTY=500)
PER = (("2018-20", 2018, 2020), ("2021-22", 2021, 2022), ("2023-26", 2023, 2026))


class Book(L.Market):
    def px(self, i, t, e, k):
        q = (self.book.get((self.ix[i], t)) or {}).get(e)
        return None if q is None or k not in q.index else float(q.loc[k].c)


def cost(p): return max(.4, .01 * p) + .35


def side_legs(M, i, e, t, short, w):
    s = round(short / L.STEP[M.sym]) * L.STEP[M.sym]; b = s + (w if t == "C" else -w); a, c = M.px(i, t, e, s), M.px(i, t, e, b)
    return None if a is None or c is None or a - c < 3 else [(t, s, -1, a), (t, b, 1, c)]


def trades(M, kind, dist, flt, ex, step=1):
    out, i, n, c = [], 60, len(M.ix), pd.Series(M.last30); a20, a50 = c.rolling(20).mean().values, c.rolling(50).mean().values; lo20, hi20 = pd.Series(M.l).rolling(20).min().values, pd.Series(M.h).rolling(20).max().values
    vol = (pd.Series(M.atr) / c); vr = (vol / vol.rolling(120, min_periods=60).mean()).values; w = W[M.sym]
    while i < n - 2:
        d = M.ix[i]; B = M.book.get((d, "P")) or {}; E = [e for e in sorted(B) if 5 <= (e - d).days <= 35]
        if not E or not np.isfinite(M.atr[i]) or not np.isfinite(a50[i]): i += 1; continue
        e = E[0]; j = int(np.searchsorted(M.ix, e, side="right")) - 1
        if j <= i or e > M.ix[-1]: i += 1; continue
        s0 = M.last30[i]; em = M.atr[i] * (j - i) ** .5 * .8 * dist; up = s0 > a20[i] and a20[i] > a50[i]; dn = s0 < a20[i] and a20[i] < a50[i]; P, C = s0 - em, s0 + em; k = kind
        if flt == "trend": k = "put" if kind == "with trend" and up else "call" if kind == "with trend" and dn else None if kind == "with trend" else kind
        if flt == "trend" and ((k == "put" and not up) or (k == "call" and not dn) or (k == "both" and (up or dn))): k = None
        if flt == "levels": P, C = min(P, lo20[i]), max(C, hi20[i])
        if flt == "calm" and not vr[i] < 1: k = None
        if flt == "wild" and not vr[i] >= 1: k = None
        if k is None: i += 1; continue
        legs = []
        if k in ("put", "both"): x = side_legs(M, i, e, "P", P, w); legs = None if x is None else legs + x
        if legs is not None and k in ("call", "both"): x = side_legs(M, i, e, "C", C, w); legs = None if x is None else legs + x
        if not legs: i += 1; continue
        cr = -sum(q * p for _, _, q, p in legs); fee = sum(cost(p) for *_, p in legs); risk = w - cr + fee
        if cr <= fee or risk <= 0: i += 1; continue
        res, z = None, j
        for m in range(i + 1, j):
            if ex == "expiry": break
            v = [M.px(m, t, e, K) for t, K, *_ in legs]
            if any(x is None for x in v): continue
            now = -sum(q * x for (_, _, q, _), x in zip(legs, v)); g = cr - now
            if g >= .5 * cr or g <= -1.5 * cr: res, z = g - fee - sum(cost(x) for x in v), m; break
        if res is None:
            S = M.last30[j] if M.ix[j] == e else M.c[j]; now = sum(-q * max(0., (S - K) if t == "C" else (K - S)) for t, K, q, _ in legs); res = cr - now - fee
        out.append((d, M.ix[z], k, res / risk * 100, res, risk, cr)); i = z if z > i else i + 1
    return pd.DataFrame(out, columns="d x k r pts risk cr".split())


def st(t):
    if len(t) < 12: return dict(n=len(t))
    r = t.r; y = r.groupby(t.d.dt.year).sum(); c = r.cumsum(); l = -r[r <= 0].sum()
    return dict(n=len(t), win=round(float((r > 0).mean()) * 100, 1), avg=round(float(r.mean()), 2), pf=round(float(r[r > 0].sum() / l), 2) if l else None, t=round(float(r.mean() / r.std() * len(r) ** .5), 1), worst=round(float(r.min())), dd=round(float((c.cummax().clip(lower=0) - c).max())), risk=round(float(t.risk.mean())), credit=round(float(t.cr.mean())), years={int(a): round(float(b)) for a, b in y.items()})


def run(D):
    Ms = {s: Book(s, pd.Timestamp("2018-01-01"), pd.Timestamp("2026-12-24")) for s in W}; R = {}
    for kind in ("put", "call", "both", "with trend"):
        for dist in (.6, 1., 1.4):
            for flt in ("none", "trend", "levels", "calm", "wild"):
                if kind == "with trend" and flt != "trend": continue
                for ex in ("expiry", "half profit or 1.5x loss"):
                    o = {}
                    for s, M in Ms.items():
                        T = trades(M, kind, dist, flt, ex); o[s] = {p: st(T[(T.d.dt.year >= a) & (T.d.dt.year <= b)]) for p, a, b in PER}; o[s]["_"] = T
                    good = all((o[s][p].get("pf") or 0) >= 1.3 for s in o for p in ("2018-20", "2021-22")) and all(o[s]["2018-20"]["n"] >= 25 for s in o)
                    for s in o:
                        T = o[s].pop("_")
                        if not good: o[s]["2023-26"] = dict(n=o[s]["2023-26"]["n"], closed=True)
                        else: o[s]["trades"] = [[str(a.date()), str(b.date()), k, round(float(r), 1), round(float(p), 1), round(float(q), 1)] for a, b, k, r, p, q in T[["d", "x", "k", "r", "pts", "risk"]].values.tolist()] if False else len(T)
                    R[f"{kind} | {dist} | {flt} | {ex}"] = o
    return R
