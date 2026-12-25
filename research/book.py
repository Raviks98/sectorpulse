"""Day-trading setups from 'How to Day Trade for a Living' on NSE stocks. Rules written before looking. Uses the 1-minute candles saved by surge1 (random stocks, 2026).
Alpha Predator (chapter 4), all known at the moment of entry: opened 2%+ away from yesterday's close, volume so far 1.5x+ of the usual by that minute, average daily range 2%+, 10 crore+ traded a day. News itself cannot be tested; the gap with volume stands for it.
ABCD: rise of 3%+ to the day's high B, pullback keeps above 38% of the rise, low C unbroken for 3 candles, green candle -> buy next open. Stop under C. Half sold at B, then stop to entry, rest under the last 5-minute low.
Bull flag (5-minute and 1-minute): pole = up to 3 candles, 2%+ (1-minute: 1%+) to the day's high on 2x volume; flag of 2-6 candles holding the upper half; buy above the flag. Stop under the flag. Half at 1x risk, then as above. First two flags of the day.
Reversal: 4+ candles one way, last candle near or outside the Bollinger band, RSI(14) under 10 (also tried: 20, 30) / over 90 (80, 70), an indecision candle, then the first candle to break the previous one's far end. Stop at the day's extreme. Target VWAP.
Everything is out by 15:15. New trades 9:25 to 14:30. Stop and target inside one minute = stop. Cost 0.2% for buy plus sell. Halves: to June 2026, from July 2026. Pass: profit factor 1.3+ in both halves with 60+ trades each."""
import json, pathlib, sys
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
STORE = pathlib.Path("/tmp/m5/min1")
COST = .2


def files():
    for f in sorted(STORE.glob("*.parquet")): yield f.stem, pd.read_parquet(f).astype(float)


def walk(side, p, stop, first, m0, D, mode):
    """from minute m0 on; returns gross %"""
    o, h, l, c, l5, h5, vw = D["o"], D["h"], D["l"], D["c"], D["l5"], D["h5"], D["vw"]; end = D["end"]; half = None; R = lambda x: side * (x / p - 1) * 100
    for m in range(m0, end):
        if (l[m] <= stop if side > 0 else h[m] >= stop):
            x = (min(stop, o[m]) if m > m0 else stop) if side > 0 else (max(stop, o[m]) if m > m0 else stop); return R(x) if half is None else (half + R(x)) / 2
        t = first if mode == "half" else vw[m - 1]
        if half is None and m > m0 - 1 and (h[m] >= t if side > 0 else l[m] <= t) and side * (t / p - 1) > 0:
            if mode == "vwap": return R(t)
            half = R(max(t, o[m]) if m > m0 else t); stop = max(stop, p)
        if half is not None: stop = max(stop, l5[m]) if side > 0 else min(stop, h5[m])
    return R(o[end]) if half is None else (half + R(o[end])) / 2


def five(t, o, h, l, c, v):
    k = (t - 555) // 5; u, s = np.unique(k, return_index=True); e = np.r_[s[1:], len(t)]
    return u, s, e, o[s], np.maximum.reduceat(h, s), np.minimum.reduceat(l, s), c[e - 1], np.add.reduceat(v, s)


def stock(s, q):
    mi = q.index.hour * 60 + q.index.minute; q = q[(mi >= 555) & (mi < 930)]; G = [(k, g) for k, g in q.groupby(q.index.normalize()) if len(g) >= 100]; out = []
    if len(G) < 25: return out
    Y = []
    for d, g in G:
        t = (g.index.hour * 60 + g.index.minute).values; a = [g[x].values for x in "ohlcv"]; cum = np.zeros(376); np.add.at(cum, t - 554, a[4]); Y.append((d, t, a, np.cumsum(cum), five(t, *a)))
    cl = np.array([y[2][3][-1] for y in Y]); hi = np.array([y[2][1].max() for y in Y]); lo = np.array([y[2][2].min() for y in Y]); op = np.array([y[2][0][0] for y in Y]); val = np.array([(y[2][3] * y[2][4]).sum() / 1e7 for y in Y])
    pcl = np.r_[np.nan, cl[:-1]]; tr = np.maximum(hi, pcl) - np.minimum(lo, pcl); gap = op / pcl - 1
    C5 = np.concatenate([y[4][6] for y in Y]); off = np.r_[0, np.cumsum([len(y[4][0]) for y in Y])]; S = pd.Series(C5); ma, sd = S.rolling(20).mean().values, S.rolling(20).std().values; dl = S.diff(); up = dl.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(); dn = (-dl.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean(); rsi = (100 - 100 / (1 + up / dn.replace(0, 1e-9))).values
    for i in range(20, len(Y)):
        if np.abs(gap[i - 19:i + 1]).max() > .22: continue
        d, t, (o, h, l, c, v), cum, (u, s5, e5, O, H, L, C, V) = Y[i]; usual = np.mean([Y[j][3] for j in range(i - 20, i)], axis=0); atr = np.nanmean(tr[i - 14:i] / pcl[i - 14:i]); turn = val[i - 20:i].mean()
        if turn < 2: continue
        n, n5 = len(t), len(u); end = min(np.searchsorted(t, 915), n - 1); b5 = np.searchsorted(s5, np.arange(n), side="right") - 1; l5 = np.where(b5 > 0, L[np.maximum(b5 - 1, 0)], -1e9); h5 = np.where(b5 > 0, H[np.maximum(b5 - 1, 0)], 1e9); vw = np.cumsum((h + l + c) / 3 * v) / np.maximum(np.cumsum(v), 1)
        D = dict(o=o, h=h, l=l, c=c, l5=l5, h5=h5, vw=vw, end=end)

        def add(name, side, p, stop, first, m, mode):
            if m >= end or not 565 <= t[m] <= 870: return False
            risk = side * (1 - stop / p)
            if not .002 <= risk <= .04 or (h[m:m + 3] == l[m:m + 3]).all(): return False
            rv = cum[t[m] - 555] / max(usual[t[m] - 555], 1); ap = abs(gap[i]) >= .02 and rv >= 1.5 and atr >= .02 and turn >= 10
            out.append((s, d, name, int(t[m]), side, bool(ap), round(float(rv), 2), round(float(turn), 1), round(risk * 100, 2), walk(side, p, stop, first, m, D, mode))); return True
        # ABCD
        hb = 0; done = False
        for k in range(1, n5 - 1):
            if H[k] > H[hb]: hb = k; continue
            if done or k - hb < 3: continue
            A = L[:hb + 1].min(); B = H[hb]
            if B / A - 1 < .03: continue
            j = hb + 1 + int(np.argmin(L[hb + 1:k + 1])); Cc = L[j]
            if Cc < A + .38 * (B - A): done = True; continue
            if k - j >= 2 and C[k] > O[k] and C[k] < Cc + .6 * (B - Cc):
                m = s5[k + 1]; done = add("ABCD", 1, o[m], Cc * .9995, B, m, "half")
        # bull flags
        for nm, X, lim in (("Bull flag 5-min", (O, H, L, C, V, s5, e5), .02), ("Bull flag 1-min", (o, h, l, c, v, np.arange(n), np.arange(n) + 1), .01)):
            oo, hh, ll, cc, vv, ss, ee = X; N = len(oo); rh = np.maximum.accumulate(hh); av = np.cumsum(vv) / np.arange(1, N + 1); cnt = 0; k = 1
            while k < N - 3 and cnt < 2:
                a = next((a for a in (k, k - 1, k - 2) if a >= 0 and hh[k] >= rh[k] and cc[k] > oo[k] and cc[k] / oo[a] - 1 >= lim and vv[a:k + 1].mean() >= 2 * av[a - 1 if a else 0]), None) if k >= 2 else None
                if a is None: k += 1; continue
                top, base = hh[k], ll[a]; mid = (top + base) / 2; z = k + 1; hit = False
                while z < min(k + 8, N):
                    if z - k > 2:                                                       # at least two flag candles are finished
                        lev = hh[k + 1:z].max() * 1.0002; fl = ll[k + 1:z].min()
                        if hh[z] >= lev:
                            w = np.arange(ss[z], ee[z]); m = int(w[np.argmax(h[w] >= lev)]); p = max(lev, o[m])
                            if lev <= top * 1.0003: hit = add(nm, 1, p, fl * .9995, p + (p - fl * .9995), m, "half")
                            break
                    if ll[z] < mid or hh[z] > top: break
                    z += 1
                cnt += hit; k = max(z, k + 1)
        # reversals
        for side in (1, -1):
            taken = set()
            for k in range(4, n5 - 1):
                g = off[i] + k - 1; body = abs(C[k - 1] - O[k - 1]); rg = H[k - 1] - L[k - 1]
                if rg <= 0: continue
                run = 0; z = k - 2
                while z >= 0 and side * (C[z] - O[z]) < 0: run += 1; z -= 1
                if run < 4 or np.isnan(sd[g]): continue
                band = ma[g] - side * 2 * sd[g]; near = side * ((L[k - 1] if side > 0 else H[k - 1]) - band) <= .15 * 2 * sd[g]
                if not near: continue
                r = min(rsi[max(g - 2, 0):g + 1]) if side > 0 else 100 - max(rsi[max(g - 2, 0):g + 1]); doji = body <= .35 * rg
                lev = H[k - 1] if side > 0 else L[k - 1]
                if not (H[k] > lev if side > 0 else L[k] < lev): continue
                w = np.arange(s5[k], e5[k]); m = int(w[np.argmax(h[w] > lev if side > 0 else l[w] < lev)]); p = max(lev, o[m]) if side > 0 else min(lev, o[m]); ext = l[:m + 1].min() if side > 0 else h[:m + 1].max()
                if side * (vw[m - 1] / p - 1) < .003: continue
                for nm, ok in (("RSI 10 + doji (book)", r < 10 and doji), ("RSI 20 + doji", r < 20 and doji), ("RSI 30 + doji", r < 30 and doji), ("RSI 20, any candle", r < 20)):
                    nm = ("Bottom" if side > 0 else "Top") + " reversal, " + nm
                    if ok and nm not in taken and add(nm, side, p, ext * (1 - side * .0005), None, m, "vwap"): taken.add(nm)
    return out


def st(r):
    n = len(r)
    if n < 10: return dict(n=n)
    f = lambda x: round(float(x[x > 0].sum() / max(-x[x <= 0].sum(), 1e-9)), 2); q = r - COST
    return dict(n=n, win=round(float((q > 0).mean() * 100), 1), avg=round(float(q.mean()), 3), pf=f(q), pf_free=f(r), gross=round(float(r.mean()), 3), aw=round(float(q[q > 0].mean()), 2), al=round(float(q[q <= 0].mean()), 2))


def run(D, src=None):
    E, n = [], 0
    for s, q in (src or files()): E += stock(s, q); n += 1; print(n, s, len(E), flush=True) if n % 20 == 0 else None
    T = pd.DataFrame(E, columns="s d name t side ap rv turn risk r".split()); H = T.d < "2026-07-01"; R = dict(stocks=n, first=str(T.d.min())[:10], last=str(T.d.max())[:10], tests={})
    for nm in sorted(T.name.unique()):
        A = T.name == nm; R["tests"][nm] = {lab: dict(all=st(T.r[A & w]), first=st(T.r[A & w & H]), second=st(T.r[A & w & ~H])) for lab, w in (("every stock", T.turn > 0), ("Alpha Predators", T.ap), ("10cr+", T.turn >= 10), ("volume 3x+", (T.rv >= 3) & (T.turn >= 10)), ("before 11:00", (T.t < 660) & (T.turn >= 10)))}
        R["tests"][nm]["risk"] = round(float(T.risk[A].median()), 2)
    return R
