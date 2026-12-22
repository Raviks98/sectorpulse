"""Swing strategies that let winners run. Every entry, exit and setting was written down before any result was seen.
Signal at the close, buy at the next open, 10 equal slots, at most 3 new a day, 0.4% cost per round trip, first stop 2.5 usual daily ranges under the entry
(hit intraday: sold at the stop, or at the open if it opened lower). Exit signals at a close are sold at the next open.
Entries: gap     = a jump of one usual range or more at the open on 2.5 times normal volume, closing strong (news or results), stock above its 50-day average
         high    = first new 250-day high in 20 days, RS 90 or more, volume 1.5 times normal
         pull    = RS 90 or more leader dips to its 20-day average, then closes above the day before's high
         quiet   = RS 90 or more, within 10% of its high, range has shrunk to 70%, closes above its 10-day high
         rotate  = once a week, the 10 strongest by return for the risk taken; sold when it leaves the top fifth
Exits:   ma20, ma50 = close under that average; trail = close 3 usual ranges under the highest close since entry
Market filter: on = buy only while the average stock is above its own 100-day average."""
import json, pathlib
import numpy as np, pandas as pd

SLOTS, NEW, COST = 10, 3, .004


def prep(D):
    c, o, h, l, v, r = (D[k] for k in ("c", "o", "h", "l", "v", "r"))
    a = D["atr"]
    X = dict(ma50=c.rolling(50, min_periods=45).mean(), hi=c.rolling(250, min_periods=200).max())
    vr = v / v.rolling(50, min_periods=35).mean().shift(1)
    idx = (1 + D["ew"]).cumprod()
    on = idx > idx.rolling(100, min_periods=80).mean()
    pc = c.shift(1)
    clv = (c - l) / (h - l).where(h > l)
    near = sum((((c / pc - 1) * 100 >= b - .35) & ((c / pc - 1) * 100 <= b + .06)).astype(int) for b in (5, 10, 20)) > 0
    ok = D["elig"] & ~D["bad"] & (h > l) & ~(near & (c >= h * .999))          # closes locked at the upper circuit are left alone
    rs = D["rs"]
    newhi = c >= X["hi"]
    E = {}
    E["gap"] = (ok & ((o / pc - 1) >= a.shift(1)) & (c >= o * .995) & (clv >= .6) & (vr >= 2.5) & (c > X["ma50"]), vr)
    E["high"] = (ok & newhi & ~(newhi.astype(float).shift(1).rolling(20).max() > 0) & (rs >= 90) & (vr >= 1.5), rs)
    touch = (l <= D["ma20"] * 1.01).astype(float).rolling(3).max() > 0
    E["pull"] = (ok & (rs >= 90) & (c > X["ma50"]) & (X["ma50"] > D["ma200"]) & touch & (c > h.shift(1)) & (c > D["ma20"]), rs)
    tr = (h - l) / c
    E["quiet"] = (ok & (rs >= 90) & (c >= X["hi"] * .9) & (tr.rolling(10).mean().shift(1) <= .7 * tr.rolling(50, min_periods=40).mean().shift(1)) & (c > h.rolling(10).max().shift(1)), rs)
    ram = (c.shift(5) / c.shift(126) - 1) / r.rolling(126, min_periods=100).std()
    q = ram.where(D["elig"]).rank(axis=1, pct=True)
    wk = np.asarray(c.index.isocalendar().week, dtype=int)
    last = pd.DataFrame(np.repeat(np.r_[wk[1:] != wk[:-1], True][:, None], c.shape[1], 1), index=c.index, columns=c.columns)
    E["rotate"] = (ok & last & (ram.where(ok).rank(axis=1, ascending=False) <= 10) & (c > D["ma200"]), ram)
    X["rank"] = q
    X["base"] = ok & (c > X["ma50"])
    X["on"] = on.values
    return E, X


def sim(D, E, X, entry, ex, filt, start, end):
    idx = D["c"].index
    o, h, l, c = (D[k].values for k in ("o", "h", "l", "c"))
    cl = D["c"].ffill(limit=30).values
    a, bad = D["atr"].values, D["bad"].values
    sig, sc = E[entry][0].values, E[entry][1].values
    ma20, ma50, rk, on = D["ma20"].values, X["ma50"].values, X["rank"].values, X["on"]
    T0, T1 = idx.searchsorted(pd.Timestamp(start)), idx.searchsorted(pd.Timestamp(end), side="right")
    cash, pos, out, eq = 1.0, {}, [], []
    for t in range(T0, T1):
        for s in list(pos):                                                 # exits decided last night
            p = pos[s]
            if bad[t, s]:                                                   # split or bad print: leave at the last good price
                px, why = cl[t - 1, s], "data"
            elif p["go"] and np.isfinite(o[t, s]) and h[t, s] > l[t, s]:
                px, why = o[t, s], "exit"
            elif np.isfinite(l[t, s]) and l[t, s] <= p["stop"] and h[t, s] > l[t, s]:
                px, why = min(p["stop"], o[t, s]), "stop"
            else:
                continue
            cash += p["n"] * px * (1 - COST / 2)
            out.append((p["t"], s, t, (px / p["e"] - 1) - COST, why))
            del pos[s]
        if t > T0 and (not filt or on[t - 1]):
            j = np.flatnonzero(sig[t - 1] & np.isfinite(sc[t - 1]))
            k = 0
            for s in j[np.argsort(-sc[t - 1][j])]:
                if len(pos) >= SLOTS or k >= (NEW if entry != "rotate" else SLOTS):
                    break
                if s in pos or bad[t, s] or not np.isfinite(o[t, s]) or not h[t, s] > l[t, s]:
                    continue
                eqv = cash + sum(p["n"] * cl[t - 1, q] for q, p in pos.items())
                w = min(eqv / SLOTS, cash)
                if w < eqv / SLOTS * .5:
                    break
                e = o[t, s]
                pos[s] = dict(e=e, n=w * (1 - COST / 2) / e, t=t, stop=e * (1 - 2.5 * a[t - 1, s]), top=e, go=False)
                cash -= w
                k += 1
                if l[t, s] <= pos[s]["stop"]:                               # stopped on the first day
                    px = pos[s]["stop"]
                    cash += pos[s]["n"] * px * (1 - COST / 2)
                    out.append((t, s, t, px / e - 1 - COST, "stop"))
                    del pos[s]
        for s, p in pos.items():
            if not np.isfinite(c[t, s]):
                continue
            p["top"] = max(p["top"], c[t, s])
            if entry == "rotate":
                p["go"] = p["go"] or not rk[t, s] >= .8
            elif ex == "ma20":
                p["go"] = p["go"] or c[t, s] < ma20[t, s]
            elif ex == "ma50":
                p["go"] = p["go"] or c[t, s] < ma50[t, s]
            else:
                p["go"] = p["go"] or c[t, s] < p["top"] * (1 - 3 * a[t, s])
        eq.append(cash + sum(p["n"] * cl[t, s] for s, p in pos.items()))
    for s, p in pos.items():
        out.append((p["t"], s, T1 - 1, cl[T1 - 1, s] / p["e"] - 1 - COST, "open"))
    return out, pd.Series(eq, index=idx[T0:T1])


def stats(tr, eq):
    if len(tr) < 15:
        return dict(n=len(tr))
    x = np.array([t[3] for t in tr]) * 100
    w, ls = x[x > 0], x[x <= 0]
    y = (eq.index[-1] - eq.index[0]).days / 365.25
    top = np.sort(x)[::-1]
    yr = eq.groupby(eq.index.year).last()
    base = np.r_[1.0, yr.values[:-1]]
    return dict(n=len(x), win=round(float((x > 0).mean() * 100), 1), pf=round(float(w.sum() / max(1e-9, -ls.sum())), 2), avg=round(float(x.mean()), 2), aw=round(float(w.mean()), 1), al=round(float(ls.mean()), 1),
                hold=round(float(np.mean([t[2] - t[0] for t in tr])), 0), cagr=round(float((eq.iloc[-1] ** (1 / y) - 1) * 100), 1), dd=round(float((1 - eq / eq.cummax()).max() * 100), 1),
                no5=round(float(x.sum() - top[:5].sum()), 0), tot=round(float(x.sum()), 0), yr={str(k): round(float((v / b - 1) * 100), 1) for k, v, b in zip(yr.index, yr.values, base)})


def bench(D, start, end):
    e = (1 + D["ew"][(D["ew"].index >= start) & (D["ew"].index <= end)]).cumprod()
    y = (e.index[-1] - e.index[0]).days / 365.25
    return dict(cagr=round(float((e.iloc[-1] ** (1 / y) - 1) * 100), 1), dd=round(float((1 - e / e.cummax()).max() * 100), 1))


PERIOD = dict(train=("2018-01-01", "2022-12-31"), check=("2023-01-01", "2025-12-17"), final=("2025-12-18", "2100-01-01"))


def run(D):
    st = json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())
    a, b = PERIOD[st["show"]]
    E, X = prep(D)
    R = {"average stock, bought and held": bench(D, a, b)}
    for en in E:
        for ex in (("rank",) if en == "rotate" else ("ma20", "ma50", "trail")):
            for f in (0, 1):
                R[f"{en} | {ex} | filter {'on' if f else 'off'}"] = stats(*sim(D, E, X, en, ex, f, a, b))
    R.update(control(D, X, a, b))
    return R


def control(D, X, a, b, seeds=8):
    """The same exits and slots with random liquid stocks above their 50-day average: what the market alone gives."""
    R, shape = {}, D["c"].shape
    for ex in ("ma20", "ma50", "trail"):
        for f in (0, 1):
            z = []
            for k in range(seeds):
                sc = pd.DataFrame(np.random.default_rng(k).random(shape), index=D["c"].index, columns=D["c"].columns)
                z.append(stats(*sim(D, {"random": (X["base"], sc)}, X, "random", ex, f, a, b)))
            R[f"RANDOM | {ex} | filter {'on' if f else 'off'}"] = {k: round(float(np.mean([q[k] for q in z])), 2) for k in ("n", "win", "pf", "avg", "aw", "al", "hold", "cagr", "dd")} | dict(best_pf=max(q["pf"] for q in z), best_cagr=max(q["cagr"] for q in z))
    return R
