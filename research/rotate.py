"""Round two, train years only: weekly rotation into the strongest stocks, and what lowers its falls.
Settings fixed before running, all combinations shown, judged by the average effect of each setting and not by the best cell:
  score   ram = 6-month return over its volatility; smooth = the same, times how steady the climb was (up days minus down days); mix = average rank of ram, 12-month return over volatility and closeness to the 250-day high
  slots   10 or 20 equal positions
  stop    first stop 2.5 usual ranges under the entry, or none
  market  none; block = no new buying while the average stock is under its 100-day average; exit = also sell everything
Sold when a stock leaves the top fifth by its score. Checked every day, bought after the last close of the week."""
import json, pathlib
import numpy as np, pandas as pd
import swing as S

COST = .004


def scores(D):
    c, r, el = D["c"], D["r"], D["elig"]
    sd = r.rolling(126, min_periods=100).std()
    ram = (c.shift(5) / c.shift(126) - 1) / sd
    steady = ((r > 0).astype(float) - (r < 0).astype(float)).rolling(126, min_periods=100).mean()
    y1 = (c.shift(21) / c.shift(250) - 1) / r.rolling(250, min_periods=200).std()
    near = c / c.rolling(250, min_periods=200).max()
    pr = lambda x: x.where(el).rank(axis=1, pct=True)
    return dict(ram=ram, smooth=ram.clip(lower=0) * (steady.clip(lower=0) + .02), mix=(pr(ram) + pr(y1) + pr(near)) / 3)


def sim(D, ok, week, score, on, slots, stop, market, start, end, cost=COST, delay=0):
    idx = D["c"].index
    o, h, l, c = (D[k].values for k in ("o", "h", "l", "c"))
    cl, a, bad = D["c"].ffill(limit=30).values, D["atr"].values, D["bad"].values
    sc = score.values
    rk = score.where(D["elig"]).rank(axis=1, pct=True).values
    okv = ok.values
    T0, T1 = idx.searchsorted(pd.Timestamp(start)), idx.searchsorted(pd.Timestamp(end), side="right")
    cash, pos, out, eq, inv = 1.0, {}, [], [], []
    for t in range(T0, T1):
        off = market == "exit" and t > T0 and not on[t - 1]
        for s in list(pos):
            p = pos[s]
            tr = np.isfinite(o[t, s]) and h[t, s] > l[t, s]
            if bad[t, s]:
                px, why = cl[t - 1, s], "data"
            elif (p["go"] or off) and tr:
                px, why = o[t, s], "market" if off and not p["go"] else "rank"
            elif stop and tr and l[t, s] <= p["stop"]:
                px, why = min(p["stop"], o[t, s]), "stop"
            else:
                continue
            cash += p["n"] * px * (1 - cost / 2)
            out.append((p["t"], s, t, px / p["e"] - 1 - cost, why, p["e"], px))
            del pos[s]
        w0 = t - 1 - delay
        if w0 >= T0 - 1 and w0 >= 0 and week[w0] and (market == "none" or on[t - 1]):
            j = np.flatnonzero(okv[w0] & np.isfinite(sc[w0]) & (rk[w0] >= .8))
            j = j[np.argsort(-sc[w0][j])][:slots]
            eqv = cash + sum(p["n"] * cl[t - 1, q] for q, p in pos.items())
            for s in j:
                if len(pos) >= slots:
                    break
                if s in pos or bad[t, s] or not np.isfinite(o[t, s]) or not h[t, s] > l[t, s]:
                    continue
                w = min(eqv / slots, cash)
                if w < eqv / slots * .5:
                    break
                e = o[t, s]
                q = dict(e=e, n=w * (1 - cost / 2) / e, t=t, stop=e * (1 - 2.5 * a[t - 1, s]), go=False)
                cash -= w
                if stop and l[t, s] <= q["stop"]:
                    cash += q["n"] * q["stop"] * (1 - cost / 2)
                    out.append((t, s, t, q["stop"] / e - 1 - cost, "stop", e, q["stop"]))
                else:
                    pos[s] = q
        for s, p in pos.items():
            if np.isfinite(c[t, s]):
                p["go"] = p["go"] or not rk[t, s] >= .8
        v = sum(p["n"] * cl[t, s] for s, p in pos.items())
        eq.append(cash + v)
        inv.append(v / (cash + v))
    for s, p in pos.items():
        out.append((p["t"], s, T1 - 1, cl[T1 - 1, s] / p["e"] - 1 - cost, "open", p["e"], cl[T1 - 1, s]))
    return out, pd.Series(eq, index=idx[T0:T1]), float(np.mean(inv))


def ready(D):
    _, X = S.prep(D)
    c = D["c"]
    wk = np.asarray(c.index.isocalendar().week, dtype=int)
    week = np.r_[wk[1:] != wk[:-1], True]
    ok = X["base"] & (c > D["ma200"])
    return ok, week, X["on"]


def one(D, *a, **k):
    tr, eq, inv = sim(D, *a, **k)
    return S.stats(tr, eq) | dict(inv=round(inv * 100))


def run(D):
    a, b = S.PERIOD[json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())["show"]]
    ok, week, on = ready(D)
    SC = scores(D)
    R, rows = {"average stock, bought and held": S.bench(D, a, b)}, []
    for sc in SC:
        for n in (10, 20):
            for st in (1, 0):
                for m in ("none", "block", "exit"):
                    q = one(D, ok, week, SC[sc], on, n, st, m, a, b)
                    R[f"{sc} | {n} | {'stop' if st else 'no stop'} | {m}"] = q
                    rows.append(dict(score=sc, slots=n, stop=st, market=m, **{k: q.get(k) for k in ("win", "pf", "avg", "cagr", "dd")}))
    F = pd.DataFrame(rows)
    for k in ("score", "slots", "stop", "market"):
        for v, g in F.groupby(k):
            R[f"AVERAGE {k} = {v}"] = {x: round(float(g[x].mean()), 2) for x in ("win", "pf", "avg", "cagr", "dd")}
    for m in ("none", "exit"):
        z = []
        for k in range(8):
            rnd = pd.DataFrame(np.random.default_rng(k).random(D["c"].shape), index=D["c"].index, columns=D["c"].columns).rolling(30, min_periods=1).mean()
            z.append(one(D, ok, week, rnd, on, 20, 0, m, a, b))
        R[f"RANDOM weekly rotation, market {m}"] = {x: round(float(np.mean([q[x] for q in z])), 2) for x in ("n", "win", "pf", "avg", "cagr", "dd")}
    return R
