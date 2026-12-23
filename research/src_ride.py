"""Results Riders: buy the stocks the market really rewarded for their quarterly results, hold them through the quarter.
Decided at the close of the session after the results meeting, bought at the next open. run() loads only sessions before 2023."""
import json, time
import numpy as np, pandas as pd
import src_events as V, src_panel as S

BASE = dict(x=4.0, dr=2.0, near=.97, val=5.0, exit="60", slots=20, cost=.4, late=0, rank="dr", rupees=0)


def events(W, rows):
    ix, cols = W["c"].index, W["c"].columns
    pos, ren, n = {s: i for i, s in enumerate(cols)}, S.renames(), len(ix)
    last = ix[-1]
    M = set()
    for b in rows:
        if "result" not in ((b["bm_purpose"] or "") + " " + (b["bm_desc"] or "")).lower():
            continue
        s = ren.get(b["bm_symbol"], b["bm_symbol"])
        d = pd.to_datetime(b["bm_date"], format="%d-%b-%Y", errors="coerce")
        if s in pos and pd.notna(d) and d <= last:
            M.add((int(ix.searchsorted(d)), pos[s]))
    el, cf, mk = W["el"].values, W["cf"].values, W["mkt"].values
    v20 = W["v20"].values
    dv2, dv0 = W["dv"].fillna(0).rolling(2).sum().values / 2, W["dv"].fillna(0).rolling(20).median().values
    near = (W["cf"] / W["hi"]).values
    X = []
    for m, j in sorted(M):
        t = m + 1
        if m < 3 or t >= n or not cf[m - 1, j] > 0:
            continue
        X.append((t, m, j, (cf[t, j] / cf[m - 1, j] - 1 - ((1 + mk[m]) * (1 + mk[t]) - 1)) * 100, dv2[t, j] / max(dv0[m - 1, j], .05), near[t, j], v20[m - 1, j], bool(el[m - 1, j])))
    return pd.DataFrame(X, columns=["t", "m", "j", "x", "dr", "near", "v", "el"])


def sim(W, X, p, t0, t1=None, trades=False):
    p = dict(BASE, **p)
    o, h, l, c, cf = (W[k].values for k in ("o", "h", "l", "c", "cf"))
    r, ix, cols = W["r"].values, W["c"].index, W["c"].columns
    n = t1 or len(ix)
    lastday = np.where(W["c"].notna().values, np.arange(len(ix))[:, None], -1).max(axis=0)
    ma50 = W["ma50"]
    q = X[X.el & (X.v >= p["val"]) & (X.x >= p["x"]) & (X.dr >= p["dr"]) & (X.near >= p["near"])]
    sig = {}
    for z in q.sort_values(p["rank"], ascending=False).itertuples():
        sig.setdefault(z.t + 1 + p["late"], []).append((z.j, z.x, z.dr))
    nxt = {}
    for z in X.sort_values("t").itertuples():
        nxt.setdefault(z.j, []).append((z.t, z.m, z.x))
    cash, H, eq, T, inv, miss = 1.0, {}, [], [], [], 0
    C = p["cost"] / 200
    for t in range(t0, n):
        val0 = cash + sum(a["q"] * cf[t - 1, j] for j, a in H.items())
        for j in list(H):
            a = H[j]
            if t > lastday[j] and t - lastday[j] >= 15:
                px, why = cf[t, j] * .8, "stopped trading"
            elif a["go"] and o[t, j] > 0 and not (h[t, j] == l[t, j] and r[t, j] < -.018):
                px, why = o[t, j], a["go"]
            else:
                continue
            cash += a["q"] * px * (1 - C)
            T.append((str(ix[a["t"]].date()), str(ix[t].date()), cols[j], round((px * (1 - C) / (a["p"] * (1 + C)) - 1) * 100, 2), t - a["t"], why, a["q"] * (px * (1 - C) - a["p"] * (1 + C)) / val0 * 100))
            del H[j]
        for j, x, dr in sig.get(t, []):
            if j in H:
                H[j]["t2"] = t; continue
            if len(H) >= p["slots"]:
                miss += 1; continue
            if not o[t, j] > 0 or (h[t, j] == l[t, j] and r[t, j] > .018):
                miss += 1; continue
            m = min(val0 / p["slots"], cash / (1 + C))
            if m < val0 / p["slots"] / 2:
                miss += 1; continue
            qty = m / o[t, j]
            if p["rupees"]:                                          # whole shares only, and 15.34 rupees for every delivery sale
                raw = W["raw"].values[t, j] * o[t, j] / c[t, j] if c[t, j] > 0 else 0
                k = np.floor(m * p["rupees"] / raw) if raw > 0 else 0
                if k < 1:
                    miss += 1; continue
                m = k * raw / p["rupees"]; qty = m / o[t, j]; cash -= 15.34 / p["rupees"]
            H[j] = dict(t=t, t2=t, p=o[t, j], q=qty, go=None); cash -= m * (1 + C)
        for j, a in H.items():
            e = p["exit"]
            if a["go"] or t < a["t"]:
                continue
            if e.isdigit():
                a["go"] = "time" if t - a["t2"] + 1 >= int(e) else None
            else:
                for (tt, mm, xx) in nxt.get(j, []):
                    if tt == t and tt > a["t"] + 5 and e.startswith("next") and xx < float(e[4:]):
                        a["go"] = "weak results"
                    if mm == t + 2 and mm > a["t"] + 5 and e == "before":
                        a["go"] = "before results"
                if e == "before" and t - a["t"] >= 75 or e.startswith("next") and t - a["t2"] >= 90:
                    a["go"] = "time"
                if e == "ma50" and cf[t, j] < ma50[t, j]:
                    a["go"] = "under 50d"
        v = cash + sum(a["q"] * cf[t, j] for j, a in H.items())
        eq.append(v); inv.append(1 - cash / v)
    E = pd.Series(eq, ix[t0:n])
    P = np.array([x[3] for x in T]) if T else np.array([0.])
    g, b = P[P > 0].sum(), -P[P <= 0].sum()
    yrs = (E.index[-1] - E.index[0]).days / 365.25
    ye = E.groupby(E.index.year).last(); y0 = ye.shift(1).fillna(1.0)
    out = dict(n=len(T), win=round(float((P > 0).mean() * 100), 1), avg=round(float(P.mean()), 2), pf=round(float(g / max(b, 1e-9)), 2), aw=round(float(P[P > 0].mean()), 1) if g else None, al=round(float(P[P <= 0].mean()), 1) if b else None,
               days=round(float(np.mean([x[4] for x in T])), 0) if T else None, cagr=round(float((E.iloc[-1] ** (1 / yrs) - 1) * 100), 1), dd=round(float((1 - E / E.cummax().clip(lower=1)).max() * 100), 1), inv=round(float(np.mean(inv) * 100), 0),
               miss=miss, yr={int(y): round(float((ye[y] / y0[y] - 1) * 100), 1) for y in ye.index})
    if trades:
        out["trades"] = T; out["curve"] = [(str(d.date()), round(float(v), 4)) for d, v in E.iloc[::5].items()]; out["open"] = [(cols[j], str(ix[a["t"]].date()), round((cf[n - 1, j] / a["p"] - 1) * 100, 1)) for j, a in H.items()]
    return out


GRID = [("base", {})] + [(f"exit {e}", dict(exit=e)) for e in ("20", "40", "80", "ma50", "before", "next0", "next-3")] + [(f"jump {x}%+", dict(x=x)) for x in (2, 3, 6)] + [(f"delivery {d}x+", dict(dr=d)) for d in (0, 1.5, 3)] \
    + [(f"within {round((1 - a) * 100)}% of the high", dict(near=a)) for a in (0, .9, .95, .99)] + [(f"value {v}+ crore", dict(val=v)) for v in (10, 20)] + [(f"{s} places", dict(slots=s)) for s in (10, 15, 30)] \
    + [("one day late", dict(late=1)), ("five days late", dict(late=5)), ("double costs", dict(cost=.8)), ("rank by jump", dict(rank="x"))]


def load(upto):
    rows, _ = V.board()
    W = S.prepare(S.build(upto)); W["ma50"] = W["cf"].rolling(50, min_periods=30).mean().values
    return W, events(W, rows)


def run(D):
    W, X = load(S.LOCK)
    t0 = W["c"].index.searchsorted(pd.Timestamp("2018-01-01"))
    mk = (1 + W["mkt"].iloc[t0:]).cumprod()
    R = dict(events=len(X), market=dict(cagr=round(float((mk.iloc[-1] ** (1 / 5) - 1) * 100), 1), dd=round(float((1 - mk / mk.cummax()).max() * 100), 1)), sims={})
    for k, p in GRID:
        R["sims"][k] = sim(W, X, p, t0)
        if k != "base" and k.startswith("exit"):
            R["sims"][k + ", 10+ crore"] = sim(W, X, dict(p, val=10), t0)
    return R
