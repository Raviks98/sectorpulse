"""Frozen after the train years of combo.py (2020 to 2022) and before the later years were opened for it.
RUN:   Daily A-Grade breakouts, the dashboard's stop kept, no 2R target and no time limit: sold at the next open after a close under the 50-day average. Best Weekly Leaders score first, 20 places, no market exit.
SPLIT: half the money in Weekly Leaders and half in RUN, started equal and left alone.
Pass marks fixed now, on 2023 to Dec 2026: RUN must beat the same breakouts sold by the dashboard's plan on profit factor and on yearly return.
SPLIT must have a smaller worst fall than Weekly Leaders alone while keeping at least 90% of its yearly return.
The later years of both parents have been seen before, so this is a weaker test than the ones for Weekly Leaders."""
import numpy as np, pandas as pd
import combo as K, rotate as Q, swing as S


def curve(e):
    y = (e.index[-1] - e.index[0]).days / 365.25
    yr = e.groupby(e.index.year).last()
    return dict(cagr=round(float(((e.iloc[-1] / 1) ** (1 / y) - 1) * 100), 1), dd=round(float((1 - e / e.cummax()).max() * 100), 1), end=round(float(e.iloc[-1]), 3),
                yr={str(k): round(float((v / b - 1) * 100), 1) for k, v, b in zip(yr.index, yr.values, np.r_[1., yr.values[:-1]])})


def run(D):
    sig, info, mix, rk, on, ok, week = K.setup(D)
    one, wk = [x for x in sig if x[2] == "1d"], [x for x in sig if x[2] == "1w"]
    R = {"signals": info}
    for nm, a, b in (("2023-Dec 25", "2023-01-01", "2025-12-17"), ("last year", "2025-12-18", "2100-01-01"), ("2023-Dec 26", "2023-01-01", "2100-01-01"), ("2024-Dec 26", "2024-01-01", "2100-01-01")):
        E = {}

        def put(k, z):
            tr, eq, inv = z
            E[k] = eq
            R[f"{nm} | {k}"] = S.stats(tr, eq) | dict(inv=round(inv * 100), end=round(float(eq.iloc[-1]), 3))
            return tr
        put("Daily A-Grade, dashboard plan", K.sim(D, one, mix.values, rk, on, 0, 0, "plan", a, b))
        tr = put("RUN", K.sim(D, one, mix.values, rk, on, 0, 0, "ma50", a, b))
        if nm == "2023-Dec 26":
            keep = tr
        put("RUN, costs 0.8%", K.sim(D, one, mix.values, rk, on, 0, 0, "ma50", a, b, cost=.008))
        put("Weekly A-Grade, dashboard plan", K.sim(D, wk, mix.values, rk, on, 0, 0, "plan", a, b))
        put("Weekly Leaders", Q.sim(D, ok, week, mix, on, 20, 0, "exit", a, b))
        R[f"{nm} | SPLIT"] = curve((E["RUN"] + E["Weekly Leaders"]) / 2)
        R[f"{nm} | for comparison: half Leaders, half Weekly A-Grade plan"] = curve((E["Weekly A-Grade, dashboard plan"] + E["Weekly Leaders"]) / 2)
        R[f"{nm} | average stock"] = S.bench(D, a, b)
        m = pd.DataFrame({k: v.resample("ME").last().pct_change() for k, v in E.items()}).corr()
        R[f"{nm} | monthly link RUN and Leaders"] = round(float(m.loc["RUN", "Weekly Leaders"]), 2)
        z = []
        for k in range(8):                                              # which breakouts get the free places: luck of the draw
            sc = np.random.default_rng(k).random(D["c"].shape)
            z.append([S.stats(*K.sim(D, one, sc, rk, on, 0, 0, x, a, b)[:2]) for x in ("ma50", "plan")])
        for i, x in enumerate(("RUN", "plan")):
            R[f"{nm} | {x}, places filled at random (8 draws)"] = {q: round(float(np.mean([v[i][q] for v in z])), 2) for q in ("win", "pf", "cagr", "dd")} | dict(low=min(v[i]["cagr"] for v in z), high=max(v[i]["cagr"] for v in z))
    idx, sym = D["c"].index, D["c"].columns
    R["trades"] = [[str(idx[t[0]].date()), sym[t[1]], str(idx[t[2]].date()), round(float(t[5]), 2), round(float(t[6]), 2), round(float(t[3]) * 100, 2), t[4], int(t[2] - t[0])] for t in keep]
    return R
