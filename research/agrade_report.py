"""Reporting only: the trades behind the line "Daily A-Grade, dashboard plan" for 2023 to Dec 2026. Nothing is chosen here."""
import pandas as pd
import combo as K, swing as S


def run(D):
    sig, info, mix, rk, on, ok, week = K.setup(D)
    tr, eq, inv = K.sim(D, [x for x in sig if x[2] == "1d"], mix.values, rk, on, 0, 0, "plan", "2023-01-01", "2100-01-01")
    idx, sym = D["c"].index, D["c"].columns
    m = eq.resample("ME").last()
    return {"stats": S.stats(tr, eq) | dict(inv=round(inv * 100), end=round(float(eq.iloc[-1]), 3)), "months": [[str(d.date()), round(float(v), 4)] for d, v in m.items()],
            "signals": sum(1 for x in sig if x[2] == "1d" and idx[x[0]] >= pd.Timestamp("2023-01-01")),
            "trades": [[str(idx[t[0]].date()), sym[t[1]], str(idx[t[2]].date()), round(float(t[5]), 2), round(float(t[6]), 2), round(float(t[3]) * 100, 2), t[4], int(t[2] - t[0])] for t in tr]}
