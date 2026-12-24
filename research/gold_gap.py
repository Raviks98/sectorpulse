"""Follow the 9:00 opening gap. The rule was fixed on 24 Dec 2026 after seeing silver up to Aug 2015 and gold up to 2022, BEFORE any later silver was downloaded.
Gap = 9:00 price against yesterday's 23:15 price, at least 0.2 x the 14-day average range (the same 0.2 as gold_sell.py, no other value tried).
Gap up: buy at 9:00, sell at 23:15. Gap down: sell at 9:00, buy back at 23:15. The test is silver from Sep 2015 to 2022.
Pass marks: profit factor 1.2 or more, t 1.5 or more, more good years than bad, still above zero at twice the cost, and still above zero when bought at 9:15 instead of 9:00. 2023-26 is opened only if all are met."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import gold_data as G, gold_lab as A


def st(x):
    x = x.dropna(); n = len(x)
    if n < 10: return dict(n=n)
    y = x.groupby(x.index.year).sum(); c = x.cumsum(); l = -x[x <= 0].sum()
    return dict(n=n, win=round(float((x > 0).mean()) * 100, 1), avg=round(float(x.mean()) * 100, 3), pf=round(float(x[x > 0].sum() / l), 2), t=round(float(x.mean() / x.std() * n ** .5), 2), dd=round(float((c.cummax().clip(lower=0) - c).max()) * 100, 1), years={int(k): round(float(v) * 100, 1) for k, v in y.items()})


def run(D):
    out = dict(data={}, res={}); stop = time.time() + 60 * 68; X = {s: G.fetch(s, "2026-12-23", stop) for s in ("XAGUSD", "XAUUSD")}
    for s, (x, i) in X.items():
        T, y = A.table(x); hm = y.index.hour * 100 + y.index.minute; T["p915"] = y[hm == 915].set_index("d").o; pc = T.c.shift(); g = (T.p900 - pc) / T.atr.shift(); cost = A.COST[s]
        fresh = pd.Series(T.index, T.index).diff().dt.days <= 4; out["data"][s] = dict(i, bars=len(x), days={int(k): int(v) for k, v in T.groupby(T.index.year).size().items()})
        P = dict(seen=(T.index < "2015-09-01"), test=(T.index >= "2015-09-01") & (T.index < "2023-01-01")) if s == "XAGUSD" else dict(seen=T.index < "2018-01-01", test=(T.index >= "2018-01-01") & (T.index < "2023-01-01")); R = {}
        for nm, side, k in (("buy after gap up", 1, g >= .2), ("sell after gap down", -1, g <= -.2)):
            for col, k2, tag in (("p900", 1, ""), ("p900", 2, ", twice the cost"), ("p915", 1, ", entered 9:15")):
                r = side * (T.p2315 / T[col] - 1) - cost * k2; R[nm + tag] = {p: st(r[k & fresh & m]) for p, m in P.items()}
        ok = lambda q: q.get("pf", 0) >= 1.2 and q.get("t", 0) >= 1.5 and sum(v > 0 for v in q["years"].values()) > len(q["years"]) / 2
        if i["left"] < 200 or s == "XAUUSD":
            for nm, side, k in (("buy after gap up", 1, g >= .2), ("sell after gap down", -1, g <= -.2)):
                if ok(R[nm]["test"]) and R[nm + ", twice the cost"]["test"].get("avg", -1) > 0 and R[nm + ", entered 9:15"]["test"].get("avg", -1) > 0: R[nm + " FINAL 2023-26"] = st((side * (T.p2315 / T.p900 - 1) - cost)[k & fresh & (T.index >= "2023-01-01")])
        out["res"][s] = R
    return out
