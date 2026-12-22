"""One look at the final year for the frozen swing rule, plus the trade list of the unseen years and one unbroken run. Nothing is chosen here."""
import pandas as pd, numpy as np
import swing_frozen as F, rotate as Q, swing as S


def run(D):
    R = {"FINAL " + k: v for k, v in F.run(D).items()}
    ok, week, on = Q.ready(D)
    mix = Q.scores(D)["mix"]
    idx, sym = D["c"].index, D["c"].columns
    for nm, a in (("unseen 2023 to Dec 2026", "2023-01-01"), ("whole 2018 to Dec 2026", "2018-01-01")):
        tr, eq, inv = Q.sim(D, ok, week, mix, on, 20, 0, "exit", a, "2100-01-01")
        R[nm] = S.stats(tr, eq) | dict(inv=round(inv * 100), end=round(float(eq.iloc[-1]), 3))
        R[nm + ", average stock"] = S.bench(D, a, "2100-01-01")
        x = np.array([t[3] * 100 for t in tr])
        R[nm + ", before charges"] = dict(pf=round(float((x + .4)[x > -.4].sum() / -(x + .4)[x <= -.4].sum()), 2), win=round(float((x > -.4).mean() * 100), 1))
        k = m = 0
        for t in sorted(tr, key=lambda t: t[2]):
            k = k + 1 if t[3] <= 0 else 0
            m = max(m, k)
        R[nm + ", longest losing run"] = m
        if a == "2023-01-01":
            R["trades"] = [[str(idx[t[0]].date()), sym[t[1]], str(idx[t[2]].date()), round(t[5], 2), round(float(t[6]), 2), round(t[3] * 100, 2), t[4], t[2] - t[0]] for t in tr]
            R["equity"] = [[str(d.date()), round(float(v), 4)] for d, v in eq.resample("ME").last().items()]
    R["market now"] = [str(idx[-1].date()), bool(on[-1])]
    r = mix.where(ok).iloc[-1].dropna().sort_values(ascending=False).head(20)
    R["top 20 now"] = [[s, round(float(D["c"][s].iloc[-1]), 2), round(float(v) * 100)] for s, v in r.items()]
    return R
