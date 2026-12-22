"""Reporting only: every trade of the frozen MAIN rule and the totals for all three periods. Nothing is chosen here."""
import numpy as np, pandas as pd
import frozen, probe


def run(D):
    G = frozen.base(D)
    q = G[G["lead"] & G.weak]
    d = probe.pick(q, "neg").copy()
    d["net"] = d.fill - .2
    d["part"] = np.where(d.day <= "2022-12-31", "Learn", np.where(d.day < "2025-12-18", "Check", "Final"))
    R = {"unseen (check + final)": probe.st(d[d.part != "Learn"], .2, "fill"), "all": probe.st(d, .2, "fill")}
    for p in ("Learn", "Check", "Final"):
        x = d[d.part == p]
        R[p] = probe.st(x, .2, "fill")
        a = q[(q.day <= "2022-12-31") if p == "Learn" else ((q.day > "2022-12-31") & (q.day < "2025-12-18")) if p == "Check" else (q.day >= "2025-12-18")]
        R[p + " every fill"] = probe.st(a, .2, "fill")
    u = d[d.part != "Learn"].sort_values("day")
    e = u.net.cumsum()
    s = m = 0
    for v in u.net:
        s = s + 1 if v <= 0 else 0
        m = max(m, s)
    R["unseen dip"], R["unseen losing run"] = round(float((e.cummax() - e).max()), 1), m
    R["biggest loss, win"] = [round(float(d.net.min()), 2), round(float(d.net.max()), 2)]
    R["trades"] = [[str(r.day.date()), r.sym, r.part, round(r.pc, 2), round(r.pc * (1 - .75 * r.a), 2), round(r.o, 2), round(r.pc if r.h >= r.pc else r.c, 2), "Gap filled" if r.h >= r.pc else "End of day", round(float(r.net), 2), round((r.o / r.pc - 1) * 100, 2), round(r.rs), round(r.m5, 2), int(r.band)] for r in d.itertuples()]
    last = D["c"].index[-1]
    R["market now"] = [str(last.date()), round(float(D["m5"].iloc[-1] * 100), 2), round(D["cut25"] * 100, 2), int((D["elig"] & (D["rs"] >= 80) & (D["c"] > D["ma200"]) & (D["val"] >= 20)).iloc[-1].sum())]
    R["weak days share"] = {str(y): round(float(v), 2) for y, v in (D["m5"] <= D["cut25"]).groupby(D["m5"].index.year).mean().items()}
    return R
