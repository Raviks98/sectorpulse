"""FROZEN SWING RULE, written after the train years and before 2023 was opened.
Once a week, after the last close: rank liquid stocks by the average of three ranks (6-month return over volatility, 12-month return over volatility, closeness to the 250-day high).
Buy the 20 strongest at the next open, equal amounts, only stocks above their 50-day and 200-day averages and not locked at the upper circuit. Sell at the next open when a stock leaves the top fifth.
Sell everything and stay in cash while the average stock is under its 100-day average. No tight stop.
Pass mark, fixed now: profit factor 1.5 or more after 0.4% costs, worst fall 30% or less, yearly return above the random control with the same exits, and still positive without the 5 best trades.
All other lines are stress tests of the same rule, not choices."""
import json, pathlib
import numpy as np, pandas as pd
import rotate as Q, swing as S


def run(D):
    a, b = S.PERIOD[json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())["show"]]
    ok, week, on = Q.ready(D)
    mix = Q.scores(D)["mix"]
    go = lambda ok_=ok, slots=20, stop=0, market="exit", **k: Q.one(D, ok_, week, mix, on, slots, stop, market, a, b, **k)
    R = {"FROZEN RULE": go(), "average stock, bought and held": S.bench(D, a, b), "costs 0.8%": go(cost=.008), "bought a day later": go(delay=1), "50 crore or more": go(ok & (D["val"] >= 50)), "20 crore or more": go(ok & (D["val"] >= 20)),
         "same, 10 positions": go(slots=10), "same, never leaving the market": go(market="none"), "same, with a stop": go(stop=1)}
    z = []
    for k in range(12):
        rnd = pd.DataFrame(np.random.default_rng(k).random(D["c"].shape), index=D["c"].index, columns=D["c"].columns).rolling(30, min_periods=1).mean()
        z.append(Q.one(D, ok, week, rnd, on, 20, 0, "exit", a, b))
    R["RANDOM stocks, same exits (average of 12)"] = {x: round(float(np.mean([q[x] for q in z])), 2) for x in ("n", "win", "pf", "avg", "cagr", "dd")} | dict(best_pf=max(q["pf"] for q in z), best_cagr=max(q["cagr"] for q in z))
    R["days in the market, %"] = round(float(pd.Series(on, index=D["c"].index)[a:b].mean() * 100))
    return R
