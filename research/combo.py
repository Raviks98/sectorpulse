"""Third question: do A-Grade breakouts get better with what made Weekly Leaders work? Options fixed before running, all shown, judged by average effects.
  signals daily A-Grade, weekly A-Grade, or both (from the dashboard's own Results Lab table)
  leaders off, or only stocks in the top fifth of the Weekly Leaders score on the signal day
  market  off, or no buying and sell everything while the average stock is under its 100-day average
  exit    plan = the dashboard's stop, 2R target and time limit; ma50 = its stop, then a close under the 50-day average; rank = its stop, then leaving the top fifth (leaders only)
Bought at the next open, 20 equal places, best score first, 0.4% costs, closes locked at the upper circuit skipped."""
import json, pathlib
import numpy as np, pandas as pd
import rotate as Q, swing as S

ROOT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
COST, SLOTS = .004, 20


def signals(D):
    bt, tb = (json.loads((ROOT / f).read_text())["tf"] for f in ("backtest.json", "backtest_trades.json"))
    names = {"1d": "A-Grade rule: either of the two above", "1w": "(the Weekly A-Grade rule)"}
    idx, col = D["c"].index, {s: i for i, s in enumerate(D["c"].columns)}
    c, h, pc = D["c"].values, D["h"].values, D["c"].shift(1).values
    out, info = [], {}
    for tf in ("1d", "1w"):
        row = [r for s in bt[tf]["sections"] for r in s["rows"] if r["name"].endswith(names[tf])][0]
        t = tb[tf]
        k = {x: i for i, x in enumerate(t["cols"])}
        n = used = 0
        for r in t["rows"]:
            if not int(r[k["mask"]], 16) >> row["k"] & 1:
                continue
            n += 1
            i, s = idx.searchsorted(pd.Timestamp(r[k["date"]]), side="right") - 1, col.get(r[k["symbol"]])
            if s is None or i < 0 or (pd.Timestamp(r[k["date"]]) - idx[i]).days > 5 or not np.isfinite(c[i, s]) or i + 1 >= len(idx):
                continue
            ch = (c[i, s] / pc[i, s] - 1) * 100
            if c[i, s] >= h[i, s] * .9995 and any(b - .35 <= ch <= b + .06 for b in (5, 10, 20)):
                continue
            used += 1
            out.append((i, s, tf, r[k["stop"]] / r[k["entry"]]))
        assert n == row["n"], (tf, n, row["n"])
        info[tf] = [n, used]
    return out, info


def sim(D, sig, score, rk, on, leaders, market, ex, start, end, cost=COST, slots=SLOTS):
    idx = D["c"].index
    o, h, l, c = (D[k].values for k in ("o", "h", "l", "c"))
    cl, bad, ma50 = D["c"].ffill().values, D["bad"].values, D["c"].rolling(50, min_periods=45).mean().values
    T0, T1 = idx.searchsorted(pd.Timestamp(start)), idx.searchsorted(pd.Timestamp(end), side="right")
    day = {}
    for i, s, tf, sf in sig:
        if not leaders or rk[i, s] >= .8:
            day.setdefault(i, {})[s] = (tf, sf)
    cash, pos, out, eq, inv = 1.0, {}, [], [], []
    for t in range(T0, T1):
        off = market and t > T0 and not on[t - 1]
        for s in list(pos):
            p = pos[s]
            tr = np.isfinite(o[t, s]) and h[t, s] > l[t, s]
            if bad[t, s]:
                px, why = cl[t - 1, s], "data"
            elif (p["go"] or off) and tr:
                px, why = o[t, s], "exit" if p["go"] else "market"
            elif tr and l[t, s] <= p["stop"]:
                px, why = min(p["stop"], o[t, s]), "stop"
            elif tr and ex == "plan" and h[t, s] >= p["goal"]:
                px, why = max(p["goal"], o[t, s]), "target"
            else:
                continue
            cash += p["n"] * px * (1 - cost / 2)
            out.append((p["t"], s, t, px / p["e"] - 1 - cost, why, p["e"], px))
            del pos[s]
        if t > T0 and not off and t - 1 in day:
            C = sorted(day[t - 1].items(), key=lambda x: -np.nan_to_num(score[t - 1, x[0]], nan=-9))
            eqv = cash + sum(p["n"] * cl[t - 1, q] for q, p in pos.items())
            for s, (tf, sf) in C:
                if len(pos) >= slots:
                    break
                if s in pos or bad[t, s] or not np.isfinite(o[t, s]) or not h[t, s] > l[t, s]:
                    continue
                w = min(eqv / slots, cash)
                e, st = o[t, s], c[t - 1, s] * sf
                goal = c[t - 1, s] + 2 * (c[t - 1, s] - st)
                if w < eqv / slots * .5 or e <= st or e >= goal:
                    continue
                q = dict(e=e, n=w * (1 - cost / 2) / e, t=t, stop=st, goal=goal, lim=t + (60 if tf == "1d" else 126), go=False)
                cash -= w
                if l[t, s] <= st:
                    cash += q["n"] * st * (1 - cost / 2)
                    out.append((t, s, t, st / e - 1 - cost, "stop", e, st))
                else:
                    pos[s] = q
        for s, p in pos.items():
            if not np.isfinite(c[t, s]):
                continue
            p["go"] = p["go"] or (t >= p["lim"] if ex == "plan" else c[t, s] < ma50[t, s] if ex == "ma50" else not rk[t, s] >= .8)
        v = sum(p["n"] * cl[t, s] for s, p in pos.items())
        eq.append(cash + v)
        inv.append(v / (cash + v))
    for s, p in pos.items():
        out.append((p["t"], s, T1 - 1, cl[T1 - 1, s] / p["e"] - 1 - cost, "open", p["e"], cl[T1 - 1, s]))
    return out, pd.Series(eq, index=idx[T0:T1]), float(np.mean(inv))


def setup(D):
    ok, week, on = Q.ready(D)
    mix = Q.scores(D)["mix"]
    sig, info = signals(D)
    return sig, info, mix, mix.where(D["elig"]).rank(axis=1, pct=True).values, on, ok, week


def grid():
    for tf in ("1d", "1w", "both"):
        for m in (0, 1):
            for ld, ex in ((0, "plan"), (0, "ma50"), (1, "plan"), (1, "ma50"), (1, "rank")):
                yield tf, ld, m, ex


def run(D):
    a, b = S.PERIOD[json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())["show"]]
    if a < "2020":
        a = "2020-01-01"                                 # weekly signals begin in November 2019, so all start together
    sig, info, mix, rk, on, ok, week = setup(D)
    R, rows = {"signals in the table, usable": info, "average stock, bought and held": S.bench(D, a, b), "Weekly Leaders, same years": Q.one(D, ok, week, mix, on, 20, 0, "exit", a, b)}, []
    for tf, ld, m, ex in grid():
        g = [x for x in sig if tf == "both" or x[2] == tf]
        tr, eq, inv = sim(D, g, mix.values, rk, on, ld, m, ex, a, b)
        q = S.stats(tr, eq) | dict(inv=round(inv * 100))
        R[f"{tf:4s} | {'leaders' if ld else 'all    '} | {'market' if m else 'no mkt'} | {ex}"] = q
        rows.append(dict(signals=tf, leaders=ld, market=m, exit=ex, **{k: q.get(k) for k in ("win", "pf", "cagr", "dd")}))
    F = pd.DataFrame(rows)
    P = F[F.exit != "rank"]
    for k in ("signals", "leaders", "market"):
        for v, g in P.groupby(k):
            R[f"AVERAGE {k} = {v}"] = {x: round(float(g[x].mean()), 2) for x in ("win", "pf", "cagr", "dd")}
    for v, g in F[F.leaders == 1].groupby("exit"):
        R[f"AVERAGE exit = {v} (leaders)"] = {x: round(float(g[x].mean()), 2) for x in ("win", "pf", "cagr", "dd")}
    return R
