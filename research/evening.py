"""Question of 22 Dec 2026: Dawn Auction when the stocks must be chosen the evening before, because the opening gaps cannot be seen in time.
For every morning the switch was on: each leader's place in the evening list under each ranking (fixed before looking), and the result of every leader that opened at or under its limit.
Bought at the auction price, sold at the last close if reached, otherwise at the day end, 0.2% costs. Daily bars up to 2022, real one-minute prices from Angel One from 2023 (the days of result_40 are reused)."""
import json, pathlib, sys
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "backend"))
import frozen, late, panel


def run(D):
    import angel_data as A, reclaim_data as RD
    c, idx = D["c"], D["c"].index
    fr = {s: pd.DataFrame(dict(open=D["o"][s], high=D["h"][s], low=D["l"][s], close=c[s], volume=D["v"][s])).dropna() for s in c.columns}
    score = panel.build({s: f for s, f in fr.items() if len(f) > 1})["score"].reindex(index=idx, columns=c.columns)
    F = dict(rs=D["rs"], value=D["val"], range=D["atr"], day1=c / c.shift(1) - 1, day5=c / c.shift(5) - 1, score=score, high=c / c.rolling(250, min_periods=200).max(), above200=c / D["ma200"] - 1,
             fall1=(c / c.shift(1) - 1) / D["atr"], fall5=(c / c.shift(5) - 1) / D["atr"], price=c)
    lead = D["elig"] & ~D["bad"] & (D["rs"] >= 80) & (c > D["ma200"]) & (D["val"] >= 20)
    G = frozen.base(D)
    G = G[G["lead"] & G.weak]
    old = {(r["day"], r["sym"]): r for r in json.loads((ROOT / "result_40_late.json").read_text())["rows"]}
    uni, api, pc = RD.load_universe(), A.login(), RD.Pacer(base=0.4, top=2.0)
    days, rows, err = [], [], {}
    pos = {d: i for i, d in enumerate(idx)}
    on = D["m5"] <= D["cut25"]
    for i in range(260, len(idx)):
        if on.iloc[i - 1]:
            days.append([str(idx[i].date()), int(lead.iloc[i - 1].sum())])
    ranks = {}
    for r in G.sort_values("day", ascending=False).itertuples():
        t = pos[r.day] - 1
        if t not in ranks:
            ok = lead.iloc[t]
            ranks[t] = {k: v.iloc[t][ok].rank(ascending=False, method="first") for k, v in F.items()}
        d = str(r.day.date())
        q = dict(day=d, sym=r.sym, depth=round(-float(r.gap), 3), gap=round((r.o / r.pc - 1) * 100, 2), daily=round(float(r.fill) - .2, 3), rank={k: int(v[r.sym]) for k, v in ranks[t].items() if r.sym in v.index and np.isfinite(v[r.sym])})
        if d >= "2023":
            x = old.get((d, r.sym))
            if x:
                q["real"], q["min"] = x["auction"][1], x.get("915 average")
            elif r.sym in uni:
                try:
                    b = late.minutes(api, uni[r.sym], r.day.date(), pc)
                    if len(b) >= 200 and b[0][0] == "09:15":
                        k = b[0][1] / r.o
                        goal = r.pc * (1.0 if abs(k - 1) < .03 else k)
                        px = b[0][1]
                        q["real"] = round(((goal if any(y[2] >= goal for y in b) else b[-1][4]) / px - 1) * 100 - .2, 3) if px < goal else None
                    else:
                        err["thin"] = err.get("thin", 0) + 1
                except Exception as e:
                    err[str(e)] = err.get(str(e), 0) + 1
            else:
                err["not in the stock list"] = err.get("not in the stock list", 0) + 1
        rows.append(q)
    print(len(days), len(rows), err)
    return dict(days=days, errors=err, rows=rows)
