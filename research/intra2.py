"""Intraday idea search, stage 2: how much is left when the trade is entered by hand after the open. Real 5-minute prices from Angel One (read-only); only derived percentages are saved.
Sets, all known by 9:15: relief = fell one usual range or more yesterday and opens half a range or more higher; hot = a leader (RS 80+, above the 200-day average) opening 0.75 range or more higher;
dip = an oversold leader (2-day RSI under 10) opening half a range or more lower. 20 crore or more a day. The 5 largest gaps of each set a day.
stage.json: show train = 2020 to 2022, final = from 2023."""
import json, pathlib, random, sys, time
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "backend"))
AT = ("09:15", "09:20", "09:25", "09:30", "09:45", "10:15", "11:15")


def events(D):
    c, a = D["c"], D["atr"]
    y = lambda x: x.shift(1)
    B = lambda x: y(x).fillna(False).astype(bool)
    pc, ya = y(c), y(a)
    r1 = D["r"] / a.shift(1)
    lead = (D["rs"] >= 80) & (c > D["ma200"])
    ok = B(D["elig"]) & (y(D["val"]) >= 20) & ~D["bad"] & ~y(D["bad"]).fillna(True).astype(bool) & (D["h"] > D["l"]) & D["o"].notna()
    gap = (D["o"] / pc - 1) / ya
    S = {"relief": ok & B(r1 <= -1) & (gap >= .5), "hot": ok & B(lead) & (gap >= .75), "dip": ok & B(lead & (D["rsi2"] < 10)) & (gap <= -.5)}
    E = {}
    for k, m in S.items():
        t, s = np.nonzero(m.values)
        d = pd.DataFrame(dict(t=t, s=s, g=gap.values[t, s]))
        d["k"] = d.g.abs()
        for r in d.sort_values("k", ascending=False).groupby("t").head(5).itertuples():
            E.setdefault((r.t, r.s), dict(gap=round(float(r.g), 2), sets=[]))["sets"].append(k)
    return E


def run(D):
    import angel_data as A, reclaim_data as RD
    st = json.loads((ROOT / "stage.json").read_text())
    lo, hi = (("2020-01-01", "2022-12-31") if st["show"] == "train" else ("2023-01-01", "2100"))
    idx, cols, c, o, a = D["c"].index, D["c"].columns, D["c"].values, D["o"].values, D["atr"].values
    E = {k: v for k, v in events(D).items() if pd.Timestamp(lo) <= idx[k[0]] <= pd.Timestamp(hi)}
    uni, api, pc = RD.load_universe(), A.login(), RD.Pacer(base=0.36, top=1.5)
    keys = list(E)
    random.Random(7).shuffle(keys)
    rows, err, t0 = [], {}, time.time()
    for n, (t, s) in enumerate(keys):
        if time.time() - t0 > 60 * float(st.get("minutes", 70)):
            break
        sym, d = cols[s], idx[t].date()
        if sym not in uni:
            err["not in the stock list"] = err.get("not in the stock list", 0) + 1
            continue
        try:
            b = RD.candles5(api, uni[sym], f"{d} 09:15", f"{d} 15:30", pc, waits=(0, 1, 4))
        except Exception as e:
            err[str(e)[:60]] = err.get(str(e)[:60], 0) + 1
            continue
        T = {x[0][11:16]: i for i, x in enumerate(b)}
        if len(b) < 60 or b[0][0][11:16] != "09:15" or "15:15" not in T:
            err["thin"] = err.get("thin", 0) + 1
            continue
        k = b[0][1] / o[t, s]
        P0 = c[t - 1, s] * (1.0 if abs(k - 1) < .03 else k)                     # last close on this feed's scale
        e = T["15:15"]
        q = dict(day=str(d), sym=sym, **E[(t, s)], rng=round(float(a[t - 1, s] * 100), 3), m5=round(float(D["m5"].iloc[t - 1] * 100), 2), daily=round(float((c[t, s] / o[t, s] - 1) * 100), 2), e={})
        for w in AT:
            if w not in T:
                continue
            i = T[w]
            p = b[i][1]
            q["e"][w] = [round((p / P0 - 1) * 100, 3), round((b[e][1] / p - 1) * 100, 3), round((max(x[2] for x in b[i:e]) / p - 1) * 100, 3), round((min(x[3] for x in b[i:e]) / p - 1) * 100, 3)]
        i5 = T.get("09:20", 1)
        q["bar1"] = [round((b[0][k2] / b[0][1] - 1) * 100, 3) for k2 in (2, 3, 4)]
        rows.append(q)
        if n % 200 == 199:
            print(n + 1, len(rows), round(time.time() - t0), "s", flush=True)
    print(len(E), len(rows), err, round(time.time() - t0))
    return dict(events=len(E), used=len(rows), seconds=round(time.time() - t0), errors=err, rows=rows)
