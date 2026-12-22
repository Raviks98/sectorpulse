"""Third stage: the gap-down leader on real 5-minute candles. Entries and exits below were fixed before the candles were looked at.
Entries: auction = first candle's open; 920 = open of the second candle; 920green = the same, only if the first candle closed above its open;
         break = first trade above the first candle's high, up to 10:00; 930 = open of the 9:30 candle.
Exits:   close = open of the 15:15 candle; stop = same with a stop one usual daily range under the entry; fill = sell when the gap is filled (last close), else 15:15."""
import json, os, pathlib
import numpy as np, pandas as pd
import leaders_lab as L, probe, fetch5

ENTRIES, EXITS = ("auction", "920", "920green", "break", "930"), ("close", "stop", "fill")


def one(b, pc, a, entry, exit_):
    """(net-of-nothing % result, entry time) or None. b: candles [time, o, h, l, c, v] of the day, first one 09:15"""
    t = [x[0][-5:] for x in b]
    if t[0] != "09:15" or "15:15" not in t:
        return None
    if entry == "auction":
        i, px = 0, b[0][1]
    elif entry in ("920", "920green"):
        if t[1] != "09:20" or (entry == "920green" and not b[0][4] > b[0][1]):
            return None
        i, px = 1, b[1][1]
    elif entry == "930":
        if "09:30" not in t:
            return None
        i = t.index("09:30"); px = b[i][1]
    else:
        hi = b[0][2]
        i = next((k for k in range(1, len(b)) if t[k] < "10:00" and b[k][2] > hi), None)
        if i is None:
            return None
        px = max(hi * 1.0005, b[i][1])
    if not px > 0:
        return None
    e = t.index("15:15")
    stop = px * (1 - a) if exit_ == "stop" else None
    goal = pc if exit_ == "fill" and px < pc * 0.999 else None
    for k in range(i, e):
        if stop and b[k][3] <= stop:
            return (min(stop, b[k][1]) if k > i else stop) / px * 100 - 100, t[i]
        if goal and b[k][2] >= goal and (k > i or entry != "break"):
            return (max(goal, b[k][1]) if k > i else goal) / px * 100 - 100, t[i]
    return b[e][1] / px * 100 - 100, t[i]


def frame(D):
    G = fetch5.signals(D)
    S = json.loads(fetch5.STORE.read_text())
    rows = []
    for r in G.itertuples():
        b = S.get(f"{r.sym}|{r.day.date()}")
        if not b:
            continue
        p = [x for x in b if x[0] == "prev"]
        b = [x for x in b if x[0] != "prev"]
        if len(b) < 50 or not p or b[0][0][-5:] != "09:15":
            continue
        k = p[0][4] / r.pc                                   # Angel One and Yahoo can differ by a later split
        d = dict(day=r.day, sym=r.sym, rs=r.rs, a=r.a, ygap=r.gap, m5=r.m5, mg=r.mg, val=r.val, pday=r.pday, scale=k, apc=p[0][4], ao=b[0][1],
                 gap=(b[0][1] / p[0][4] - 1) / r.a, odiff=(b[0][1] / k / r.o - 1) * 100, flow=b[0][1] <= b[0][3] * 1.0005, v1=b[0][4] * b[0][5] / 1e7)
        for en in ENTRIES:
            for ex in EXITS:
                q = one(b, p[0][4], r.a, en, ex)
                d[en + "|" + ex] = q[0] if q else np.nan
        rows.append(d)
    return pd.DataFrame(rows)


def run(D):
    show = json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())["show"]
    F = frame(D)
    lo, hi = dict(train=("2000", "2022-12-31"), check=("2023-01-01", "2025-12-17"), final=("2025-12-18", "2100"))[show]
    F = F[(F.day >= lo) & (F.day <= hi)]
    cut = D["cut25"] * 100
    R = {"candles": len(F), "Yahoo open against real open, % (5, 25, 50, 75, 95th)": [round(float(x), 2) for x in np.percentile(F.odiff, [5, 25, 50, 75, 95])],
         "real gap still 0.5 or more (share)": round(float((F.gap <= -.5).mean()), 3), "real gap still 0.75 where Yahoo said 0.75": round(float((F[F.ygap <= -.75].gap <= -.75).mean()), 3),
         "first candle traded value, crore (median)": round(float(F.v1.median()), 2)}
    F["neg"] = -F.gap
    F = F[F.gap <= -.5]
    for g in (.5, .75, 1):
        for reg in ("any", "weak"):
            q = F[(F.gap <= -g) & ((F.m5 <= cut) | (reg == "any"))]
            for en in ENTRIES:
                for ex in EXITS:
                    k = en + "|" + ex
                    d = q[q[k].notna()]
                    R[f"gap {g} {reg:4s} {k}"] = probe.st(probe.pick(d, "neg"), .2, k)
    return R
