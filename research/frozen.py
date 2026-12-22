"""THE FROZEN RULE ("Dawn Auction"), written after the train years and before the check years were opened.
Before the open, list the leaders: RS 80 or more, above the 200-day average, 20 crore or more traded a day, price 50 or more.
Leave a buy limit in the opening auction (9:00 to 9:08) at: last close x (1 - 0.75 x usual daily range). Filled at the auction price when the stock opens at or under it.
MAIN: only when the average stock's last 5 days are at or under the cut learned on train. WIDE: any market.
Sell when the gap is filled (last close is reached), otherwise at the end of the day. At most 5 a day, deepest gap first.
Pass mark, fixed now: win 55 or more, profit factor 1.6 or more after 0.2% costs, still positive without the 3 best days.
Everything after MAIN and WIDE is a stress test of the same trades, not another rule to choose from.
The opening price of the day is known to match Angel One's (stage 4), and a sale at the last close needs only the day's high, so daily bars are enough here."""
import json, pathlib
import numpy as np, pandas as pd
import probe


def base(D):
    G, _, _ = probe.tables(D)
    G = G[G.gap <= -.75].copy()
    G["lead"] = (G.rs >= 80) & (G.up > 0)
    G["weak"] = G.m5 <= D["cut25"] * 100
    G["fill"] = np.where(G.h >= G.pc, G.pc / G.o - 1, G.c / G.o - 1) * 100
    G["close"] = (G.c / G.o - 1) * 100
    G["fill_late"] = np.where(G.h >= G.pc * 1.002, G.pc / G.o - 1, G.c / G.o - 1) * 100       # the target must be passed by 0.2%, not just touched
    G["neg"] = -G.gap
    G["band"] = (((G.o / G.pc - 1) * 100 + 5).abs() < .12) | (((G.o / G.pc - 1) * 100 + 10).abs() < .12)
    return G


def run(D):
    show = json.loads((pathlib.Path(__file__).parent / "stage.json").read_text())["show"]
    lo, hi = dict(train=("2000", "2022-12-31"), check=("2023-01-01", "2025-12-17"), final=("2025-12-18", "2100"))[show]
    G = base(D)
    G = G[(G.day >= lo) & (G.day <= hi)]
    L_ = G[G["lead"]]
    R = {}
    for nm, q in (("MAIN", L_[L_.weak]), ("WIDE", L_)):
        d = probe.pick(q, "neg")
        R[nm] = probe.st(d, .2, "fill")
        R[nm + " sold at the close instead"] = probe.st(d, .2, "close")
        R[nm + " target must be passed by 0.2%"] = probe.st(d, .2, "fill_late")
        for c in (.3, .5):
            R[f"{nm} costs {c}%"] = probe.st(d, c, "fill")
        R[nm + " every fill, no cap of 5"] = probe.st(q, .2, "fill")
        R[nm + " opens at a 5 or 10% band removed"] = probe.st(d[~d.band], .2, "fill")
        R[nm + " 50 crore or more"] = probe.st(probe.pick(q[q.val >= 50], "neg"), .2, "fill")
        R[nm + " one trade a day, deepest"] = probe.st(probe.pick(q, "neg", 1), .2, "fill")
        m = d.groupby("day").fill.mean() - .2
        R[nm + " day average, % of days up"] = round(float((m > 0).mean() * 100), 1)
        R[nm + " by month"] = {str(k): [int(len(x)), round(float((x - .2).sum()), 1)] for k, x in d.groupby(d.day.dt.to_period("M")).fill}
    for a, b in ((0, 50), (50, 80)):
        q = G[(G.rs >= a) & (G.rs < b) & G.weak]
        R[f"compare: other stocks, RS {a} to {b}, weak market"] = probe.st(probe.pick(q, "neg"), .2, "fill")
    o, c, el = D["o"], D["c"], D["elig"].shift(1).fillna(False).astype(bool)
    mk = ((c / o - 1).where(el)).mean(axis=1) * 100
    days = probe.pick(L_[L_.weak], "neg").day.unique()
    R["compare: average stock, open to close, on MAIN days"] = round(float(mk.reindex(days).mean()), 3)
    R["last days"] = [[str(r.day.date()), r.sym, round(r.gap, 2), round(float(r.fill), 2)] for r in probe.pick(L_, "neg").tail(15).itertuples()]
    return R
