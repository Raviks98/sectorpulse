"""Sell-side Intraday Reversal with ONE variant: a protective stop at the morning high. A test only; nothing here is on the dashboard.

Same rule as reversal_short_bt.py (strong week by the train-day limit, stock up 1 unit or more since the open at 10:15, short at the open of the 10:15 bar,
buy back at the open of the 15:15 bar, 0.18% costs). The one change: the short is bought back early if any 5-minute bar reaches the highest high of the
9:15 to 10:10 bars. The buy-back is at that level, or at the bar's open if it opened above it. A gap above the stop on the entry bar costs only the costs.
Printed beside it: the same trades with no stop, and a few nearby settings, so the stop's effect is visible.
Input : dhan_out5/abcd_5m.parquet.   Output: docs/data/reversal_short_stop.json.   Educational use only. Past results do not promise future results.
"""
import datetime as dt
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_short_bt as SB  # noqa: E402

DECISION = SB.DECISION


def cover(o, h, j, ex, stop):
    """Walk the bars from the entry bar j. Stopped when a bar's high reaches the stop: bought back at the stop, or at that bar's open if it opened above it.
    Otherwise bought back at the open of bar ex (15:15). Returns (price, stopped)."""
    for k in range(j, ex):
        if np.isfinite(h[k]) and h[k] >= stop:
            op = o[k]
            return (float(op) if np.isfinite(op) and op > stop else float(stop)), True
    return float(o[ex]), False


def run(F, A, mask, cut):
    si, di = np.nonzero(mask)
    out = {"train": ([], [], [], [], []), "test": ([], [], [], [], [])}
    for a, d in zip(si, di):
        o, h = A["o"][a, d], A["h"][a, d]
        ent = float(o[DECISION])
        stop = float(np.nanmax(h[:DECISION]))
        px, hit = cover(o, h, DECISION, L.EXIT, stop)
        part = out["train" if d < cut else "test"]
        part[0].append((ent - px) / ent - L.COST)                 # with stop
        part[1].append((ent - float(o[L.EXIT])) / ent - L.COST)   # same trade, no stop
        part[2].append(d)
        part[3].append(1.0 if hit else 0.0)
        part[4].append((stop - ent) / ent * 100)
    res = {}
    for k, (n1, n0, ds, hits, risks) in out.items():
        di_ = np.array(ds, int)
        e = dict(stop=SB.summarize(np.array(n1), di_) if n1 else dict(trades=0), nostop=SB.summarize(np.array(n0), di_) if n0 else dict(trades=0))
        if n1:
            e["stop"]["stopped_pct"] = round(float(np.mean(hits)) * 100, 1)
            e["stop"]["avg_risk_pct"] = round(float(np.mean(risks)), 2)
        res[k] = e
    return res


def main():
    t0 = time.time()
    f = L.DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    syms, days, A = L.build(df)
    del df
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    F = L.features(A, valid, avgval, prevc, dvol, cumv, DECISION)
    s, _ = RL.market_series(F, A, {}, days, DECISION)
    t5 = s["trend5"]
    tr = np.zeros(len(days), bool)
    tr[:cut] = True
    up, dn, hi, lo = RL.regime_masks(t5, tr)
    fin = np.isfinite(t5)
    grid = []
    for key, label, rg in (("top_quarter", "Strong week: top quarter of train days (the rule)", up), ("any", "Any day (no week filter)", fin)):
        for zc in (1.0, 1.25, 1.5):
            e = dict(regime=key, label=label, z=zc)
            e.update(run(F, A, SB.pick(F, rg, zc, "short"), cut))
            grid.append(e)
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
               first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10],
               per_trade=SB.PER, cost_pct=L.COST * 100, regime_cut_top_quarter_pct=round(hi * 100, 3), grid=grid,
               note="Stop = the highest high of the 9:15 to 10:10 bars. Hit when a 5-minute bar's high reaches it. Same trades with and without the stop.")
    (L.OUT / "reversal_short_stop.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    for e in grid:
        for part in ("train", "test"):
            a, b = e[part]["stop"], e[part]["nostop"]
            print(e["regime"], e["z"], part, "STOP", a.get("trades"), a.get("win_rate"), a.get("pf"), a.get("avg_net_pct"), a.get("day_t"), "stopped", a.get("stopped_pct"), "risk", a.get("avg_risk_pct"),
                  "| NOSTOP", b.get("win_rate"), b.get("pf"), b.get("avg_net_pct"), "worst", a.get("worst_trade_pct"))
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
