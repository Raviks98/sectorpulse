"""Holding-period check for the Intraday Reversal buy side. A test only; nothing here is on the dashboard.

Question: the live rule buys at the 10:15 bar open and sells at 15:15 the same day. What would the SAME trades have done if kept for 3 days, 1 week, 2 weeks or 1 month?
Trades: exactly the trades of reversal_replay.py (weak-week days only, down 1 unit since the open at 10:15). Two cohorts: every qualifier, and the live top 10 a day.
For each holding period (counted in trading days after the entry day: 3, 5, 10, 21), measured from the entry price (the 10:15 open):
  * average move at the end (close of day d+H), gross and after the replay's 0.18% costs; share of trades up at the end;
  * average BEST move in our favour on the way (highest price reached), and average WORST dip against us (lowest price reached), from daily highs and lows;
  * the same move for the average liquid stock bought at the same moment on the same days (the market drift), and our excess over it.
Same-day exit at 15:15 (the live rule) is shown for comparison. Trades without a full window in the data are left out of that horizon (counts shown).
Train and test parts as in the lab. Holding overnight is not the paper test: it adds gap risk, margin or delivery rules and different costs, which are not modelled here.
In-sample to the lab data; few independent weak-week episodes. Educational use only.
Input: dhan_out5/abcd_5m.parquet.   Output: docs/data/reversal_hold.json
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
import reversal_replay as RR  # noqa: E402

HORIZONS = (3, 5, 10, 21)
LABEL = {0: "same day 15:15 (live rule)", 3: "3 days", 5: "1 week (5 days)", 10: "2 weeks (10 days)", 21: "1 month (21 days)"}


def daily(A):
    """Daily close, high, low per stock and day (NaN when the day has no bars)."""
    with np.errstate(all="ignore"):
        hi = np.nanmax(A["h"], axis=2)
        lo = np.nanmin(A["l"], axis=2)
    c = A["c"]
    last = np.full(c.shape[:2], np.nan)
    for k in range(c.shape[2] - 1, -1, -1):
        m = np.isnan(last) & np.isfinite(c[:, :, k])
        last[m] = c[:, :, k][m]
    return last, hi, lo


def pct(x):
    return None if not len(x) else round(float(np.mean(x) * 100), 3)


def stats(rows, H, cost):
    x = [r for r in rows if r.get(H) is not None]
    if not x:
        return dict(trades=0)
    end = np.array([r[H]["end"] for r in x])
    ex = np.array([r[H]["end"] - r[H]["base"] for r in x])
    return dict(trades=len(x), days=len({r["date"] for r in x}), avg_move_pct=pct(end), avg_net_pct=pct(end - cost), up_at_end_pct=round(float((end > 0).mean() * 100), 1),
                avg_best_pct=pct([r[H]["best"] for r in x]), avg_worst_dip_pct=pct([r[H]["worst"] for r in x]),
                market_same_days_pct=pct([r[H]["base"] for r in x]), excess_over_market_pct=pct(ex), excess_up_pct=round(float((ex > 0).mean() * 100), 1))


def analyze(syms, days, A, valid, avgval, prevc, dvol, cumv):
    cut = int(len(days) * L.TRAIN_SHARE)
    rows, meta = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    D = len(days)
    close, hi, lo = daily(A)
    ent = A["o"][:, :, RR.DECISION]
    F = L.features(A, valid, avgval, prevc, dvol, cumv, RR.DECISION)
    elig = F["elig"]
    sidx = {s: i for i, s in enumerate(syms)}
    didx = {str(d)[:10]: i for i, d in enumerate(days)}
    with np.errstate(all="ignore"):
        late_hi = np.nanmax(np.where(np.arange(A["h"].shape[2]) >= RR.DECISION, A["h"], np.nan), axis=2)
        late_lo = np.nanmin(np.where(np.arange(A["l"].shape[2]) >= RR.DECISION, A["l"], np.nan), axis=2)
    base = {}
    for H in HORIZONS:
        b = np.full(D, np.nan)
        for d in range(D - H):
            r = close[:, d + H] / ent[:, d] - 1
            m = elig[:, d] & np.isfinite(r)
            if m.sum() >= 50:
                b[d] = float(np.mean(r[m]))
        base[H] = b
    b0 = np.full(D, np.nan)
    for d in range(D):
        r = A["o"][:, d, L.EXIT] / ent[:, d] - 1
        m = elig[:, d] & np.isfinite(r)
        if m.sum() >= 50:
            b0[d] = float(np.mean(r[m]))
    base[0] = b0
    for r in rows:
        s, d = sidx[r["symbol"]], didx[r["date"]]
        e = float(ent[s, d])
        r[0] = dict(end=float(A["o"][s, d, L.EXIT]) / e - 1, base=float(b0[d]) if np.isfinite(b0[d]) else 0.0, best=float(late_hi[s, d]) / e - 1, worst=float(late_lo[s, d]) / e - 1)
        for H in HORIZONS:
            if d + H >= D or not np.isfinite(close[s, d + H]) or not np.isfinite(base[H][d]):
                r[H] = None
                continue
            hh = np.nanmax(np.r_[late_hi[s, d], hi[s, d + 1:d + H + 1]])
            ll = np.nanmin(np.r_[late_lo[s, d], lo[s, d + 1:d + H + 1]])
            r[H] = dict(end=float(close[s, d + H]) / e - 1, base=float(base[H][d]), best=float(hh) / e - 1, worst=float(ll) / e - 1)
    res = dict(first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], trades=len(rows), cost_pct=L.COST * 100,
               matches_lab=bool(sum(1 for r in rows if r["part"] == "train") == RR.EXPECTED["train"] and sum(1 for r in rows if r["part"] == "test") == RR.EXPECTED["test"]), cohorts=[])
    for label, sel in (("Every qualifier", lambda r: True), ("Live rule: top 10 a day", lambda r: r["rank"] <= RR.CAP)):
        pool = [r for r in rows if sel(r)]
        c = dict(cohort=label, horizons=[])
        for H in (0,) + HORIZONS:
            c["horizons"].append(dict(horizon=LABEL[H], days_held=H, all=stats(pool, H, L.COST), train=stats([r for r in pool if r["part"] == "train"], H, L.COST),
                                      test=stats([r for r in pool if r["part"] == "test"], H, L.COST)))
        res["cohorts"].append(c)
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
    res = analyze(syms, days, A, valid, avgval, prevc, dvol, cumv)
    res["generated"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST")
    res["note"] = "Research only. Same trades as the Intraday Reversal replay, held longer. Overnight risk, margin and delivery costs are not modelled. Few independent weak-week episodes."
    (L.OUT / "reversal_hold.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("matches lab:", res["matches_lab"], "trades", res["trades"], int(time.time() - t0), "s")
    for c in res["cohorts"]:
        print(c["cohort"])
        for h in c["horizons"]:
            for part in ("all", "train", "test"):
                s = h[part]
                print("  %-26s %-5s n=%s days=%s move=%s net=%s up=%s best=%s dip=%s mkt=%s excess=%s" % (h["horizon"], part, s.get("trades"), s.get("days"), s.get("avg_move_pct"), s.get("avg_net_pct"),
                      s.get("up_at_end_pct"), s.get("avg_best_pct"), s.get("avg_worst_dip_pct"), s.get("market_same_days_pct"), s.get("excess_over_market_pct")))


if __name__ == "__main__":
    main()
