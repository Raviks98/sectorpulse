"""Hedge study for the Intraday Reversal buy side (idea C). A test only; nothing here is on the dashboard.

Question: on the days the buy side trades, would a same-day short of the market (bought at 10:15 with the stocks, covered at 15:15) have made the result steadier, and what does it cost?
Buy side: exactly the rule of reversal_replay.py (same trades). Two cohorts: the LIVE rule (top 10 a day by fall in units) and EVERY qualifier.
Hedges (short from the open of the 10:15 bar to the open of the 15:15 bar, cost 0.05% round trip on the hedge size):
  * BASKET: the equal-weight average of the liquid stocks that day (a stand-in for an index future, always available);
  * NIFTY 50 and NIFTY 500 real index bars, only when the index file exists (then only those days are compared, and buy-only is shown on the same days).
Hedge size as a share of the day's buy money: 0, 25%, 50%, 75%, 100% (fixed grid, chosen before the run) and a BETA size worked out on the TRAIN days only (buy gross return on the hedge return).
Reported for TRAIN and TEST days (the lab split, 60/40): average daily result, its spread, the worst day, the worst fall of the running total, the share of winning days.
Also: how much of the buy result is just the market bouncing (buy minus basket), and a SHUFFLE check: the hedge returns are shuffled across days 500 times; a real hedge should cut the spread more than shuffled ones.
Everything is in-sample to the lab's data; the test days were not used to choose any size. Educational use only.
Input: dhan_out5/abcd_5m.parquet (+ optional abcd_index_5m.parquet).   Output: docs/data/hedge_lab.json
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
import reversal_replay as RR  # noqa: E402

RATIOS = (0.0, 0.25, 0.5, 0.75, 1.0)
HCOST = RL.IDX_COST
SHUFFLES = 500


def daily_buy(rows, ndays, days, which):
    """Per day: mean net and mean gross return of the chosen trades (fractions), NaN when no trade."""
    net = np.full(ndays, np.nan)
    gross = np.full(ndays, np.nan)
    pos = {str(d)[:10]: i for i, d in enumerate(days)}
    by = {}
    for r in rows:
        if which == "live" and r["rank"] > RR.CAP:
            continue
        by.setdefault(pos[r["date"]], []).append(r["net"] / 100)
    for i, v in by.items():
        net[i] = float(np.mean(v))
        gross[i] = float(np.mean(v)) + L.COST
    return net, gross


def dstats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return dict(days=int(len(x)))
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    sd = float(x.std(ddof=1))
    return dict(days=int(len(x)), avg_day_pct=round(float(x.mean() * 100), 3), spread_pct=round(sd * 100, 3), avg_over_spread=round(float(x.mean() / sd), 3) if sd > 0 else None,
                win_days=round(float((x > 0).mean() * 100), 1), worst_day_pct=round(float(x.min() * 100), 2), best_day_pct=round(float(x.max() * 100), 2),
                max_fall_pct=round(float((cum - peak).min() * 100), 2), total_pct=round(float(x.sum() * 100), 1))


def beta_size(buy_gross, y, tr):
    m = tr & np.isfinite(buy_gross) & np.isfinite(y)
    if m.sum() < 30 or np.var(y[m]) == 0:
        return None
    b = float(np.cov(buy_gross[m], y[m])[0, 1] / np.var(y[m], ddof=1))
    return float(min(max(b, 0.0), 1.5))


def hedged(buy_net, y, ratio):
    return buy_net + ratio * (-y - HCOST)


def study(buy_net, buy_gross, y, tr, te, rng, mask=None):
    """Results of one cohort against one hedge series."""
    ok = np.isfinite(buy_net) & np.isfinite(y)
    if mask is not None:
        ok &= mask
    b = beta_size(buy_gross, y, tr & ok)
    sizes = [("%d%%" % int(r * 100), r) for r in RATIOS] + ([("beta %.2f (from train)" % b, b)] if b is not None else [])
    out = dict(days=int(ok.sum()), beta_train=None if b is None else round(b, 3), sizes=[])
    for label, r in sizes:
        h = np.where(ok, hedged(buy_net, y, r), np.nan)
        out["sizes"].append(dict(size=label, ratio=round(r, 3), train=dstats(h[tr & ok]), test=dstats(h[te & ok])))
    # shuffle check on the full-size hedge, spread only
    ix = np.flatnonzero(ok & (tr | te))
    if len(ix) > 40:
        real = float(np.std(hedged(buy_net[ix], y[ix], 1.0), ddof=1))
        sh = np.empty(SHUFFLES)
        for k in range(SHUFFLES):
            sh[k] = np.std(hedged(buy_net[ix], y[rng.permutation(ix)], 1.0), ddof=1)
        out["shuffle"] = dict(spread_real_pct=round(real * 100, 3), spread_unhedged_pct=round(float(np.std(buy_net[ix], ddof=1)) * 100, 3), spread_shuffled_avg_pct=round(float(sh.mean() * 100), 3),
                              share_of_shuffles_as_low=round(float((sh <= real).mean()), 3))
    mk = ok & (tr | te)
    out["market_part"] = dict(buy_gross_avg_pct=round(float(np.nanmean(buy_gross[mk]) * 100), 3), hedge_instrument_avg_pct=round(float(np.nanmean(y[mk]) * 100), 3),
                              buy_minus_instrument_avg_pct=round(float(np.nanmean(buy_gross[mk] - y[mk]) * 100), 3),
                              corr=round(float(np.corrcoef(buy_gross[mk], y[mk])[0, 1]), 3))
    return out


def analyze(syms, days, A, valid, avgval, prevc, dvol, cumv, ia):
    cut = int(len(days) * L.TRAIN_SHARE)
    rows, meta = RR.trades_table(syms, days, A, valid, avgval, prevc, dvol, cumv, cut)
    D = len(days)
    tr = np.zeros(D, bool)
    tr[:cut] = True
    te = ~tr
    F = L.features(A, valid, avgval, prevc, dvol, cumv, RR.DECISION)
    with np.errstate(all="ignore"):
        basket = np.nanmean(np.where(F["elig"], F["fwd"], np.nan), axis=0)
    hedges = {"BASKET (average of the liquid stocks)": (basket, None)}
    for nm in ("NIFTY 50", "NIFTY 500"):
        if nm in ia:
            a = ia[nm]
            with np.errstate(all="ignore"):
                y = a["o"][:, L.EXIT] / a["o"][:, RR.DECISION] - 1
            hedges[nm] = (y, np.isfinite(y))
    rng = np.random.default_rng(11)
    res = dict(first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], buy_trades=len(rows), hedge_cost_pct=HCOST * 100,
               buy_cost_pct=L.COST * 100, matches_lab=bool(sum(1 for r in rows if r["part"] == "train") == RR.EXPECTED["train"] and sum(1 for r in rows if r["part"] == "test") == RR.EXPECTED["test"]),
               cohorts=[])
    for which, label in (("live", "Live rule: top 10 a day"), ("all", "Every qualifier")):
        bn, bg = daily_buy(rows, D, days, which)
        c = dict(cohort=label, buy_days=int(np.isfinite(bn).sum()), buy_only=dict(train=dstats(bn[tr]), test=dstats(bn[te])), hedges=[])
        for nm, (y, mask) in hedges.items():
            c["hedges"].append(dict(hedge=nm, **study(bn, bg, y, tr, te, rng, mask)))
            if mask is not None:
                c["hedges"][-1]["buy_only_same_days"] = dict(train=dstats(bn[tr & mask]), test=dstats(bn[te & mask]))
        res["cohorts"].append(c)
    res["indices_used"] = sorted(ia)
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
    ia = {}
    fi = L.DATA / "abcd_index_5m.parquet"
    if fi.exists():
        ia = RL.idx_arrays(pd.read_parquet(fi), days)
    res = analyze(syms, days, A, valid, avgval, prevc, dvol, cumv, ia)
    res["generated"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST")
    res["note"] = "Research only. Same trades as the Intraday Reversal replay. Results are in-sample to the lab data; a hedge uses a basket or index future that the paper test does not trade."
    (L.OUT / "hedge_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("matches lab:", res["matches_lab"], "indices", res["indices_used"], int(time.time() - t0), "s")
    for c in res["cohorts"]:
        print(c["cohort"], "buy only", c["buy_only"])
        for h in c["hedges"]:
            print(" ", h["hedge"], "days", h["days"], "beta", h["beta_train"], "corr", h["market_part"]["corr"], h.get("shuffle"))
            for s in h["sizes"]:
                print("    ", s["size"], "TR", s["train"].get("avg_day_pct"), s["train"].get("spread_pct"), "TE", s["test"].get("avg_day_pct"), s["test"].get("spread_pct"), s["test"].get("max_fall_pct"))


if __name__ == "__main__":
    main()
