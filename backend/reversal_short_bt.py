"""Past replay of the mirror of the Intraday Reversal rule: the SELL (short) side. A test only; nothing here is on the dashboard yet.

Buy side (the live paper test): after a weak week, a liquid stock that is down 1 unit or more since the open at 10:15 is bought, then sold at 15:15.
Sell side tested here:       after a strong week, a liquid stock that is UP 1 unit or more since the open at 10:15 is sold short at the open of the
                             10:15 bar and bought back at the open of the 15:15 bar. One unit = the stock's usual daily high-to-low range.
The strong-week limit is NOT typed in. It is worked out from the TRAIN days only (the top quarter of the 5-day market change) and then used unchanged
on the later TEST days. Same data, same train and test split, same 0.18% round-trip costs as the buy side.
Also printed: a check that the buy side still gives the lab's trade counts, a grid of nearby settings (is the result stable?),
the same rule on any day and on weak-week days (does the week filter matter?), the top-10-a-day version and a by-month view.
Input : dhan_out5/abcd_5m.parquet.   Output: docs/data/reversal_short_bt.json.   Educational use only. Past results do not promise future results.
"""
import datetime as dt
import json
import math
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402

DECISION, PER, CAP = 12, 20000, 10
Z_MAIN = 1.0
ZS = (0.75, 1.0, 1.25, 1.5)
EXPECTED_LONG = dict(train=819, test=486)


def summarize(net, di):
    """net: fractions after costs, di: day index of each trade."""
    n = len(net)
    if n == 0:
        return dict(trades=0)
    w, l = net[net > 0].sum(), -net[net < 0].sum()
    ud = np.unique(di)
    dsum = np.array([net[di == d].sum() * PER for d in ud])
    dmean = np.array([net[di == d].mean() for d in ud])
    cum = np.cumsum(dsum)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    dd = float((cum - peak).min())
    t = None
    if len(dmean) > 2 and dmean.std(ddof=1) > 0:
        t = round(float(dmean.mean() / (dmean.std(ddof=1) / math.sqrt(len(dmean)))), 2)
    return dict(trades=int(n), days=int(len(ud)), win_rate=round(float((net > 0).mean() * 100), 1),
                pf=round(float(w / l), 2) if l > 0 else None, avg_net_pct=round(float(net.mean() * 100), 3),
                avg_day_pct=round(float(dmean.mean() * 100), 3), day_t=t, total_pnl=round(float(net.sum() * PER)),
                worst_trade_pct=round(float(net.min() * 100), 2), worst_day_pnl=round(float(dsum.min())),
                max_drawdown=round(dd), avg_trades_per_day=round(n / len(ud), 1))


def pick(F, regime, zc, side):
    z = F["z"]
    with np.errstate(invalid="ignore"):
        zm = (z >= zc) if side == "short" else (z <= -zc)
    return F["elig"] & zm & regime[None, :]


def nets(F, si, di, side):
    f = F["fwd"][si, di].astype(float)
    return (-f if side == "short" else f) - L.COST


def both(F, mask, cut, side):
    si, di = np.nonzero(mask)
    net = nets(F, si, di, side)
    tr = di < cut
    return dict(train=summarize(net[tr], di[tr]), test=summarize(net[~tr], di[~tr]))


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
    q3 = float(np.quantile(t5[tr & np.isfinite(t5)], 2 / 3))
    fin = np.isfinite(t5)
    regimes = [("top_quarter", "Strong week: top quarter of train days (the rule)", up),
               ("top_third", "Strong week: top third of train days", fin & (t5 >= q3)),
               ("any", "Any day (no week filter)", fin),
               ("bottom_quarter", "Weak week: bottom quarter (the buy side's days)", dn)]

    # 1. self-check: the buy side must still give the lab's counts
    lg = both(F, pick(F, dn, 1.0, "long"), cut, "long")
    long_check = dict(train=lg["train"].get("trades"), test=lg["test"].get("trades"), expected=EXPECTED_LONG,
                      matches=bool(lg["train"].get("trades") == EXPECTED_LONG["train"] and lg["test"].get("trades") == EXPECTED_LONG["test"]))

    # 2. grid: regime x stretch
    grid = []
    for key, label, rg in regimes:
        for zc in ZS:
            e = dict(regime=key, label=label, z=zc)
            e.update(both(F, pick(F, rg, zc, "short"), cut, "short"))
            grid.append(e)

    # 3. the main rule, every trade
    main_m = pick(F, up, Z_MAIN, "short")
    si, di = np.nonzero(main_m)
    net = nets(F, si, di, "short")
    rows = []
    for a, d, n in zip(si, di, net):
        rows.append(dict(a=int(a), d=int(d), date=str(days[d])[:10], symbol=str(syms[a]), part="T" if d < cut else "V", rise=round(float(F["ret"][a, d]) * 100, 2),
                         z=round(float(F["z"][a, d]), 2), entry=round(float(A["o"][a, d, DECISION]), 2), exit=round(float(A["o"][a, d, L.EXIT]), 2),
                         net=round(float(n) * 100, 3), pnl=round(float(n) * PER, 2), trend5=round(float(t5[d]) * 100, 2), n=float(n)))
    by = {}
    for r in rows:
        by.setdefault(r["date"], []).append(r)
    for g in by.values():
        for i, r in enumerate(sorted(g, key=lambda r: (-r["z"], r["symbol"])), 1):
            r["rank"] = i
        for r in g:
            r["nq"] = len(g)
    rows.sort(key=lambda r: (r["date"], r["rank"]))
    cap = [r for r in rows if r["rank"] <= CAP]

    def sm(sel, part):
        x = [r for r in sel if r["part"] == part]
        return summarize(np.array([r["n"] for r in x]), np.array([r["d"] for r in x])) if x else dict(trades=0)

    summary = dict(train=sm(rows, "T"), test=sm(rows, "V"))
    capped = dict(train=sm(cap, "T"), test=sm(cap, "V"))
    months = {}
    for r in rows:
        months.setdefault(r["date"][:7], []).append(r["n"])
    by_month = [[m, len(v), round(float(np.mean(v)) * 100, 3), round(float((np.array(v) > 0).mean() * 100), 1)] for m, v in sorted(months.items())]
    daily = {}
    for r in rows:
        daily[r["date"]] = daily.get(r["date"], 0.0) + r["pnl"]
    cum, curve = 0.0, []
    for d in sorted(daily):
        cum += daily[d]
        curve.append([d, round(cum)])

    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
               first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10],
               per_trade=PER, cost_pct=L.COST * 100, z_cut=Z_MAIN,
               regime_cut_top_quarter_pct=round(hi * 100, 3), regime_cut_top_third_pct=round(q3 * 100, 3), buy_side_cut_pct=round(lo * 100, 3),
               long_check=long_check, summary=summary, capped=capped, grid=grid, by_month=by_month, curve=curve,
               cols=["date", "symbol", "part", "rise_pct", "units", "entry", "exit", "net_pct", "pnl", "market_5d_pct", "rank_by_units", "qualifiers_that_day"],
               trades=[[r["date"], r["symbol"], r["part"], r["rise"], r["z"], r["entry"], r["exit"], r["net"], r["pnl"], r["trend5"], r["rank"], r["nq"]] for r in rows],
               note="Short side test only. Sold at the open of the 10:15 bar, bought back at the open of the 15:15 bar, 0.18% costs, no stop, no cap in the main list. "
                    "Trades on one day move together, so read the day-level figures too. In-sample on the train days; the test days were not used to set any number.")
    (L.OUT / "reversal_short_bt.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("buy side check", long_check, "| strong-week limit (top quarter of train days):", res["regime_cut_top_quarter_pct"], "%")
    print("SHORT main  train", summary["train"])
    print("SHORT main  test ", summary["test"])
    print("SHORT top10 train", capped["train"])
    print("SHORT top10 test ", capped["test"])
    for e in grid:
        print(e["regime"], e["z"], "train", e["train"].get("trades"), e["train"].get("avg_net_pct"), "| test", e["test"].get("trades"), e["test"].get("avg_net_pct"), e["test"].get("pf"))
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
