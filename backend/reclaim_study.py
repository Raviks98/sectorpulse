"""Study: which simple extra conditions would have removed losing 9:15 reclaim trades?
Replays the rules on about six months of 5-minute candles for a fixed random sample of stocks and records, for each trade,
how the day behaved before the trigger (did price trade or close below the 9:15 low, gap, size of the 9:15 candle, volume spike, stop size).
Writes docs/data/reclaim_study.json with the trades and a table of results per condition. Read-only, educational use only.
Env: STUDY_N (stocks in the sample, default 1000)."""
import datetime as dt
import json
import os
import pathlib
import random
import sys
import time

import angel_data as A
import reclaim as R
import reclaim_bt as B
import reclaim_data as D

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"


def features(sym, candles, start, p=None):
    """Like R.trades_for_stock, but each trade carries the day's context."""
    p = {**R.P, **(p or {})}
    days = R.by_day(candles)
    keys = sorted(days)
    vals, out = [], []
    prev_close = None
    for d in keys:
        bars = days[d]
        if d >= start and R.liquid(vals, p):
            sig = R.day_signal(bars, p, prev_close)
            if sig:
                r = R.simulate(bars, sig, p)
                if r and r != "gap":
                    l0 = sig["low0"]
                    h0 = sig["first_hi"]
                    out.append(dict(
                        s=sym, d=d, sig_t=R.hm(sig["t"]), r=r["r"], how=r["how"], risk_pct=r["risk_pct"], vol_x=sig["vol_x"],
                        low_broken=int(sig["dip_low"] < l0), close_broken=int(sig["min_close"] < l0),
                        dip_pct=round((l0 - sig["dip_low"]) / l0 * 100, 3) if sig["dip_low"] < l0 else 0.0,
                        range0=round((h0 - l0) / sig["o0"] * 100, 2), green0=int(sig["c0"] >= sig["o0"]),
                        gap=round((sig["o0"] - prev_close) / prev_close * 100, 2) if prev_close else None,
                        stop_below_l0=int(r["stop"] < l0), trig_range=round((sig["h"] - sig["l"]) / sig["c"] * 100, 2),
                        above_first=round((sig["c"] - h0) / h0 * 100, 2)))
        vals.append(R.traded_value_cr(bars))
        prev_close = bars[-1][4]
    return out


def sel(rows, f):
    return R.stats([x["r"] for x in rows if f(x)])


def table(rows):
    def g(name, f):
        return [name, sel(rows, f)]
    t = [g("All trades", lambda x: True)]
    t += [g("9:15 low NOT touched before trigger", lambda x: not x["low_broken"]), g("9:15 low touched before trigger", lambda x: x["low_broken"]),
          g("No close below 9:15 low", lambda x: not x["close_broken"]), g("A close below 9:15 low", lambda x: x["close_broken"])]
    for lo, hi in ((0, 0.0001), (0.0001, 0.25), (0.25, 0.5), (0.5, 1), (1, 100)):
        t.append(g(f"Dip below 9:15 low {lo}-{hi}%" if lo else "Dip below 9:15 low: none", lambda x, lo=lo, hi=hi: lo <= x["dip_pct"] < hi))
    for lo, hi in ((0, 3), (3, 5), (5, 10), (10, 20), (20, 1e9)):
        t.append(g(f"Trigger volume {lo}-{hi}x quiet" if hi < 1e9 else f"Trigger volume {lo}x+ quiet", lambda x, lo=lo, hi=hi: lo <= (x["vol_x"] or 0) < hi))
    for lo, hi in ((0, 0.6), (0.6, 1), (1, 1.5), (1.5, 2.5), (2.5, 100)):
        t.append(g(f"Stop size {lo}-{hi}%", lambda x, lo=lo, hi=hi: lo <= x["risk_pct"] < hi))
    for lo, hi in ((0, 0.4), (0.4, 0.8), (0.8, 1.5), (1.5, 100)):
        t.append(g(f"9:15 candle range {lo}-{hi}%", lambda x, lo=lo, hi=hi: lo <= x["range0"] < hi))
    t += [g("9:15 candle green", lambda x: x["green0"]), g("9:15 candle red", lambda x: not x["green0"])]
    for lo, hi in ((-100, -1), (-1, 0), (0, 1), (1, 100)):
        t.append(g(f"Gap at open {lo} to {hi}%", lambda x, lo=lo, hi=hi: x["gap"] is not None and lo <= x["gap"] < hi))
    for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 100)):
        t.append(g(f"Trigger close above 9:15 high by {lo}-{hi}%", lambda x, lo=lo, hi=hi: lo <= x["above_first"] < hi))
    for a, b in (("09:35", "09:50"), ("09:50", "10:05"), ("10:05", "10:30")):
        t.append(g(f"Trigger {a}-{b}", lambda x, a=a, b=b: a <= x["sig_t"] < b))
    t += [g("Combo: low not touched + volume under 10x", lambda x: not x["low_broken"] and (x["vol_x"] or 0) < 10),
          g("Combo: no close below low + stop under 1.5%", lambda x: not x["close_broken"] and x["risk_pct"] < 1.5)]
    return t


def run(api_factory=None, sleep=time.sleep, universe=None, today=None):
    today = today or dt.datetime.now(D.IST).date()
    uni = universe or D.load_universe()
    syms = sorted(uni)
    random.Random(915).shuffle(syms)
    syms = syms[:int(os.environ.get("STUDY_N") or 1000)]
    state = B.new_state(today)
    api = (api_factory or A.login)()
    pacer = D.Pacer(base=0.4, sleep=sleep)
    rows, done, t0 = [], 0, time.time()
    for s in syms:
        if time.time() - t0 > 5.2 * 3600:
            break
        try:
            cs = B.fetch_stock(api, uni[s], state, pacer, sleep=sleep)
        except Exception as e:
            print("skipped", s, A.scrub(e))
            continue
        if cs:
            rows.extend(features(s, cs, state["start"]))
        done += 1
    res = dict(generated=dt.datetime.now(D.IST).strftime("%d %b %Y, %H:%M IST"), stocks=done, start=state["start"], end=state["end"],
               table=table(rows), rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "reclaim_study.json").write_text(json.dumps(res, separators=(",", ":")))
    print("study done:", done, "stocks,", len(rows), "trades")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except Exception as e:
        print("study failed:", A.scrub(e))
        sys.exit(1)
