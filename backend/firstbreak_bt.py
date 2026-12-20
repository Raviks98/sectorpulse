"""First-breakout replay, built from the public description of one swing trader's approach (not his written rules, which are not published).
Replays on about ten years of daily bars for every liquid stock on the dashboard list. Every decision uses data up to that day only.
Output: docs/data/firstbreak_bt.json. Educational use only.

Choices made (all listed in the output):
  - Stock: average daily range (20 days) of 4% or more, at least 2 fast days (up 5% or more on 1 million or more shares) in the last 60 bars,
    close above the 50-day average and that average rising, market index above its 50-day average, at most 2 corrections of 12% since the
    lowest close of the last year (a young stock). No prior-rise requirement.
  - Base: highest high of the last 40 bars is the pivot, at least 10 bars old, depth 8% to 35%, last close in the top third of the base,
    average volume of the last 10 bars at most 85% of the 50-day average.
  - Entry "pivot": the day trades above the pivot; entry at the pivot (or the open if higher, skipped if the open is 4% above). Only data
    through the day before is used, so there is no look-ahead, but the intraday order of the day's high and low is unknown, so a day that
    trades under the stop is counted as stopped.
  - Entry "close": the day closes above the pivot, up 3% or more, in the top third of its range, on 1.5 times average volume. Entry at that close.
  - Stop: higher of entry minus the cap and the lowest low of the last 5 bars (pivot entry) or the day's low (close entry). Caps: 2.5% and 5%.
  - Exit: stop to entry cost from the bar after +1.5R; after that, exit on a close under the 21-day EMA; 120-bar timeout. Gaps through the stop
    fill at the open. Costs 0.10% of the entry price. One position per stock, 5-bar gap after an exit.
"""
import json
import datetime as dt
import numpy as np
import pandas as pd
from basebounce_bt import prep, corrections, market_series, stats

COST = 0.001
HOLD = 120
CONFIGS = [("pivot", 0.025), ("pivot", 0.05), ("close", 0.025), ("close", 0.05)]


def setup(a, i, m1):
    """Conditions known before bar i opens. Returns dict(pivot, p, blow) or None."""
    c, h, l, v = a["c"], a["h"], a["l"], a["v"]
    if i < 260 or not m1 or not np.isfinite(a["va"][i]) or not np.isfinite(a["adr20"][i]):
        return None
    if a["adr20"][i] < 4.0:
        return None
    j = i - 1
    if not (c[j] > a["s50"][j] and a["s50"][j] > a["s50"][j - 10]):
        return None
    w = slice(i - 60, i)
    fast = ((a["ret"][w] >= 0.05) & (v[w] >= 1e6)).sum()
    if fast < 2:
        return None
    win = h[i - 40:i]
    p = i - 40 + int(np.argmax(win))
    pivot = h[p]
    if i - p < 10:
        return None
    blow = l[p:i].min()
    depth = (pivot - blow) / pivot
    if not 0.08 <= depth <= 0.35:
        return None
    if c[j] < blow + (pivot - blow) * 2 / 3:
        return None
    if v[i - 10:i].mean() > 0.85 * a["va"][i]:
        return None
    if corrections(c, j) > 2:
        return None
    return dict(pivot=float(pivot), p=int(p), blow=float(blow), depth=round(depth * 100, 1))


def entry_for(a, i, s, mode, cap):
    o, h, l, c, v = a["o"], a["h"], a["l"], a["c"], a["v"]
    pv = s["pivot"]
    if mode == "pivot":
        trig = pv * 1.001
        if h[i] < trig or o[i] > pv * 1.04:
            return None
        e = max(o[i], trig)
        stop = max(e * (1 - cap), l[i - 5:i].min())
        same_day = l[i] <= stop
        return e, stop, same_day
    if not (c[i] > pv and a["ret"][i] >= 0.03 and h[i] > l[i] and (c[i] - l[i]) / (h[i] - l[i]) >= 0.67 and v[i] >= 1.5 * a["va"][i]):
        return None
    e = c[i]
    return e, max(l[i], e * (1 - cap)), False


def simulate(a, i, e, stop, same_day):
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    R = e - stop
    if not R > 0:
        return None
    cost = COST * e
    if same_day:
        return dict(r=round((stop - e - cost) / R, 3), pct=round((stop / e - 1) * 100, 2), bars=0, how="stop", exit_i=i, entry=round(float(e), 2), stop=round(float(stop), 2), rm=0.0)
    cur, be_next, trail = stop, False, False
    end = min(i + HOLD, len(c) - 1)
    px, how, ex = c[end], "timeout", end
    rmax = 0.0
    for k in range(i + 1, end + 1):
        if be_next:
            cur = max(cur, e + cost)
            be_next, trail = False, True
        if l[k] <= cur:
            px, how, ex = min(o[k], cur), ("breakeven" if cur > stop else "stop"), k
            break
        rmax = max(rmax, (h[k] - e) / R)
        if h[k] >= e + 1.5 * R:
            be_next = True
        if trail and c[k] < a["e21"][k]:
            px, how, ex = c[k], "trail", k
            break
    return dict(r=round((px - e - cost) / R, 3), pct=round((px / e - 1) * 100 - COST * 100, 2), bars=int(ex - i), how=how, exit_i=int(ex),
                entry=round(float(e), 2), stop=round(float(stop), 2), rm=round(float(rmax), 2))


def run_stock(sym, d, mkt):
    a = prep(d)
    idx = d.index
    mk = mkt.reindex(idx.normalize().tz_localize(None) if idx.tz is not None else idx.normalize(), method="ffill")
    m1 = mk["m1"].fillna(False).to_numpy(bool)
    out = {cf: [] for cf in CONFIGS}
    fun = dict(setups=0, traded=0)
    busy = {cf: -1 for cf in CONFIGS}
    for i in range(260, len(idx) - 1):
        if a["h"][i] <= a["h"][i - 40:i].max():
            continue
        s = setup(a, i, bool(m1[i]))
        if s is None:
            continue
        fun["setups"] += 1
        for cf in CONFIGS:
            if i <= busy[cf] + 5:
                continue
            en = entry_for(a, i, s, *cf)
            if en is None:
                continue
            t = simulate(a, i, *en)
            if not t:
                continue
            busy[cf] = t["exit_i"]
            fun["traded"] += 1
            out[cf].append(dict(s=sym, d=str(idx[i].date()), xd=str(idx[t["exit_i"]].date()), depth=s["depth"],
                                **{k: v for k, v in t.items() if k != "exit_i"}))
    return out, fun


def main():
    import run
    syms = run.universe("all")
    frames = run.fetch(syms, period="10y", min_len=300)
    liquid = {s: d for s, d in frames.items() if (d.close * d.volume).tail(20).median() / 1e7 >= run.L["min_value_cr"]}
    print("stocks", len(frames), "liquid", len(liquid))
    mx, src = market_series(liquid)
    mkt = pd.DataFrame(dict(m1=mx > mx.rolling(50).mean()))
    rows = {cf: [] for cf in CONFIGS}
    fun = dict(setups=0, traded=0)
    for s, d in liquid.items():
        try:
            t, f = run_stock(s, d, mkt)
        except Exception as ex:
            print("skip", s, ex)
            continue
        for cf in CONFIGS:
            rows[cf] += t[cf]
        for k in fun:
            fun[k] += f[k]
    now = dt.datetime.now(run.IST)
    res = []
    for cf in CONFIGS:
        r = sorted(rows[cf], key=lambda t: (t["d"], t["s"]))
        by_year = {}
        for t in r:
            by_year.setdefault(t["d"][:4], []).append(t)
        res.append(dict(entry=cf[0], cap=cf[1], **stats(r), years=[dict(y=y, **stats(v)) for y, v in sorted(by_year.items())],
                        exits=[dict(k=k, **stats([t for t in r if t["how"] == k])) for k in sorted({t["how"] for t in r})],
                        trades=r))
    out = dict(generated=now.strftime("%d %b %Y, %H:%M IST"), stocks=len(liquid), market=src, funnel=fun, configs=res,
               notes=[l.strip() for l in __doc__.split("Choices made")[1].splitlines()[1:] if l.strip()])
    run.dump("firstbreak_bt.json", out)
    print(json.dumps([{k: c[k] for k in c if k not in ("years", "exits", "trades")} for c in res], indent=1))


if __name__ == "__main__":
    main()
