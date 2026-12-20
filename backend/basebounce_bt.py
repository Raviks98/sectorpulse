"""Base bounce replay: the written setup checker (market filter, leader filter, base filter, trigger bar, trade plan) replayed on
about ten years of daily bars for every liquid stock on the dashboard list. Every decision uses only data up to that day.
Output: docs/data/basebounce_bt.json. Educational use only.

Choices made where the written rules leave room (all listed in the output):
  - ADR(n) is measured on the n bars before the trigger day, so the trigger bar itself does not decide the contraction test.
  - The trigger is checked on the daily bar, so the entry is that day's close (the intraday rule T6 cannot be tested on daily bars).
  - Stop = higher of the day's low and entry minus 2%, so it is never more than 2% away.
  - Pyramiding is in units of the full planned size: 50% at entry, the other 50% when a bar trades +1R and its low stays above the
    entry-day low. A result of 1R means the full planned risk on the full size.
  - Breakeven (average cost) from the bar after price traded +2R or +8%. Half of the position leaves at +4R, the rest trails the
    21-day EMA on a close. A close back under the pivot after trading above it, on volume above 1.5 times average, exits the lot.
  - One position per stock at a time. At most two trades per base (one re-entry, at least 5 bars after the first exit).
  - Costs 0.10% of the entry price for the round trip. Open trades after 120 bars are closed at that bar's close.
"""
import json
import datetime as dt
import numpy as np
import pandas as pd

COST = 0.001
HOLD = 120
IDX_TRY = ["NIFTY_MIDSML_400.NS", "NIFTYMIDSML400.NS", "^CNXMSMIDCAP", "NIFTYMIDCAP150.NS"]

BON = ("r63", "vol2", "deep", "long")


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def prep(d):
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    a = dict(o=o, h=h, l=l, c=c, v=v, e10=ema(c, 10), e21=ema(c, 21), s50=sma(c, 50), s200=sma(c, 200))
    a["va"] = pd.Series(v).rolling(50).mean().shift(1).to_numpy()
    rng = (h / np.where(l > 0, l, np.nan) - 1) * 100
    r = pd.Series(rng)
    a["adr20"] = r.rolling(20).mean().shift(1).to_numpy()
    a["adr5"] = r.rolling(5).mean().shift(1).to_numpy()
    a["ret"] = np.r_[np.nan, c[1:] / c[:-1] - 1]
    return a


def corrections(c, i):
    """Number of declines of 12% or more (from a running peak, closing basis) since the lowest close of the last 250 bars."""
    lo = max(0, i - 249)
    k = lo + int(np.argmin(c[lo:i + 1]))
    peak, n, inc = c[k], 0, False
    for x in c[k + 1:i + 1]:
        if x > peak:
            peak, inc = x, False
        elif not inc and (peak - x) / peak >= 0.12:
            n, inc = n + 1, True
    return n


def check(a, i, mkt_ok, mkt_e21):
    """All rules for the bar i. Returns (grade, info) where grade is A, B or None."""
    c, h, l, v = a["c"], a["h"], a["l"], a["v"]
    if i < 260 or not np.isfinite(a["va"][i]) or not np.isfinite(a["adr20"][i]):
        return None, {}
    f = {}
    f["T1"] = a["ret"][i] >= 0.035
    if not f["T1"]:
        return None, {"stage": "T1"}
    f["T2"] = h[i] > l[i] and (c[i] - l[i]) / (h[i] - l[i]) >= 0.7
    f["T4"] = v[i - 1] < a["va"][i - 1] and abs(a["ret"][i - 1]) < 0.02 if np.isfinite(a["va"][i - 1]) else False
    f["T5"] = c[i] > a["e10"][i] and c[i] > a["e21"][i] and c[i] <= a["e21"][i] * 1.06
    f["T3"] = v[i] >= 1.5 * a["va"][i]
    f["M1"] = bool(mkt_ok)
    f["M2"] = bool(mkt_e21)
    win = h[i - 120:i]
    p = i - 120 + int(np.argmax(win))
    pivot = h[p]
    blen = i - p
    blow_i = p + int(np.argmin(l[p:i]))
    blow = l[blow_i]
    pre = l[max(0, p - 120):p]
    f["L1"] = len(pre) >= 60 and pivot / pre.min() - 1 >= 0.70
    f["L2"] = c[i] > a["s200"][i] and a["s50"][i] > a["s50"][i - 10]
    r63 = c[i] / c[i - 63] - 1
    f["L3"] = r63 >= 0.20
    f["L4"] = a["adr20"][i] >= 3.5
    f["B1"] = blen >= 15
    depth = (pivot - blow) / pivot
    f["B2"] = 0.10 <= depth <= 0.25
    below = (pivot - c[i]) / pivot
    f["B3"] = 0.08 <= below <= 0.20
    f["B4"] = l[i - 4:i + 1].min() > blow and blow_i <= i - 5
    f["B5"] = a["adr20"][i] > 0 and a["adr5"][i] / a["adr20"][i] <= 0.8
    late = corrections(c, i) >= 3
    hard = ["M1", "L1", "L2", "L4", "B1", "B2", "B3", "B4", "B5", "T1", "T2", "T4", "T5"]
    soft = ["M2", "L3", "T3"]
    if not all(f[k] for k in hard):
        return None, {"stage": "rules", "fail": [k for k in hard if not f[k]]}
    issues = [k for k in soft if not f[k]] + (["LATE"] if late else [])
    bonus = dict(r63=r63 >= 0.25, vol2=v[i] >= 2 * a["va"][i], deep=below >= 0.12, long=blen >= 25)
    nb = sum(bonus.values())
    if len(issues) == 0 and nb >= 2:
        g = "A"
    elif len(issues) <= 1:
        g = "B"
    else:
        return None, {"stage": "soft", "fail": issues}
    return g, dict(pivot=float(pivot), p=int(p), blen=int(blen), depth=round(depth * 100, 1), below=round(below * 100, 1),
                   r63=round(r63 * 100, 1), vx=round(float(v[i] / a["va"][i]), 2), bonus=nb, issues=issues)


def simulate(a, i, info, pivot):
    """Trade plan from the signal bar i. Returns dict(r, pct, bars, how, entry, stop, exit_i) in units of the full planned size."""
    o, h, l, c, v = a["o"], a["h"], a["l"], a["c"], a["v"]
    e = c[i]
    stop = max(l[i], e * 0.98)
    R = e - stop
    if not R > 0:
        return None
    qty, cost_basis = 0.5, 0.5 * e          # shares in units of the full planned size, and money spent
    added = half = False
    cur = stop
    be_next = False
    realised = 0.0
    sold = 0.0
    last = len(c) - 1
    end = min(i + HOLD, last)
    how = "open"
    ex = i
    for k in range(i + 1, end + 1):
        if be_next:
            cur = max(cur, cost_basis / qty)
            be_next = False
        if l[k] <= cur:                        # the stop counts first
            px = min(o[k], cur)
            realised += qty * px
            sold += qty
            qty = 0
            how, ex = ("breakeven" if cur > stop else "stop"), k
            break
        if not added and h[k] >= e + R and l[k] > l[i]:
            qty += 0.5
            cost_basis += 0.5 * (e + R)
            added = True
        if h[k] >= e + 2 * R or h[k] >= e * 1.08:
            be_next = True
        if not half and h[k] >= e + 4 * R:
            px = max(o[k], e + 4 * R)
            q = qty / 2
            realised += q * px
            sold += q
            cost_basis *= (qty - q) / qty
            qty -= q
            half = True
        if h[k - 0] > pivot and c[k] < pivot and np.isfinite(a["va"][k]) and v[k] > 1.5 * a["va"][k]:
            realised += qty * c[k]
            sold += qty
            qty = 0
            how, ex = "failed breakout", k
            break
        if half and c[k] < a["e21"][k]:
            realised += qty * c[k]
            sold += qty
            qty = 0
            how, ex = "trail", k
            break
    if qty > 0:
        k = end
        realised += qty * c[k]
        sold += qty
        qty = 0
        how, ex = ("timeout" if k - i >= HOLD else "open"), k
    bought_q = 1.0 if added else 0.5
    spent = (0.5 * e + (0.5 * (e + R) if added else 0.0))
    pnl = realised - spent - COST * e * bought_q
    return dict(r=round(pnl / R, 3), pct=round((realised / spent - 1) * 100, 2), bars=int(ex - i), how=how, entry=round(float(e), 2),
                stop=round(float(stop), 2), exit_i=int(ex), added=bool(added), half=bool(half))


def run_stock(sym, d, mkt):
    a = prep(d)
    idx = d.index
    mk = mkt.reindex(idx.normalize().tz_localize(None) if idx.tz is not None else idx.normalize(), method="ffill")
    m1, m2 = mk["m1"].fillna(False).to_numpy(bool), mk["m2"].fillna(False).to_numpy(bool)
    out, funnel = [], dict(t1=0, rules=0, soft=0, traded=0)
    busy_until, per_base = -1, {}
    for i in range(260, len(idx) - 1):
        if i <= busy_until or not a["ret"][i] >= 0.035:
            continue
        funnel["t1"] += 1
        g, info = check(a, i, bool(m1[i]), bool(m2[i]))
        if g is None:
            funnel["soft" if info.get("stage") == "soft" else "rules"] += 1
            continue
        key = info["p"]
        last_exit = per_base.get(key)
        if last_exit is not None and (last_exit[0] >= 2 or i < last_exit[1] + 5):
            continue
        t = simulate(a, i, info, info["pivot"])
        if not t:
            continue
        funnel["traded"] += 1
        busy_until = t["exit_i"]
        cnt = (last_exit[0] if last_exit else 0) + 1
        per_base[key] = (cnt, t["exit_i"])
        out.append(dict(s=sym, d=str(idx[i].date()), g=g, **{k: v for k, v in t.items() if k != "exit_i"}, xd=str(idx[t["exit_i"]].date()),
                        below=info["below"], depth=info["depth"], blen=info["blen"], r63=info["r63"], vx=info["vx"], issues=info["issues"]))
    return out, funnel


def market_series(frames):
    """MidSmallCap 400 if Yahoo has it, otherwise an equal-weight index built from the stocks on the list."""
    import yfinance as yf
    for tk in IDX_TRY:
        try:
            x = yf.download(tk, period="10y", interval="1d", auto_adjust=False, progress=False)["Close"]
            x = x.iloc[:, 0] if isinstance(x, pd.DataFrame) else x
            x = x.dropna()
            if len(x) > 1500:
                x.index = pd.DatetimeIndex(x.index).tz_localize(None).normalize()
                return x, tk
        except Exception as ex:
            print("index", tk, "failed:", ex)
    r = pd.DataFrame({s: d.close.pct_change() for s, d in frames.items()})
    r.index = pd.DatetimeIndex(r.index).tz_localize(None).normalize() if r.index.tz is not None else r.index.normalize()
    x = (1 + r.median(axis=1).fillna(0)).cumprod() * 1000
    return x, "equal-weight index of the stocks on the dashboard list (the MidSmallCap 400 could not be fetched)"


def stats(rows):
    if not rows:
        return dict(n=0)
    r = np.array([t["r"] for t in rows])
    w, ls = r[r > 0], r[r <= 0]
    eq = np.cumsum(r)
    return dict(n=len(r), win=round(float((r > 0).mean() * 100), 1), avg=round(float(r.mean()), 3), total=round(float(r.sum()), 1),
                avg_win=round(float(w.mean()), 2) if len(w) else None, avg_loss=round(float(ls.mean()), 2) if len(ls) else None,
                pf=round(float(w.sum() / -ls.sum()), 2) if ls.sum() < 0 else None,
                best=round(float(r.max()), 2), worst=round(float(r.min()), 2), max_dd=round(float((np.maximum.accumulate(eq) - eq).max()), 1),
                bars=round(float(np.mean([t["bars"] for t in rows])), 1),
                pct=round(float(np.mean([t["pct"] for t in rows])), 2), r3=round(float((r >= 3).mean() * 100), 1),
                stopped1=round(float(np.mean([t["bars"] <= 1 and t["how"] == "stop" for t in rows]) * 100), 1))


def main():
    import run
    syms = run.universe("all")
    frames = run.fetch(syms, period="10y", min_len=300)
    liquid = {s: d for s, d in frames.items() if (d.close * d.volume).tail(20).median() / 1e7 >= run.L["min_value_cr"]}
    print("stocks", len(frames), "liquid", len(liquid))
    mx, src = market_series(liquid)
    mkt = pd.DataFrame(dict(m1=mx > mx.rolling(50).mean(), m2=mx > mx.ewm(span=21, adjust=False).mean()))
    rows, fun = [], dict(t1=0, rules=0, soft=0, traded=0)
    for s, d in liquid.items():
        try:
            t, f = run_stock(s, d, mkt)
        except Exception as ex:
            print("skip", s, ex)
            continue
        rows += t
        for k in fun:
            fun[k] += f[k]
    rows.sort(key=lambda t: (t["d"], t["s"]))
    now = dt.datetime.now(run.IST)
    by_year = {}
    for t in rows:
        by_year.setdefault(t["d"][:4], []).append(t)
    out = dict(generated=now.strftime("%d %b %Y, %H:%M IST"), stocks=len(liquid), market=src, funnel=fun,
               all=stats(rows), A=stats([t for t in rows if t["g"] == "A"]), B=stats([t for t in rows if t["g"] == "B"]),
               years=[dict(y=y, **stats(v)) for y, v in sorted(by_year.items())],
               exits=[dict(k=k, **stats([t for t in rows if t["how"] == k])) for k in sorted({t["how"] for t in rows})],
               half=stats([t for t in rows if t["half"]]), added=stats([t for t in rows if t["added"]]),
               first=rows[0]["d"] if rows else None, last=rows[-1]["d"] if rows else None, trades=rows,
               notes=[l.strip() for l in __doc__.split("Choices made")[1].splitlines()[1:] if l.strip()])
    run.dump("basebounce_bt.json", out)
    print(json.dumps({k: out[k] for k in ("market", "funnel", "all", "A", "B")}, indent=1))


if __name__ == "__main__":
    main()
