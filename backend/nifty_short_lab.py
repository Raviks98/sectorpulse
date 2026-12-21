"""Nifty-level short study (idea B in detail). A test only; nothing here is on the dashboard.

Question: is there any condition after which the Nifty 50 itself tends to fall, by more than the cost and more than chance?
Data: ten years of daily Nifty 50 bars, India VIX, and the market breadth of the F&O stocks. Every condition uses data up to the close of day t only.
Trade: short the index (futures style) at the open of day t+1, cover at the close of day t+h for h = 1, 2, 3, 5, 10. Cost 0.05% round trip.
The Nifty rises on average, so shorting every day loses; each condition is judged against that "any day" baseline with a RANDOM-DATE test:
  the same number of dates is drawn at random 3,000 times; p = how often chance does as well as the condition. Events of one condition are at least h days apart.
Conditions (about 45): overextension (5-day gain, distance above the 20-day average, up-close streaks, RSI 14 and 2, distance above the 200-day average, new 52-week high),
  weak-close triggers (close under the previous low, outside reversal, gap-up that fades), combinations of the two, India VIX levels and spikes,
  breadth (share of F&O stocks above their 50-day average, share rising) and trend state (under the 200-day, death-cross state, 20-day breakdown, 10% below the high).
Fair-play rules fixed before the run:
  * Train = to 31 Dec 2022, test = 2023 to 17 Dec 2025, LOCKED = 18 Dec 2025 onward (looked at only for conditions that survive).
  * A condition SURVIVES only if: at least 25 events before the lock, excess over the any-day baseline above 0 in BOTH train and test, an average of at least 0.10% after costs,
    and a Benjamini-Hochberg q-value of 0.10 or less over all tests (so the many tests are paid for).
  * Luck check: the whole procedure is repeated 3 times with the returns rolled by a random number of days (the link between condition and result is cut).
  * Three trend-following short rules are written down in advance (no search), so their locked-year result is shown too.
Few independent market episodes sit behind any index result (a handful of falls in ten years), so even a survivor is only a hypothesis. Educational use only.
Output: docs/data/nifty_short_lab.json
"""
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

COST = 0.0005
HORIZONS = (1, 2, 3, 5, 10)
TRAIN_END, LOCK_FROM = "2022-12-31", "2025-12-18"
MIN_EVENTS, MIN_MEAN, Q_MAX = 25, 0.10, 0.10
DRAWS, NULL_RUNS = 3000, 3


def sh(a, k):
    out = np.full(len(a), np.nan)
    out[:len(a) - k] = a[k:]
    return out


def rsi(c, n):
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    out = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return out.where(dn != 0, 100.0)


def spaced(idx, gap):
    """Keep events that are at least gap days apart (first come first kept)."""
    out, last = [], -10 ** 9
    for t in idx:
        if t - last >= gap:
            out.append(t)
            last = t
    return np.array(out, int)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = prev
    return q


def stats(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(n=0)
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return dict(n=int(len(x)), mean=round(float(x.mean() * 100), 3), win=round(float((x > 0).mean() * 100), 1), pf=round(float(w / l), 2) if l > 0 else None)


def conditions(d, vix, breadth):
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    adr = (h / l - 1).rolling(20).mean().shift(1)
    z5 = (c / c.shift(5) - 1) / adr
    ext = (c / c.rolling(20).mean() - 1) / adr
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()
    up = (c > c.shift(1)).to_numpy()
    st = np.zeros(len(c))
    for t in range(1, len(c)):
        st[t] = st[t - 1] + 1 if up[t] else 0
    streak = pd.Series(st, index=c.index)
    wk = c < l.shift(1)
    outrev = (h > h.shift(1)) & wk
    gapfade = ((o / c.shift(1) - 1) >= 0.003) & (c < o)
    hi252 = c.rolling(252, min_periods=200).max()
    newhigh = c >= hi252
    dist200 = c / sma200 - 1
    dd = c / hi252 - 1
    breakdown = c < c.shift(1).rolling(20).min()
    rsi14, rsi2 = rsi(c, 14), rsi(c, 2)
    C = [("5-day gain 1.5 units", "overextension", z5 >= 1.5), ("5-day gain 2 units", "overextension", z5 >= 2), ("5-day gain 3 units", "overextension", z5 >= 3),
         ("1.5 units above 20-day average", "overextension", ext >= 1.5), ("2.5 units above 20-day average", "overextension", ext >= 2.5),
         ("4 up-closes in a row", "overextension", streak >= 4), ("5 up-closes in a row", "overextension", streak >= 5), ("6 up-closes in a row", "overextension", streak >= 6),
         ("RSI 14 at 70 or more", "overextension", rsi14 >= 70), ("RSI 14 at 75 or more", "overextension", rsi14 >= 75),
         ("RSI 2 at 95 or more", "overextension", rsi2 >= 95), ("RSI 2 at 98 or more", "overextension", rsi2 >= 98),
         ("10% or more above the 200-day average", "overextension", dist200 >= 0.10), ("15% or more above the 200-day average", "overextension", dist200 >= 0.15),
         ("new 52-week closing high", "overextension", newhigh),
         ("close under the previous low", "trigger", wk), ("outside reversal (higher high, close under the previous low)", "trigger", outrev),
         ("gap-up of 0.3% that closes under the open", "trigger", gapfade),
         ("5-day gain 2 units + weak close", "combo", (z5 >= 2) & wk), ("1.5 units above 20-day average + weak close", "combo", (ext >= 1.5) & wk),
         ("4 up-closes + weak close", "combo", (streak >= 4) & wk), ("RSI 14 at 70+ + weak close", "combo", (rsi14 >= 70) & wk), ("RSI 2 at 95+ + weak close", "combo", (rsi2 >= 95) & wk),
         ("new 52-week high + weak close", "combo", newhigh & wk), ("10% above 200-day + weak close", "combo", (dist200 >= 0.10) & wk),
         ("5-day gain 1.5 units + outside reversal", "combo", (z5 >= 1.5) & outrev), ("5-day gain 1.5 units + gap-up that fades", "combo", (z5 >= 1.5) & gapfade),
         ("under the 200-day average", "trend", c < sma200), ("under 50-day with 50-day under 200-day", "trend", (c < sma50) & (sma50 < sma200)),
         ("closes under the lowest close of the last 20 days", "trend", breakdown), ("10% or more below the 52-week high", "trend", dd <= -0.10),
         ("20-day breakdown while under the 200-day", "trend", breakdown & (c < sma200))]
    if vix is not None:
        v = vix.reindex(c.index).ffill()
        vc = v.pct_change()
        up_day = c > c.shift(1)
        C += [("India VIX at 20 or more", "volatility", v >= 20), ("India VIX at 25 or more", "volatility", v >= 25), ("India VIX under 12", "volatility", v < 12),
              ("VIX up 10%+ on a day the Nifty rose", "volatility", (vc >= 0.10) & up_day), ("VIX up 20%+ in 5 days", "volatility", (v / v.shift(5) - 1) >= 0.20),
              ("VIX up 8%+ + weak close", "volatility", (vc >= 0.08) & wk)]
    if breadth is not None:
        b50 = breadth["above50"].reindex(c.index)
        ad = breadth["adv"].reindex(c.index)
        C += [("80%+ of stocks above their 50-day average", "breadth", b50 >= 0.80), ("90%+ of stocks above their 50-day average", "breadth", b50 >= 0.90),
              ("20% or fewer above their 50-day average", "breadth", b50 <= 0.20), ("10% or fewer above their 50-day average", "breadth", b50 <= 0.10),
              ("85%+ above 50-day + weak close", "breadth", (b50 >= 0.85) & wk), ("90%+ of stocks rose today", "breadth", ad >= 0.90), ("10% or fewer stocks rose today", "breadth", ad <= 0.10)]
    return [(n, g, np.asarray(m.fillna(False) if hasattr(m, "fillna") else m, bool)) for n, g, m in C]


def run_rule(o, enter, exit_, cost=COST, max_hold=250):
    """Short at the next open after enter, cover at the open after the first close with exit_ (or at the last close)."""
    T, trades, t = len(o), [], 0
    while t < T - 1:
        if enter[t] and np.isfinite(o[t + 1]):
            e = t + 1
            j = e
            while j < T - 1 and (j - e) < max_hold and not exit_[j]:
                j += 1
            if j + 1 < T:
                px, xi = o[j + 1], j + 1
            else:
                px, xi = o[j], j
            trades.append((e, xi, (o[e] - px) / o[e] - cost))
            t = xi
        else:
            t += 1
    return trades


def trend_rules(d):
    o, c = d["open"].to_numpy(float), d["close"]
    sma50, sma200, ema21 = c.rolling(50).mean(), c.rolling(200).mean(), c.ewm(span=21, adjust=False).mean()
    breakdown = c < c.shift(1).rolling(20).min()
    S1 = ((c < sma200) & (sma50 < sma200)).fillna(False).to_numpy(bool)
    S3 = (c < sma200).fillna(False).to_numpy(bool)
    T2e = (breakdown & (c < sma200)).fillna(False).to_numpy(bool)
    T2x = (c > ema21).fillna(False).to_numpy(bool)
    rules = [("T1: short while under the 200-day average with the 50-day under the 200-day", run_rule(o, S1, ~S1)),
             ("T2: short on a 20-day breakdown under the 200-day, cover when the close is back above the 21-day average", run_rule(o, T2e, T2x, max_hold=60)),
             ("T3: short while under the 200-day average", run_rule(o, S3, ~S3))]
    dates = d.index
    tr_end, lk = pd.Timestamp(TRAIN_END), pd.Timestamp(LOCK_FROM)
    out = []
    for name, tr in rules:
        rows = [(dates[e], dates[x], r) for e, x, r in tr]
        part = {"train": [r for e, x, r in rows if e <= tr_end], "test": [r for e, x, r in rows if tr_end < e < lk], "locked": [r for e, x, r in rows if e >= lk]}
        by_year = {}
        for e, x, r in rows:
            by_year.setdefault(str(e.year), []).append(r)
        eq = np.cumsum([r for e, x, r in rows]) if rows else np.array([0.0])
        out.append(dict(rule=name, trades=len(rows), **{k: stats(v) for k, v in part.items()}, total_pct=round(float(sum(r for e, x, r in rows) * 100), 1),
                        max_drawdown_pct=round(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min() * 100), 1),
                        by_year=[[y, len(v), round(float(sum(v) * 100), 1)] for y, v in sorted(by_year.items())]))
    ny = {str(y): round(float((c[c.index.year == y].iloc[-1] / c[c.index.year == y].iloc[0] - 1) * 100), 1) for y in sorted(set(c.index.year))}
    return out, ny


def evaluate_tests(d, conds, nets, rng, roll=None):
    dates = d.index
    pre = np.asarray(dates < pd.Timestamp(LOCK_FROM))
    tr = np.asarray(dates <= pd.Timestamp(TRAIN_END))
    te = pre & ~tr
    rows = []
    for h in HORIZONS:
        net = nets[h]
        if roll is not None:
            net = np.roll(net, roll)
        ok = np.isfinite(net) & pre
        vi = np.flatnonzero(ok)
        base = float(net[vi].mean())
        for name, grp, m in conds:
            idx = spaced(np.flatnonzero(m & ok), h)
            if len(idx) < MIN_EVENTS:
                continue
            x = net[idx]
            draw = net[rng.choice(vi, size=(DRAWS, len(idx)))].mean(axis=1)
            p = (int((draw >= x.mean()).sum()) + 1) / (DRAWS + 1)
            itr, ite = idx[tr[idx]], idx[te[idx]]
            rows.append(dict(name=name, group=grp, h=h, idx=idx, n=len(idx), mean=float(x.mean() * 100), base=base * 100, p=p,
                             tr_n=len(itr), tr_mean=float(net[itr].mean() * 100) if len(itr) else None, te_n=len(ite), te_mean=float(net[ite].mean() * 100) if len(ite) else None,
                             win=float((x > 0).mean() * 100)))
    q = bh([r["p"] for r in rows]) if rows else []
    for r, qq in zip(rows, q):
        r["q"] = float(qq)
        r["survives"] = bool(r["mean"] >= MIN_MEAN and r["q"] <= Q_MAX and r["tr_mean"] is not None and r["te_mean"] is not None
                             and r["tr_mean"] > r["base"] and r["te_mean"] > r["base"] and r["tr_mean"] >= MIN_MEAN and r["te_mean"] >= MIN_MEAN)
    return rows


def analyze(d, vix, breadth):
    t0 = time.time()
    d = d.copy()
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    o, c = d["open"].to_numpy(float), d["close"].to_numpy(float)
    nets = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for h in HORIZONS:
            nets[h] = (sh(o, 1) - sh(c, h)) / sh(o, 1) - COST
    conds = conditions(d, vix, breadth)
    rng = np.random.default_rng(5)
    rows = evaluate_tests(d, conds, nets, rng)
    lock = np.asarray(d.index >= pd.Timestamp(LOCK_FROM))
    masks = {n: m for n, g, m in conds}
    for r in rows:
        if r["survives"]:
            idx = spaced(np.flatnonzero(np.isfinite(nets[r["h"]]) & lock & masks[r["name"]]), r["h"])
            r["locked"] = stats(nets[r["h"]][idx])
    luck = []
    for k in range(NULL_RUNS):
        rr = evaluate_tests(d, conds, nets, rng, roll=int(rng.integers(300, 1500)))
        luck.append(sum(1 for r in rr if r["survives"]))
    trend, by_year_nifty = trend_rules(d)
    pre_days = int(np.sum(d.index < pd.Timestamp(LOCK_FROM)))

    def fmt(r):
        e = dict(name=r["name"], group=r["group"], horizon_days=r["h"], events=r["n"], avg_net_pct=round(r["mean"], 3), any_day_baseline_pct=round(r["base"], 3), win_rate=round(r["win"], 1),
                 p_random_dates=round(r["p"], 4), q_value=round(r["q"], 3), train_events=r["tr_n"], train_avg_pct=None if r["tr_mean"] is None else round(r["tr_mean"], 3),
                 test_events=r["te_n"], test_avg_pct=None if r["te_mean"] is None else round(r["te_mean"], 3))
        if "locked" in r:
            e["locked"] = r["locked"]
        return e

    surv = [r for r in rows if r["survives"]]
    best = sorted(rows, key=lambda r: r["p"])[:12]
    res = dict(first=str(d.index[0])[:10], last=str(d.index[-1])[:10], days_before_lock=pre_days, cost_pct=COST * 100, horizons=list(HORIZONS), conditions=len(conds),
               tests=len(rows), vix_used=vix is not None, breadth_used=breadth is not None,
               criteria=dict(min_events=MIN_EVENTS, min_avg_pct=MIN_MEAN, max_q=Q_MAX), survivors=[fmt(r) for r in sorted(surv, key=lambda r: r["p"])],
               luck_check_survivors_per_run=luck, lowest_p=[fmt(r) for r in best],
               by_group=[dict(group=g, tests=sum(1 for r in rows if r["group"] == g), lowest_p=round(min([r["p"] for r in rows if r["group"] == g] or [1]), 4),
                              best_avg_pct=round(max([r["mean"] for r in rows if r["group"] == g] or [0]), 3)) for g in sorted({r["group"] for r in rows})],
               trend_rules=trend, nifty_year_change_pct=by_year_nifty)
    print("analysis", int(time.time() - t0), "s")
    return res


def fno_breadth():
    import run
    syms = []
    try:
        import requests
        ses = requests.Session()
        try:
            ses.get("https://www.nseindia.com", headers=run.HD, timeout=15)
        except Exception:
            pass
        for r in run._csv(run.CFG["fno_url"], ses):
            v = r.get("SYMBOL", "")
            if v and v != "SYMBOL" and "NIFTY" not in v and r.get("UNDERLYING", "x") != "" and v.isascii():
                syms.append(v)
    except Exception as ex:
        print("F&O list failed:", ex)
    syms = sorted(set(syms))
    if len(syms) < 100:
        syms = sorted(set((ROOT / "config" / "universe.txt").read_text().split()))
    frames = run.fetch(syms, period="10y", min_len=300)
    cl = {}
    for s, x in frames.items():
        ix = pd.DatetimeIndex(x.index)
        ix = ix.tz_localize(None) if ix.tz is not None else ix
        y = pd.Series(x["close"].to_numpy(float), index=ix.normalize())
        cl[s] = y[~y.index.duplicated(keep="last")]
    C = pd.concat(cl, axis=1).sort_index()
    cnt = C.notna().sum(axis=1)
    above = (C > C.rolling(50).mean()).where(C.rolling(50).mean().notna()).mean(axis=1)
    adv = (C > C.shift(1)).where(C.shift(1).notna() & C.notna()).mean(axis=1)
    ok = cnt >= 100
    print("breadth stocks", len(frames))
    return pd.DataFrame({"above50": above.where(ok), "adv": adv.where(ok)})


def fetch_yf(tk):
    import yfinance as yf
    x = yf.download(tk, period="10y", interval="1d", auto_adjust=False, progress=False)
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = [c[0] for c in x.columns]
    x.columns = [str(c).lower() for c in x.columns]
    ix = pd.DatetimeIndex(x.index)
    x.index = ix.tz_localize(None) if ix.tz is not None else ix
    return x


def main():
    t0 = time.time()
    nifty = fetch_yf("^NSEI")[["open", "high", "low", "close"]].dropna()
    print("nifty", len(nifty), str(nifty.index[0])[:10], str(nifty.index[-1])[:10], flush=True)
    vix = None
    try:
        v = fetch_yf("^INDIAVIX")["close"].dropna()
        vix = v if len(v) > 1000 else None
        print("vix", len(v), flush=True)
    except Exception as ex:
        print("vix failed:", ex)
    breadth = None
    try:
        breadth = fno_breadth()
    except Exception as ex:
        print("breadth failed:", ex)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = analyze(nifty, vix, breadth)
    res["generated"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST")
    res["note"] = "Index-level research. Few independent episodes sit behind any result; the breadth part uses today's F&O names. Not a forecast."
    (OUT / "nifty_short_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("tests", res["tests"], "survivors", len(res["survivors"]), "luck", res["luck_check_survivors_per_run"])
    for r in res["survivors"]:
        print("SURVIVOR", r)
    for r in res["lowest_p"][:6]:
        print("LOWEST P", r)
    for r in res["trend_rules"]:
        print("TREND", r["rule"][:40], r["trades"], r["train"], r["test"], r["locked"], r["total_pct"], r["max_drawdown_pct"])
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
