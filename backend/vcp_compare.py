"""Side by side replay of two sets of VCP rules on the same NSE stocks and years, bought the same way. Educational use only.

  ours     the scanner's own Contractions breakouts (vcp_bt.signals)
  theirs   the public vcp-screener of github.com/tradermonty/claude-trading-skills (MIT licence), its own code at one fixed version, default numbers:
           trend passed, pattern valid, state Breakout and its entry-ready check, all at the day's close
  strict   the same with its strict numbers: 3 or more pullbacks, 7 days each, each at most 0.60 of the one before

Fixed before the first run. The same for all three: 20-day middle traded value of 1 crore or more, price 20 or more, bought at the next open, no buy when
locked at the upper circuit, no sale while locked at the lower circuit, one open trade per stock, 60 sessions at most, 0.4% costs.
Each set is sold in two ways: at twice the risk, or at the next open after a close under the 21-day line. The stop of each rule set applies in both.

  python backend/vcp_compare.py FOLDER     FOLDER = skills/vcp-screener/scripts of that repository. Writes docs/data/vcp_compare.json"""
import datetime as dt
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import monthly as M
import riders as R
import vcp_bt as V

G, SINCE, SPLIT = {}, "2012-01-02", "2019-07-01"
SETS = ("ours", "theirs", "strict")
NUM = dict(theirs=dict(min_contractions=2, min_contraction_days=5, t1_depth_min=10.0, contraction_ratio=.70),
           strict=dict(min_contractions=3, min_contraction_days=7, t1_depth_min=10.0, contraction_ratio=.60))


def screener(d, idx, kind, start=0):
    """Rows of d where the public screener says Breakout and entry-ready: (row, stop, pivot). idx = the index closes on the same days."""
    from calculators.execution_state import compute_execution_state
    from calculators.pivot_proximity_calculator import calculate_pivot_proximity
    from calculators.relative_strength_calculator import calculate_relative_strength
    from calculators.trend_template_calculator import calculate_trend_template
    from calculators.vcp_pattern_calculator import calculate_vcp_pattern
    from calculators.volume_pattern_calculator import calculate_volume_pattern
    c, v = d.close.to_numpy(), d.volume.fillna(0).to_numpy()
    s50, s200, v50 = d.close.rolling(50).mean().to_numpy(), d.close.rolling(200).mean().to_numpy(), pd.Series(v).rolling(50).mean().to_numpy()
    with np.errstate(all="ignore"):                                    # needed for the state Breakout, so nothing is lost here
        may = np.flatnonzero((v >= 1.4999 * v50) & (c >= s50 * .9999) & (c <= s200 * 1.5001))
    bars = [dict(date=str(t)[:10], open=float(o), high=float(h), low=float(l), close=float(x), volume=float(q))
            for t, o, h, l, x, q in zip(d.index, d.open, d.high, d.low, c, v)]
    base, out = [dict(close=float(x)) for x in idx], []
    for t in may[may >= max(start, 222)]:
        a = max(0, t - 259)
        H = bars[a:t + 1][::-1]
        p = calculate_vcp_pattern(H, **NUM[kind])
        if not p.get("valid_vcp") or not p.get("pivot_price") or c[t] < p["pivot_price"]:
            continue
        rs = calculate_relative_strength(H, base[a:t + 1][::-1])
        q = dict(price=float(c[t]), yearHigh=max(x["high"] for x in H[:252]), yearLow=min(x["low"] for x in H[:252]))
        tt = calculate_trend_template(H, q, rs_rank=rs.get("rs_rank_estimate", 0))
        if not tt.get("passed"):
            continue
        vol = calculate_volume_pattern(H[:120], pivot_price=p["pivot_price"], contractions=p["contractions"])
        low, big = p["contractions"][-1]["low_price"], vol.get("breakout_volume_detected", False)
        pv = calculate_pivot_proximity(float(c[t]), p["pivot_price"], low, big)
        s2 = tt.get("sma200")
        st = compute_execution_state(pv["distance_from_pivot_pct"], float(c[t]), tt.get("sma50"), s2, (c[t] - s2) / s2 * 100 if s2 else None, low, big)["state"]
        dry, risk = vol.get("dry_up_ratio"), pv.get("risk_pct")
        if st == "Breakout" and dry is not None and dry <= 1 and risk and 0 < risk <= 15:
            out.append((int(t), float(pv["stop_loss_price"]), float(p["pivot_price"])))
    return out


def line(o, h, l, c, e, j, stop, hold=V.H):
    """Bought at the open of row j. Sold at the stop, or at the next open after a close under line e, or at the close of the last session."""
    end, go = j + hold - 1, False
    for k in range(j, len(c)):
        if h[k] == l[k] and k > j and c[k] < c[k - 1] * .982:
            continue
        if go or k > end:
            return "line" if go else "timeout", o[k], k
        if l[k] <= stop or (k > j and c[k - 1] <= stop):
            return "stop", min(o[k], stop) if k > j else stop, k
        if k == end:
            return "timeout", c[k], k
        go = c[k] < e[k]
    return "open", c[-1], len(c) - 1


def work(s):
    d = V.frame(G["W"], s)
    day, n = [str(t.date()) for t in d.index], len(d)
    a = {k: d[x].to_numpy() for k, x in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"))}
    e21, start = d.close.ewm(span=21, adjust=False).mean().to_numpy(), int(d.index.searchsorted(pd.Timestamp(SINCE)))
    dead = n and len(G["ix"]) - 1 - G["ix"].get_loc(d.index[-1]) >= 15
    idx, val, raw, res = G["idx"].reindex(d.index).ffill().bfill().to_numpy(), d.v20.to_numpy(), d.raw.to_numpy(), []
    for kind in SETS:
        S = V.signals(d, start=start) if kind == "ours" else screener(d, idx, kind, start)
        for way in ("2x", "line"):
            free = -1
            for t, sl, _ in S:
                if t <= free or t + 1 >= n or not val[t] >= 1 or not raw[t] >= 20:
                    continue
                j, q = t + 1, a["o"][t + 1]
                if (a["h"][j] == a["l"][j] and q > a["c"][t] * 1.018) or q <= sl:
                    continue
                why, px, k = V.follow(a["o"], a["h"], a["l"], a["c"], j, sl) if way == "2x" else line(a["o"], a["h"], a["l"], a["c"], e21, j, sl)
                if why == "open" and dead:
                    why, px = "gone", a["c"][-1] * .8
                free = k
                res.append(dict(set=kind, way=way, symbol=s, signal=day[t], stop=float(sl), value_cr=float(val[t]), entry_date=day[j], entry=float(q), risk=float((q - sl) / q * 100), reason=why,
                                exit=float(px), exit_date=day[k], days=k - j + 1, pct=float((px / q - 1) * 100 - V.COST * 100), mom=float(a["c"][t] / a["c"][max(0, t - 126)] - 1)))
    return res


def spread(L, n=4000):
    """Middle 95% of the average result when whole months are drawn again at random."""
    m = {}
    for x in L:
        m.setdefault(x["signal"][:7], []).append(x["pct"])
    K, g = [np.array(v) for v in m.values()], np.random.default_rng(1)
    if len(K) < 10:
        return None
    S, N = np.array([k.sum() for k in K]), np.array([len(k) for k in K])
    i = g.integers(0, len(K), (n, len(K)))
    return [round(float(x), 2) for x in np.percentile(S[i].sum(1) / N[i].sum(1), [2.5, 97.5])]


def study(W, idx, funds, procs=None):
    G.update(W=W, ix=W["c"].index, idx=idx)
    names = [s for s in W["c"].columns if s not in funds and not M.FUND.search(s) and W["c"][s].notna().sum() > 130]
    t0 = time.time()
    with mp.get_context("fork").Pool(procs) as pool:
        T = [x for r in pool.map(work, names, chunksize=8) for x in r]
    print("stocks", len(names), "seconds", round(time.time() - t0), flush=True)
    out = dict(generated=dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST"), since=SINCE, until=str(W["c"].index[-1].date()), stocks=len(names), results={}, trades={})
    for kind in SETS:
        for way in ("2x", "line"):
            L = [x for x in T if x["set"] == kind and x["way"] == way]
            D = [x for x in L if x["reason"] != "open"]
            r = dict(all=V.summ(L), open=len(L) - len(D), spread=spread(D), first=V.summ([x for x in L if x["signal"] < SPLIT]), second=V.summ([x for x in L if x["signal"] >= SPLIT]),
                     over_10cr=V.summ([x for x in L if x["value_cr"] >= 10]), years={y: V.summ([x for x in L if x["signal"][:4] == y]) for y in sorted({x["signal"][:4] for x in L})})
            r["account"], eq = V.account(L, W, SINCE) if D else ({}, [])
            out["results"][f"{kind} {way}"] = r
            out["trades"][f"{kind} {way}"] = [[x["symbol"], x["signal"], round(x["entry"], 2), round(x["stop"], 2), x["exit_date"], round(x["exit"], 2), x["reason"], round(x["pct"], 2)] for x in sorted(L, key=lambda x: x["signal"], reverse=True)]
    return out


def index_closes(ix):
    import yfinance as yf
    for _ in range(4):
        y = yf.download("^NSEI", start="2010-01-01", interval="1d", auto_adjust=False, progress=False)
        if len(y) > 3000:
            break
        time.sleep(20)
    c = y["Close"]
    c = c.iloc[:, 0] if getattr(c, "ndim", 1) > 1 else c
    c.index = pd.DatetimeIndex([t.date() for t in c.index])
    c = c[~c.index.duplicated(keep="last")].dropna()
    print("NIFTY days", len(c), str(c.index[0].date()), str(c.index[-1].date()), flush=True)
    if len(c) < 3000:
        raise SystemExit("no index history")
    return c.reindex(ix.union(c.index)).ffill().reindex(ix)


if __name__ == "__main__":
    sys.path.append(sys.argv[1])
    now = dt.datetime.now(R.IST)
    W, funds = V.load(dt.date(2010, 6, 1), now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1))
    res = study(W, index_closes(W["c"].index), funds)
    (R.OUT / "vcp_compare.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print(json.dumps(res["results"], indent=1, default=float)[:6000])
