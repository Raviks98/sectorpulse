"""Daily-chart exhaustion shorts. A test only; nothing here is on the dashboard.

Idea A (F&O stocks, ten years of daily bars): a stock that has run up fast and then shows its first weakness is sold short at the NEXT day's open.
Signals (all use data up to the signal day only):
  run      : 5-day gain of 2 or 3 "units" (one unit = the stock's usual daily high-to-low range) AND the day closes under the previous day's low
  extended : the close is 2 or 3 units above its 20-day average AND the day closes under the previous day's low
  climax   : a volume day of 2.5x the 50-day average in the last 5 days, a 5-day gain of 2 units, AND the weak close
  at high  : within 5% of the 52-week high, a 5-day gain of 2 units, AND the weak close
  streak   : 4 or 5 up-closes in a row, then the weak close
  no trigger (control): 5-day gain 3 units and 3 units above the 20-day average, with no weak-close needed
Market filters: any day, Nifty under its 50-day average, Nifty under its 200-day average, Nifty's 5-day change in its weakest quarter (limit from train days only).
Exits: cover at the close of day 1, 3 or 5 after entry, or a stop at the signal day's high with a 2R target and a 5-day time exit (stop counts first).
Costs 0.10% round trip (futures style). One trade per stock per 5 trading days.
Idea B (Nifty itself): the same signals on the Nifty 50 index, for very few trades, costs 0.05%.
Fair-play rules, fixed before the run:
  * Train = up to 31 Dec 2022. Test = 2023 to 17 Dec 2025. LOCKED = 18 Dec 2025 onward, looked at only for rules that already pass on train and test.
  * A rule SURVIVES only if: train trades >= 300, train avg >= 0.20% after costs, train day-level t >= 2.0, test trades >= 150, test avg >= 0.15%, test profit factor >= 1.15.
  * Luck check: the sweep is repeated 3 times with the stocks shuffled inside each day.
  * Control: the average of shorting EVERY eligible stock on EVERY day, so the drift of rising stocks is visible.
Survivorship caveat: the list is today's F&O names, so stocks that fell out earlier are missing. Educational use only. Past results do not promise future results.
Output: docs/data/daily_short_lab.json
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

COST, INDEX_COST, COOL = 0.0010, 0.0005, 5
TRAIN_END, LOCK_FROM = "2022-12-31", "2025-12-18"
MIN_VAL_CR, MIN_PRICE = 20.0, 50.0
NULL_RUNS = 3
CRIT = dict(n_train=300, mean_train=0.20, t_train=2.0, n_test=150, mean_test=0.15, pf_test=1.15)
ICRIT = dict(n_train=15, mean_train=0.20, n_test=8, mean_test=0.15)
EXITS = ("close day 1", "close day 3", "close day 5", "stop at signal-day high, 2R target, 5 days")


def sh(a, k):
    """Value k days later (NaN at the end)."""
    out = np.full(a.shape, np.nan)
    if k == 0:
        return a.astype(float).copy()
    out[:-k] = a[k:]
    return out


def r_exit(o, h, l, c, cost, days=5, rmult=2.0):
    """Short at the next open, stop at the signal day's high, target rmult x risk below, time exit at the close of day days. Stop first when a bar touches both."""
    ent, stop = sh(o, 1), h.astype(float)
    risk = stop - ent
    ok = np.isfinite(ent) & np.isfinite(stop) & (risk > 0)
    tgt = ent - rmult * risk
    px_out = np.full(o.shape, np.nan)
    done = ~ok
    with np.errstate(invalid="ignore"):
        for k in range(1, days + 1):
            ok_, hk, lk = sh(o, k), sh(h, k), sh(l, k)
            stopped = (hk >= stop) & ~done
            hit = (lk <= tgt) & ~done
            new = stopped | hit
            px = np.where(stopped, np.where(ok_ > stop, ok_, stop), np.where(ok_ < tgt, ok_, tgt))
            px_out = np.where(new, px, px_out)
            done = done | new
        px_out = np.where(~done, sh(c, days), px_out)
        net = (ent - px_out) / ent - cost
    net[~ok] = np.nan
    net[~np.isfinite(px_out)] = np.nan
    return net


def build_nets(o, h, l, c, cost):
    ent = sh(o, 1)
    nets = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for n in (1, 3, 5):
            nets.append((ent - sh(c, n)) / ent - cost)
    nets.append(r_exit(o, h, l, c, cost))
    return nets


def cooldown(mask):
    out = np.zeros(mask.shape, bool)
    for s in range(mask.shape[1]):
        last = -999
        for t in np.flatnonzero(mask[:, s]):
            if t - last >= COOL:
                out[t, s] = True
                last = t
    return out


def dstats(x, di, T):
    n = len(x)
    if n == 0:
        return None
    cnt = np.bincount(di, minlength=T)
    sm = np.bincount(di, weights=x, minlength=T)
    ok = cnt > 0
    dm = sm[ok] / cnt[ok]
    t = None
    if len(dm) > 2 and dm.std(ddof=1) > 0:
        t = float(dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))))
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return dict(n=int(n), days=int(ok.sum()), mean=float(x.mean() * 100), t=t, pf=float(w / l) if l > 0 else None, win=float((x > 0).mean() * 100))


def rd(s):
    return None if s is None else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def evaluate(net, mask, sets, T):
    out = {}
    m = mask & np.isfinite(net)
    for nm, ds in sets.items():
        ti, si = np.nonzero(m & ds[:, None])
        out[nm] = dstats(net[ti, si], ti, T)
    return out


def passes(tr, te, crit=CRIT):
    if not tr or not te:
        return False
    ok = tr["n"] >= crit["n_train"] and tr["mean"] >= crit["mean_train"] and te["n"] >= crit["n_test"] and te["mean"] >= crit["mean_test"]
    if "t_train" in crit:
        ok = ok and (tr["t"] or 0) >= crit["t_train"] and (te["pf"] or 0) >= crit["pf_test"]
    return bool(ok)


def split_sets(dates):
    d = pd.DatetimeIndex(dates)
    tr = np.asarray(d <= pd.Timestamp(TRAIN_END))
    lk = np.asarray(d >= pd.Timestamp(LOCK_FROM))
    te = ~tr & ~lk
    return tr, te, lk


def panel(frames):
    cols = {}
    for k in ("open", "high", "low", "close", "volume"):
        ser = {}
        for s, d in frames.items():
            ix = pd.DatetimeIndex(d.index)
            if ix.tz is not None:
                ix = ix.tz_localize(None)
            x = pd.Series(d[k].to_numpy(float), index=ix.normalize())
            ser[s] = x[~x.index.duplicated(keep="last")]
        cols[k] = pd.concat(ser, axis=1).sort_index()
    return cols


def signals(P):
    o, h, l, c, v = P["open"], P["high"], P["low"], P["close"], P["volume"]
    adr = (h / l - 1).rolling(20).mean().shift(1)
    z5 = (c / c.shift(5) - 1) / adr
    ext = (c / c.rolling(20).mean() - 1) / adr
    vavg = v.rolling(50).mean().shift(1)
    vcl = v.rolling(5).max() / vavg
    nh = c >= 0.95 * h.rolling(252, min_periods=200).max()
    up = (c > c.shift(1)).to_numpy()
    st = np.zeros(up.shape)
    for t in range(1, len(up)):
        st[t] = np.where(up[t], st[t - 1] + 1, 0)
    streak = pd.DataFrame(st, index=c.index, columns=c.columns).shift(1)
    wk = c < l.shift(1)
    value = (c * v).rolling(20).mean() / 1e7
    elig = (value >= MIN_VAL_CR) & (c >= MIN_PRICE) & adr.notna() & c.notna()
    sg = [("run: 5-day gain 2 units + weak close", (z5 >= 2) & wk), ("run: 5-day gain 3 units + weak close", (z5 >= 3) & wk),
          ("extended: 2 units above 20-day average + weak close", (ext >= 2) & wk), ("extended: 3 units above 20-day average + weak close", (ext >= 3) & wk),
          ("volume climax + 5-day gain 2 units + weak close", (vcl >= 2.5) & (z5 >= 2) & wk),
          ("near 52-week high + 5-day gain 2 units + weak close", nh & (z5 >= 2) & wk),
          ("4 up-closes in a row, then weak close", (streak >= 4) & wk), ("5 up-closes in a row, then weak close", (streak >= 5) & wk),
          ("control, no weak close needed: 5-day gain 3 units and 3 units extended", (z5 >= 3) & (ext >= 3))]
    return [(n, m.to_numpy(bool)) for n, m in sg], elig.to_numpy(bool)


def glitch_mask(c):
    ret = c.pct_change().abs() > 0.35
    return (ret.astype(float).rolling(7).max().shift(-5) > 0).to_numpy()


def shuffle_days(net, rng):
    out = net.copy()
    for t in range(net.shape[0]):
        idx = np.flatnonzero(np.isfinite(net[t]))
        if len(idx) > 1:
            out[t, idx] = net[t, rng.permutation(idx)]
    return out


def regimes(idx_close, dates, tr):
    x = idx_close.reindex(dates).ffill()
    t5 = (x / x.shift(5) - 1).to_numpy()
    lo = float(np.nanquantile(t5[tr], 0.25))
    below50 = (x < x.rolling(50).mean()).to_numpy()
    below200 = (x < x.rolling(200).mean()).to_numpy()
    return [("any day", np.ones(len(dates), bool)), ("Nifty under its 50-day average", below50), ("Nifty under its 200-day average", below200),
            ("Nifty 5-day change in its weakest quarter", np.isfinite(t5) & (t5 <= lo))], lo


def analyze(frames, nifty, src):
    t0 = time.time()
    P = panel(frames)
    dates = P["close"].index
    T = len(dates)
    tr, te, lk = split_sets(dates)
    sets_fit, sets_all = {"train": tr, "test": te}, {"train": tr, "test": te, "locked": lk}
    sg, elig = signals(P)
    bad = glitch_mask(P["close"])
    o, h, l, c = (P[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    nets = [np.where(bad, np.nan, n) for n in build_nets(o, h, l, c, COST)]
    valid_entry = np.isfinite(sh(o, 1))
    regs, lo = regimes(nifty["close"], dates, tr)
    base_mask = elig & valid_entry
    control = [dict(exit=EXITS[i], **{k: rd(v) for k, v in evaluate(nets[i], base_mask, sets_all, T).items()}) for i in range(4)]
    rows, combos = [], []
    for sname, sm in sg:
        for rname, rg in regs:
            mask = cooldown(base_mask & sm & rg[:, None])
            for i in range(4):
                r = evaluate(nets[i], mask, sets_fit, T)
                if r["train"] and r["train"]["n"] >= 100:
                    rows.append(dict(signal=sname, regime=rname, exit=EXITS[i], train=r["train"], test=r["test"], ok=passes(r["train"], r["test"])))
                    combos.append((len(rows) - 1, mask, nets[i]))
    rng = np.random.default_rng(11)
    null_pass = [0] * NULL_RUNS
    masks_cache = {}
    for sname, sm in sg:
        for rname, rg in regs:
            masks_cache[(sname, rname)] = cooldown(base_mask & sm & rg[:, None])
    for k in range(NULL_RUNS):
        for i in range(4):
            nn = shuffle_days(nets[i], rng)
            for mk in masks_cache.values():
                r = evaluate(nn, mk, sets_fit, T)
                if r["train"] and r["train"]["n"] >= 100 and passes(r["train"], r["test"]):
                    null_pass[k] += 1
    surv = []
    for i, mask, net in combos:
        if rows[i]["ok"]:
            rows[i]["locked"] = evaluate(net, mask, {"locked": lk}, T)["locked"]
            surv.append(rows[i])

    def fmt(rw):
        return dict(signal=rw["signal"], regime=rw["regime"], exit=rw["exit"], train=rd(rw["train"]), test=rd(rw["test"]), locked=rd(rw.get("locked")))

    top = sorted([r for r in rows if (r["train"]["t"] or -9) > 0], key=lambda r: -(r["train"]["t"] or 0))[:12]
    both = sum(1 for r in rows if r["train"]["mean"] > 0 and r["test"] and r["test"]["mean"] > 0)
    res = dict(stocks=len(frames), universe=src, first=str(dates[0])[:10], last=str(dates[-1])[:10], days=dict(train=int(tr.sum()), test=int(te.sum()), locked=int(lk.sum())),
               nifty_weak_5day_limit_pct=round(lo * 100, 3), cost_pct=COST * 100, criteria=CRIT, control_short_every_eligible_stock_every_day=control,
               tested=dict(rows_with_enough_trades=len(rows), positive_on_train_and_test=both, survivors=len(surv), luck_check_survivors_per_run=null_pass),
               survivors=[fmt(r) for r in sorted(surv, key=lambda r: -r["test"]["mean"])], best_on_train=[fmt(r) for r in top])
    print("A done", int(time.time() - t0), "s")
    return res, P, regs


def analyze_index(nifty, P_dates, regs):
    """Idea B: the same signals on the Nifty 50 itself."""
    d = nifty.copy()
    d.index = pd.DatetimeIndex(d.index).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]
    adr = (h / l - 1).rolling(20).mean().shift(1)
    z5 = (c / c.shift(5) - 1) / adr
    ext = (c / c.rolling(20).mean() - 1) / adr
    wk = c < l.shift(1)
    dates = d.index
    T = len(dates)
    tr, te, lk = split_sets(dates)
    sets_fit, sets_all = {"train": tr, "test": te}, {"train": tr, "test": te, "locked": lk}
    nets = build_nets(o.to_numpy(float)[:, None], h.to_numpy(float)[:, None], l.to_numpy(float)[:, None], c.to_numpy(float)[:, None], INDEX_COST)
    valid = np.isfinite(sh(o.to_numpy(float)[:, None], 1))
    r_, _ = regimes(c, dates, tr)
    sg = [("5-day gain 1.5 units + weak close", (z5 >= 1.5) & wk), ("5-day gain 2 units + weak close", (z5 >= 2) & wk), ("5-day gain 3 units + weak close", (z5 >= 3) & wk),
          ("1.5 units above 20-day average + weak close", (ext >= 1.5) & wk), ("2.5 units above 20-day average + weak close", (ext >= 2.5) & wk)]
    rows = []
    for sname, sm in sg:
        for rname, rg in r_[:2]:
            mask = cooldown(valid & sm.to_numpy(bool)[:, None] & rg[:, None])
            for i in range(4):
                r = evaluate(nets[i], mask, sets_all, T)
                tr_, te_ = r["train"], r["test"]
                ok = passes(tr_, te_, ICRIT)
                rows.append(dict(signal=sname, regime=rname, exit=EXITS[i], train=rd(tr_), test=rd(te_), locked=rd(r["locked"]) if ok else None, passes_small_sample_bar=ok))
    rows.sort(key=lambda r: -((r["test"] or {}).get("mean") or -9))
    return dict(note="Nifty 50 short only; very few trades, so every number here is low-confidence. Locked days shown only for rules that pass the small-sample bar.", criteria=ICRIT,
                combinations=len(rows), passing=[r for r in rows if r["passes_small_sample_bar"]], best_on_test=rows[:8])


def fno_symbols():
    import run
    syms, src = [], "NSE F&O list"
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
        src = "bundled list config/universe.txt"
    return syms, src


def fetch_nifty():
    import yfinance as yf
    x = yf.download("^NSEI", period="10y", interval="1d", auto_adjust=False, progress=False)
    if isinstance(x.columns, pd.MultiIndex):
        x.columns = [c[0] for c in x.columns]
    x.columns = [str(c).lower() for c in x.columns]
    x = x[["open", "high", "low", "close"]].dropna()
    x.index = pd.DatetimeIndex(x.index).tz_localize(None) if pd.DatetimeIndex(x.index).tz is not None else pd.DatetimeIndex(x.index)
    return x


def main():
    import run
    t0 = time.time()
    syms, src = fno_symbols()
    frames = run.fetch(syms, period="10y", min_len=300)
    print("symbols", len(syms), "loaded", len(frames), src, int(time.time() - t0), "s", flush=True)
    nifty = fetch_nifty()
    print("nifty rows", len(nifty), str(nifty.index[0])[:10], str(nifty.index[-1])[:10], flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, P, regs = analyze(frames, nifty, src)
        res["idea_b_nifty"] = analyze_index(nifty, P["close"].index, regs)
    res["generated"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST")
    res["note"] = "In-sample research on today's F&O names (survivorship). Many rules were tried; the luck check shows how many pass by chance. Not a forecast."
    (OUT / "daily_short_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("A: tested", res["tested"])
    print("control", res["control_short_every_eligible_stock_every_day"])
    for r in res["survivors"][:10]:
        print("SURVIVOR", r)
    print("B passing:", len(res["idea_b_nifty"]["passing"]), "of", res["idea_b_nifty"]["combinations"])
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
