"""Research only, on its own branch. Nothing here is read by the dashboard, the live scans or main.
Every rule below was written down before any result was seen. Three periods:
  train  up to 31 Dec 2022   choose here
  check  2023 to 17 Dec 2025 look once, for the rules chosen on train
  final  from 18 Dec 2025    the year that earlier labs never touched, one look for one rule
research/stage.json says which period may be printed and for which rules.
Signals use only what is known at the close of day t. Swing trades: buy at the open of t+1, sell at the open after the exit signal.
Intraday trades: decided at the open from the gap and yesterday's numbers, closed at that day's close.
At most 5 new positions a day and 10 at once. Data: Yahoo daily bars, today's listed stocks only (survivorship flatters every long rule)."""
import json, pathlib, sys, warnings, itertools
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent
TRAIN_END, FINAL_START = pd.Timestamp("2022-12-31"), pd.Timestamp("2025-12-18")
COST = dict(swing=0.40, intra=0.20, night=0.35)
SLOTS, PER_DAY = 10, 5


def panel(df):
    P = {k: df.pivot_table(index=df.index, columns="sym", values=k, aggfunc="last").sort_index().astype("float64") for k in "ohlcv"}
    keep = P["c"].notna().sum(axis=1) > 0.3 * P["c"].notna().sum(axis=1).rolling(20, min_periods=1).max()
    P = {k: v[keep] for k, v in P.items()}
    c, o, h, l, v = (P[k] for k in "chlov"[0:1] + "ohlv")
    r = c.pct_change(fill_method=None)
    bad = r.abs() > 0.35
    r = r.where(~bad)
    val = (c * v / 1e7).rolling(20, min_periods=15).mean()
    D = dict(o=o, h=h, l=l, c=c, r=r, val=val, v=v)
    D["bad"] = bad | bad.shift(-1).fillna(False)
    D["elig"] = (val >= 10) & (c >= 50) & (c.notna().rolling(260, min_periods=1).sum() >= 200)
    tr = np.maximum(h, c.shift(1)) - np.minimum(l, c.shift(1))
    D["atr"] = tr.rolling(20, min_periods=15).mean() / c                     # as a share of price
    comp = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(250) - 1)
    D["rs"] = comp.where(D["elig"]).rank(axis=1, pct=True) * 100
    D["ma5"], D["ma20"], D["ma200"] = c.rolling(5).mean(), c.rolling(20).mean(), c.rolling(200, min_periods=180).mean()
    up, dn = r.clip(lower=0), -r.clip(upper=0)
    D["rsi2"] = 100 * up.rolling(2).mean() / (up.rolling(2).mean() + dn.rolling(2).mean())
    ew = r.where(D["elig"].shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
    D["ew"] = ew
    D["m5"] = (1 + ew).rolling(5).apply(np.prod, raw=True) - 1
    D["br"] = (c > D["ma20"]).where(D["elig"]).mean(axis=1) * 100
    D["cut25"] = float(np.nanquantile(D["m5"][D["m5"].index <= TRAIN_END].iloc[260:], 0.25))
    return D


def rules(D):
    """name -> dict(sig = days x stocks yes/no, score = higher is taken first, kind, exit)"""
    c, r, atr, rs, el = D["c"], D["r"], D["atr"], D["rs"], D["elig"]
    weak = pd.Series(D["m5"] <= D["cut25"], index=c.index)
    up = c > D["ma200"]
    row = lambda s: pd.DataFrame(np.repeat(s.values[:, None], c.shape[1], 1), index=c.index, columns=c.columns)
    W = row(weak)
    d1 = r / atr.shift(1)
    d3 = (c / c.shift(3) - 1) / (atr.shift(3) * np.sqrt(3))
    lead = el & up & (rs >= 80)
    R = {}
    for tag, d, k in (("one-day drop", d1, 1.0), ("three-day drop", d3, 1.5)):
        for ex in ("5d", "bounce"):
            R[f"Leaders on sale, {tag}, exit {ex}"] = dict(sig=lead & W & (d <= -k), score=-d, kind="swing", exit=ex)
    for ex in ("5d", "bounce"):
        R[f"Leader drop in any market, exit {ex}"] = dict(sig=lead & (d1 <= -1), score=-d1, kind="swing", exit=ex)
    R["Leader oversold (RSI2 under 10), weak market"] = dict(sig=lead & W & (D["rsi2"] < 10), score=rs, kind="swing", exit="bounce")
    R["Leader oversold (RSI2 under 10), any market"] = dict(sig=lead & (D["rsi2"] < 10), score=rs, kind="swing", exit="bounce")
    b = D["br"]
    turn = pd.Series((b.shift(1) <= 15) & (b > b.shift(1)), index=c.index)
    for ex in ("10d", "20d"):
        R[f"Washout turn: buy top leaders, exit {ex}"] = dict(sig=el & up & (rs >= 90) & row(turn), score=rs, kind="swing", exit=ex)
    panic = pd.Series(D["ew"] <= -0.025, index=c.index)
    for ex in ("5d", "bounce"):
        R[f"Day after a panic day, leaders, exit {ex}"] = dict(sig=lead & row(panic), score=-d1, kind="swing", exit=ex)
    # decided at today's open, so everything else is yesterday's
    y = lambda x: x.shift(1)
    gap = (D["o"] / y(c) - 1) / y(atr)
    big = y(D["val"]) >= 20
    yl, yb = y(lead).fillna(False).astype(bool), y(el).fillna(False).astype(bool) & big
    yW = y(W).fillna(False).astype(bool)
    R["Gap-down leader, buy open sell close, any market"] = dict(sig=yl & big & (gap <= -0.75), score=-gap, kind="intra", side=1)
    R["Gap-down leader, buy open sell close, weak market"] = dict(sig=yl & big & yW & (gap <= -0.75), score=-gap, kind="intra", side=1)
    R["Gap-down any stock, buy open sell close, weak market"] = dict(sig=yb & yW & (gap <= -0.75), score=-gap, kind="intra", side=1)
    R["Gap-up laggard, sell open cover close"] = dict(sig=yb & (y(rs) <= 50) & (gap >= 1), score=gap, kind="intra", side=-1)
    R["Gap-up any stock, sell open cover close"] = dict(sig=yb & (gap >= 1), score=gap, kind="intra", side=-1)
    clv = (c - D["l"]) / (D["h"] - D["l"]).where(D["h"] > D["l"])
    R["Overnight: leader dropped in weak market"] = dict(sig=lead & W & (d1 <= -1), score=-d1, kind="night")
    R["Overnight: leader closing at its high"] = dict(sig=el & up & (rs >= 90) & (clv >= 0.9) & (d1 >= 1), score=d1, kind="night")
    return R


def exit_index(D, kind_exit):
    if kind_exit.endswith("d"):
        return int(kind_exit[:-1]), None
    return 10, (D["c"] > D["ma5"]).values


def trades(D, R, delay_close=False):
    idx = D["c"].index
    o, h, l, c, bad, atr = (D[k].values for k in ("o", "h", "l", "c", "bad", "atr"))
    sig, sc = R["sig"].values & ~bad, R["score"].values
    T, N = c.shape
    out = []
    if R["kind"] == "intra":
        for t in range(1, T):
            j = np.flatnonzero(sig[t] & np.isfinite(sc[t]) & np.isfinite(o[t]) & np.isfinite(c[t]) & (h[t] > l[t]))
            j = j[np.argsort(-sc[t][j])][:PER_DAY]
            for s in j:
                g = R["side"] * (c[t, s] / o[t, s] - 1) * 100
                if R["side"] < 0:                                   # a short carries a stop one usual range above the open
                    a = atr[t - 1, s]
                    if h[t, s] >= o[t, s] * (1 + a):
                        g = -a * 100
                out.append((t, s, t, g, o[t, s]))
        return out
    if R["kind"] == "night":
        for t in range(T - 1):
            j = np.flatnonzero(sig[t] & np.isfinite(sc[t]) & np.isfinite(o[t + 1]) & (h[t] > l[t]))
            j = j[np.argsort(-sc[t][j])][:PER_DAY]
            out += [(t, s, t + 1, (o[t + 1, s] / c[t, s] - 1) * 100, c[t, s]) for s in j]
        return out
    maxh, early = exit_index(D, R["exit"])
    held = {}
    for t in range(T - 1):
        held = {s: e for s, e in held.items() if e > t + 1}         # sold at the open of e, the slot is free that morning
        j = np.flatnonzero(sig[t] & np.isfinite(sc[t]))
        j = [s for s in j[np.argsort(-sc[t][j])] if s not in held][:PER_DAY]
        for s in j:
            if len(held) >= SLOTS:
                break
            e = t + 1
            if not (np.isfinite(o[e, s]) and h[e, s] > l[e, s]):     # not traded or locked all day
                continue
            x = None
            for k in range(e, min(e + maxh, T - 1)):
                last = k == e + maxh - 1
                if (last or (early is not None and early[k, s])) and np.isfinite(o[k + 1, s]):
                    x = k + 1
                    break
            if x is None:
                q = [k for k in range(min(e + maxh, T), min(e + maxh + 10, T)) if np.isfinite(o[k, s])]
                if not q:
                    continue                                         # still open at the end of the data
                x = q[0]
            if bad[e:x + 1, s].any():
                continue
            held[s] = x
            out.append((e, s, x, (o[x, s] / o[e, s] - 1) * 100, o[e, s]))
    return out


def stats(tr, idx, cost):
    if len(tr) < 5:
        return dict(n=len(tr))
    d = pd.DataFrame(tr, columns=["t", "s", "x", "g", "p"])
    d["net"], d["day"] = d["g"] - cost, idx[d["t"].values]
    w, ls = d.net[d.net > 0], d.net[d.net <= 0]
    day = d.groupby("day").net
    tot = day.sum().sort_values(ascending=False)
    wk = d.groupby(d["day"].dt.to_period("W")).net.mean()
    yr = {str(y): [int(len(g)), round(float((g > 0).mean() * 100), 1), round(float(g.mean()), 2), round(float(g[g > 0].sum() / max(1e-9, -g[g <= 0].sum())), 2)] for y, g in d.groupby(d.day.dt.year).net}
    eq = d.sort_values("x").net.cumsum() / SLOTS
    return dict(n=int(len(d)), days=int(d.day.nunique()), win=round(float(len(w) / len(d) * 100), 1), avg=round(float(d.net.mean()), 3), med=round(float(d.net.median()), 3),
                pf=round(float(w.sum() / max(1e-9, -ls.sum())), 2), avg_win=round(float(w.mean()), 2) if len(w) else None, avg_loss=round(float(ls.mean()), 2) if len(ls) else None,
                week_t=round(float(wk.mean() / wk.std(ddof=1) * len(wk) ** .5), 2) if len(wk) > 5 else None, no_best3=round(float(tot.iloc[3:].sum()), 1), total=round(float(d.net.sum()), 1),
                capital_dip=round(float((eq.cummax() - eq).max()), 1), hold=round(float((d.x - d.t).mean()), 1), years=yr)


def part(tr, idx, name):
    f = {"train": lambda d: d <= TRAIN_END, "check": lambda d: TRAIN_END < d < FINAL_START, "final": lambda d: d >= FINAL_START}[name]
    return [t for t in tr if f(idx[t[0]])]


def main():
    df = pd.read_parquet(sys.argv[1])
    st = json.loads((ROOT / "stage.json").read_text())
    if st["show"] != "final":
        df = df[df.index < FINAL_START]                               # the last year is not even loaded before its turn
    if st["show"] == "train":
        df = df[df.index <= TRAIN_END]
    D = panel(df)
    if st.get("probe"):
        sys.path.insert(0, str(ROOT))
        import importlib
        R = importlib.import_module(st["probe"]).run(D)
        (ROOT / f"result_{st['id']}.json").write_text(json.dumps(R, indent=0, default=float))
        print(json.dumps(R, default=float)[:20000])
        return
    RR = rules(D)
    idx = D["c"].index
    res = dict(stage=st, first=str(idx[0].date()), last=str(idx[-1].date()), stocks=int(D["c"].shape[1]), elig_now=int(D["elig"].iloc[-1].sum()), weak_cut_pct=round(D["cut25"] * 100, 3), rules={})
    for name, R in RR.items():
        if st.get("only") and name not in st["only"]:
            continue
        tr = trades(D, R)
        cost = COST[R["kind"]]
        res["rules"][name] = {st["show"]: stats(part(tr, idx, st["show"]), idx, cost)}
        print(name, res["rules"][name][st["show"]], flush=True)
    (ROOT / f"result_{st['id']}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
