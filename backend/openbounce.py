"""Open Bounce: a paper-only intraday rule. A learned score picks stocks that opened too low; bought in the opening auction, sold the same day. Educational use only; no orders are placed.

Stocks: price 50+, 20 crore or more a day, 200+ days of history, no close at a 5, 10 or 20% circuit limit in the last 60 sessions.
Asked only about stocks that open 0.25 usual daily ranges or more away from their last close. 32 facts, all known at the opening price: how big the gap is, how much of it is the stock's own
and not the market's, how the stock usually moves after its open, its trend, volume and the market's last days.
The score is the expected move from the open to the close, in percent, beyond the average stock. BUY the 20 highest scores of 0.7 or more. Exit at the day end; safety stop two usual ranges lower.
Walk-forward: each year is scored by a model that was trained on earlier years only.

The price seen before the auction ends is not yet the opening price. The past test that counts (realistic) therefore decides on a price that is off by about 0.4%, orders with a limit 0.3% above it,
and counts a trade only when the real opening price was at or under that limit.

  python backend/openbounce.py          ten years of daily prices -> docs/data/openbounce_replay.json (by hand, the workflow "Open Bounce replay")
  python backend/openbounce.py prep     evening: the facts of every stock for the next market day -> openbounce_prep.json, and once a quarter a new model -> openbounce_model.json
The morning decision (morning, fills) runs on the PC from those two files and live prices. It needs numpy only."""
import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

SCORE, SLOTS, STOP, COST, PER, MINGAP, MAXGAP, FIRST = 0.7, 20, 2.0, 0.2, 7500, 0.25, 9.3, 2020
SEEN_SD, ROOM, DRAWS = 0.4, 0.3, 10          # how far the seen price is off, and how far over it the limit goes (both in %), and how often the past test is repeated
MODEL_DAYS = 90
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
RULE = dict(score=SCORE, slots=SLOTS, stop=STOP, cost_pct=COST, per=PER, min_value_cr=20, first_year=FIRST, seen_sd=SEEN_SD, room=ROOM)
FACTS = ("gap_r", "gap", "own_r", "mgap", "breadth", "own", "range", "r1", "r3", "r5", "r20", "r60", "rs", "high", "ma200", "rsi2", "clv", "vol", "value", "m5", "m1", "m20", "mvol",
         "night60", "day60", "day5", "night5", "body1", "gap1", "range1", "weekday", "price")
MORNING = ("gap_r", "gap", "own_r", "mgap", "breadth", "own")                          # known only once the opening price is; the rest is known the evening before


def facts(D):
    """(facts, allowed, liquid) as day x stock tables. Nothing after the opening price of the day is used in a fact."""
    o, h, l, c, v, a = (D[k] for k in ("o", "h", "l", "c", "v", "atr"))
    y = lambda x: x.shift(1)
    pc, a1 = y(c), y(a)
    gap, day, night = (o / pc - 1) * 100, c / o - 1, o / pc - 1
    elig = y(D["elig"]).fillna(False).astype(bool)
    mg = gap.where(elig).median(axis=1)
    ew = D["r"].where(elig).mean(axis=1).fillna(0)
    row = lambda s: pd.DataFrame(np.repeat(s.to_numpy(float)[:, None], c.shape[1], 1), c.index, c.columns)
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=.5, adjust=False).mean(), (-d).clip(lower=0).ewm(alpha=.5, adjust=False).mean()
    hi, lo = (h / pc - 1) * 100, (1 - l / pc) * 100
    top = sum(((hi - z).abs() < .13) & (c >= h * .9995) for z in (5, 10, 20)) > 0
    low = sum(((lo - z).abs() < .13) & (c <= l * 1.0005) for z in (5, 10, 20)) > 0
    F = dict(gap_r=gap / a1 / 100, gap=gap, own_r=gap.sub(mg, axis=0) / a1 / 100, mgap=row(mg), breadth=row((gap > 0).where(elig).mean(axis=1)), own=gap.sub(mg, axis=0), range=a1 * 100,
             r1=(pc / c.shift(2) - 1) / a1, r3=(pc / c.shift(4) - 1) / a1, r5=(pc / c.shift(6) - 1) / a1, r20=(pc / c.shift(21) - 1) / a1, r60=(pc / c.shift(61) - 1) / a1,
             rs=y(D["rs"]), high=pc / y(c.rolling(250, min_periods=200).max()), ma200=pc / y(D["ma200"]), rsi2=y(100 * up / (up + dn).where(up + dn > 0)),
             clv=y((c - l) / (h - l).where(h > l)), vol=y(c * v / 1e7 / D["val"]), value=np.log(y(D["val"]).clip(lower=.01)), m5=row(y(D["m5"]) * 100), m1=row(y(ew) * 100),
             m20=row(y((1 + ew).rolling(20, min_periods=1).apply(np.prod, raw=True) - 1) * 100), mvol=row(y(np.sqrt((ew ** 2).rolling(20, min_periods=1).mean())) * 100),
             night60=y(night.rolling(60, min_periods=45).mean()) / a1, day60=y(day.rolling(60, min_periods=45).mean()) / a1, day5=y(day.rolling(5, min_periods=3).sum()) / a1,
             night5=y(night.rolling(5, min_periods=3).sum()) / a1, body1=y(day) / a1, gap1=y(night) / a1, range1=y((h - l) / c) / a1,
             weekday=row(pd.Series(c.index.weekday, c.index)), price=np.log(pc))
    ok = elig & (y(D["val"]) >= 20) & (y((top | low).astype(int).rolling(60, min_periods=1).sum()) == 0) & F["r60"].notna() & F["day60"].notna()
    return F, ok, elig


def table(D):
    """One row per stock and day with the facts (FACTS), the target y and the results."""
    F, ok, elig = facts(D)
    o, h, l, c = (D[k] for k in "ohlc")
    pc, day, gap = c.shift(1), c / o - 1, F["gap"]
    row = lambda s: pd.DataFrame(np.repeat(s.to_numpy(float)[:, None], c.shape[1], 1), c.index, c.columns)
    t, j = np.nonzero((ok & (F["gap_r"].abs() >= MINGAP) & (gap.abs() < MAXGAP)).to_numpy())
    X = pd.DataFrame({k: F[k].to_numpy(float)[t, j] for k in FACTS})
    X.insert(0, "symbol", c.columns.to_numpy()[j])
    X.insert(0, "date", c.index[t])
    g = lambda x: x.to_numpy(float)[t, j]
    x, nxt = g(day) * 100, g(o.bfill().shift(-1))
    chg = (g(c) / g(pc) - 1) * 100
    locked = np.any([(-chg >= z - .12) & (-chg <= z + .03) for z in (5, 10, 20)], axis=0) & (g(c) <= g(l) * 1.0005)
    out = np.where(locked, (np.fmin(nxt, g(c)) / g(o) - 1) * 100 - 1, x)                       # no buyers at the close: out the next morning, 1% worse
    stop = STOP * X["range"].to_numpy()
    X["entry"], X["locked"] = g(o), locked
    X["result"] = np.where((1 - g(l) / g(o)) * 100 >= stop, -stop - .1, out) - COST
    X["y"] = np.clip(out, -10, 10) - row((day.where(elig & (day.abs() < .2))).mean(axis=1) * 100).to_numpy()[t, j]
    X["done"] = np.isfinite(x) & (np.abs(chg) <= 35) & (g(h) > g(l))
    return X


def fit(X, seeds=(1, 2, 3)):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    q = X[X.done]
    M = [H(max_iter=150, max_depth=4, learning_rate=.05, min_samples_leaf=300, l2_regularization=200, max_bins=32, max_features=.5, early_stopping=False, random_state=s) for s in seeds]
    half = [np.isin(q.date.to_numpy(), np.random.default_rng(s).choice(q.date.unique(), int(q.date.nunique() * .7), replace=False)) for s in seeds]      # whole days, as stocks move together
    return [m.fit(q.loc[k, list(FACTS)], q.y[k]) for m, k in zip(M, half)]


def score(M, X):
    return np.mean([m.predict(X[list(FACTS)]) for m in M], axis=0) if len(X) else np.array([])


def portable(M):
    """The model as plain numbers, so that the PC needs no extra program: for every tree a list of [fact, limit, left, right, empty goes left] or [value]."""
    trees = []
    for m in M:
        for (p,) in m._predictors:
            trees.append([[float(n["value"])] if n["is_leaf"] else [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]), int(n["missing_go_to_left"])] for n in p.nodes])
    return dict(facts=list(FACTS), models=len(M), base=float(sum(np.ravel(m._baseline_prediction)[0] for m in M)), trees=trees)


def score_portable(P, X):
    """X: one row per stock, the facts in the order of P["facts"]. The same numbers as score()."""
    X = np.asarray(X, float).reshape(-1, len(P["facts"]))
    out, all_ = np.full(len(X), P["base"]), np.arange(len(X))
    for T in P["trees"]:
        todo = [(0, all_)]
        while todo:
            k, i = todo.pop()
            n = T[k]
            if len(n) == 1:
                out[i] += n[0]
            elif len(i):
                v = X[i, n[0]]
                left = np.where(np.isnan(v), bool(n[4]), v <= n[1])
                todo += [(n[2], i[left]), (n[3], i[~left])]
    return out / P["models"]


def pick(X, slots=SLOTS, least=SCORE):
    """The buys of each day, the best score first."""
    return X[X.score >= least].sort_values(["date", "score"], ascending=[True, False], kind="stable").groupby("date").head(slots)


def blur(X, g, sd=SEEN_SD):
    """The same morning seen a little wrong: every opening price is off by about sd percent, and with it everything that depends on the stock's own gap."""
    prev = X.entry / (1 + X.gap / 100)
    seen = X.entry * (1 + g.normal(0, sd / 100, len(X)))
    gap = (seen / prev - 1) * 100
    own = gap - X.mgap
    return X.assign(seen=seen, gap=gap, gap_r=gap / X.range, own=own, own_r=own / X.range)


def walk(X, first=FIRST, draws=0):
    """Every row from the first year on, scored by a model that saw earlier years only. With draws: also a list with the realistic trades of each draw."""
    yr, out, real = X.date.dt.year, [], [[] for _ in range(draws)]
    for y in sorted(yr[yr >= first].unique()):
        if (yr < y).sum() >= 5000:
            M, Q = fit(X[yr < y]), X[yr == y]
            out.append(Q.assign(score=score(M, Q)))
            for k in range(draws):
                B = blur(Q, np.random.default_rng(1000 * int(y) + k))
                B = B[(B.gap_r.abs() >= MINGAP) & (B.gap.abs() < MAXGAP)]
                T = pick(B.assign(score=score(M, B)))
                real[k].append(T.assign(limit=T.seen * (1 + ROOM / 100), filled=T.entry <= T.seen * (1 + ROOM / 100)))
            print(y, "scored", len(out[-1]), flush=True)
    W = pd.concat(out) if out else X.iloc[:0].assign(score=[])
    return (W, [pd.concat(r) for r in real]) if draws else W


def summary(T):
    if not len(T):
        return dict(trades=0)
    r, d = T.result, T.groupby("date").result.sum() * PER / 100
    e, loss = d.cumsum(), -r[r < 0].sum()
    return dict(trades=len(T), days=len(d), win_rate=round(float((r > 0).mean() * 100), 1), pf=round(float(r[r > 0].sum() / loss), 2) if loss else None, avg_pct=round(float(r.mean()), 3), total_pnl=round(float(d.sum())),
                max_dd=round(float((e - e.cummax().clip(lower=0)).min())), worst_day=round(float(d.min())), without_best_10_days=round(float(d.sum() - d.nlargest(10).sum())), locked=int(T.locked.sum()))


def ended(x, stop):
    """How a trade of the past test ended. Daily prices do not tell at what minute a stop was reached."""
    return "stop" if abs(x.result + stop * x.range + .1 + COST) < 1e-6 else "circuit" if x.locked else "close"


def typical(S):
    """The average of the same summary over the draws."""
    S = [x for x in S if x.get("trades")]
    return {k: round(float(np.mean([x[k] for x in S if x[k] is not None])), 0 if k in ("trades", "days", "total_pnl", "max_dd", "worst_day", "without_best_10_days", "locked") else 3 if k == "avg_pct" else 2) for k in S[0]} if S else dict(trades=0)


def replay(D):
    W, R = walk(table(D), draws=DRAWS)
    T, R = pick(W).query("done"), [r[r.done] for r in R]
    F = [r[r.filled] for r in R]
    years = sorted(T.date.dt.year.unique())
    part = lambda X, y: X[X.date.dt.year == y]
    total = [summary(f) for f in F]
    mid = int(np.argsort([x.get("total_pnl", 0) for x in total])[len(total) // 2])                         # the draw in the middle: its trades are the ones listed
    real = dict(summary=typical(total), lowest=min(x.get("total_pnl", 0) for x in total), highest=max(x.get("total_pnl", 0) for x in total), filled_pct=round(float(np.mean([r.filled.mean() for r in R]) * 100), 1),
                by_year=[dict(year=int(y), **typical([summary(part(f, y)) for f in F])) for y in years], costs=[dict(cost_pct=k, **typical([summary(f.assign(result=f.result + COST - k)) for f in F])) for k in (.3, .4)],
                recent=typical([summary(f[f.date.dt.year >= years[-1] - 1]) for f in F]), curve=[[str(d.date()), round(v)] for d, v in (F[mid].groupby("date").result.sum() * PER / 100).cumsum().items()],
                trades=[dict(date=str(x.date.date()), symbol=x.symbol, score=round(x.score, 2), gap=round(x.gap, 2), entry=round(x.entry, 2), pct=round(x.result, 2), how=ended(x, STOP)) for x in F[mid].iloc[::-1].itertuples()])
    return dict(rule=RULE, start=str(T.date.min().date()), end=str(T.date.max().date()), real=real, perfect=dict(summary=summary(T), by_year=[dict(year=int(y), **summary(part(T, y))) for y in years]))


# the evening before -------------------------------------------------------------------------------------------------------------------------------
def next_day(day):
    import market_day
    day += dt.timedelta(days=1)
    while not market_day.is_open(day):
        day += dt.timedelta(days=1)
    return day


def prepare(D, day):
    """What the morning of `day` needs. D ends with the last market day before it."""
    last = D["c"].index[-1]
    E = {k: D[k].reindex(D["c"].index.append(pd.DatetimeIndex([pd.Timestamp(day)]))) for k in ("o", "h", "l", "c", "v", "atr", "elig", "r", "val", "rs", "ma200", "m5")}
    E["elig"] = E["elig"].fillna(False).astype(bool)
    F, ok, liquid = facts(E)
    fresh = D["c"].iloc[-1].notna()                                         # a stock without a price on the last day is left out
    keep = [k for k in FACTS if k not in MORNING]
    r = lambda v: None if not np.isfinite(v) else float(v)
    A = {k: F[k].iloc[-1] for k in keep}
    close = D["c"].iloc[-1]
    before = D["o"].iloc[-1]                                                # the feed shows the last day's opening price until the auction has a new one
    return dict(date=str(day), after=str(last.date()), facts=keep, open={s: r(before[s]) for s in close.index if liquid.iloc[-1][s] and fresh[s]}, close={s: r(close[s]) for s in close.index if liquid.iloc[-1][s] and fresh[s]},
                stocks={s: [r(A[k][s]) for k in keep] for s in close.index if ok.iloc[-1][s] and fresh[s]})


def good_prep(P, day):
    return bool(P) and P.get("date") == str(day) and len(P.get("stocks") or {}) >= 200 and len(P.get("close") or {}) >= 400 and len(P.get("open") or {}) >= 400


# the morning, on the PC ---------------------------------------------------------------------------------------------------------------------------
def morning(P, model, prices, slots=SLOTS, least=SCORE, room=ROOM):
    """P: the evening file, prices: {symbol: expected opening price}. Returns dict(market, up, seen, rows), rows = every scored stock, the best score first; pick marks the buys."""
    gaps = np.array([(p / P["close"][s] - 1) * 100 for s, p in prices.items() if P["close"].get(s) and p])
    gaps = gaps[np.abs(gaps) < 25]
    if len(gaps) < .7 * len(P["close"]):
        return dict(ok=False, seen=len(gaps), need=len(P["close"]), rows=[])
    mg, up = float(np.median(gaps)), float((gaps > 0).mean())
    at, names, X = {k: i for i, k in enumerate(P["facts"])}, [], []
    for s, a in P["stocks"].items():
        p, rng = prices.get(s), a[at["range"]]
        if not p or not P["close"].get(s) or not rng:
            continue
        gap = (p / P["close"][s] - 1) * 100
        if abs(gap / rng) < MINGAP or abs(gap) >= MAXGAP:
            continue
        now = dict(gap_r=gap / rng, gap=gap, own_r=(gap - mg) / rng, mgap=mg, breadth=up, own=gap - mg)
        X.append([now[k] if k in now else np.nan if a[at[k]] is None else a[at[k]] for k in model["facts"]])
        names.append((s, p, gap, rng))
    rows = [dict(symbol=s, score=round(float(q), 3), seen=round(p, 2), gap=round(gap, 2), limit=round(int(p * (1 + room / 100) * 20 + 1e-6) / 20, 2), range=round(rng, 2)) for (s, p, gap, rng), q in zip(names, score_portable(model, X) if X else [])]
    rows.sort(key=lambda r: (-r["score"], r["symbol"]))
    for i, r in enumerate(rows):
        r["pick"] = i < slots and r["score"] >= least
    return dict(ok=True, market=round(mg, 2), up=round(up * 100), seen=len(gaps), need=len(P["close"]), rows=rows)


def fills(picks, opens, per=PER):
    """The real opening prices are known: an order counts only when the opening price was at or under its limit."""
    out = []
    for r in picks:
        o = opens.get(r["symbol"])
        n = int(per // r["limit"])
        t = dict(r, open=o, qty=n, state="no price" if not o else "missed" if o > r["limit"] else "too dear" if n < 1 else "open")
        if t["state"] == "open":
            t.update(entry=round(o, 2), stop=round(o * (1 - STOP * r["range"] / 100), 2))
        out.append(t)
    return out


def read(name):
    try:
        return json.loads((OUT / name).read_text())
    except (OSError, ValueError):
        return None


def can_train():
    try:
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def short(D, last):
    """The last day is missing, or Yahoo has it for clearly fewer stocks than the day before."""
    c = D["c"]
    if c.index[-1].date() != last:
        return True
    return len(c) > 1 and c.iloc[-1].notna().sum() < .95 * c.iloc[-2].notna().sum()


def prep_main():
    import market_day
    import panel
    import run
    now = dt.datetime.now(run.IST)
    last = now.date() if market_day.is_open(now) and now.hour >= 18 else now.date() - dt.timedelta(days=1)
    while not market_day.is_open(last):
        last -= dt.timedelta(days=1)
    day, model = next_day(last), read("openbounce_model.json")
    if day < now.date() or (day == now.date() and now.hour >= 9):
        print("too late for", day)
        return 0
    new = not model or model.get("facts") != list(FACTS) or (last - dt.date.fromisoformat(model["trained_to"])).days > MODEL_DAYS
    if new and model and model.get("facts") == list(FACTS) and not can_train():
        new = False                                  # the PC cannot make a model: the one from GitHub is kept
    if good_prep(read("openbounce_prep.json"), day) and not new:
        print("already prepared for", day)
        return 0
    syms = run.universe("all")
    F = run.fetch(syms[0] if isinstance(syms, tuple) else syms, period="10y" if new else "2y")
    D = panel.build(F)
    if short(D, last):
        import bhav
        F, added = bhav.add(F, last)
        if added:
            print("Yahoo had not got", ", ".join(map(str, added)), "- taken from NSE's own file", flush=True)
            D = panel.build(F)
    if D["c"].index[-1].date() != last:
        print("the prices end on", D["c"].index[-1].date(), "and not on", last, "- a later run tries again")
        return 1
    if new:
        X = table(D)
        q = X[X.done]
        if len(q) < 100000:
            print("only", len(q), "past days to learn from, the model is not replaced")
            return 1
        M = fit(X)
        model = dict(portable(M), trained_to=str(last), rows=len(q), first=str(q.date.min().date()), made=now.strftime("%d %b %Y, %H:%M IST"))
        z = q.iloc[-3000:]
        assert np.allclose(score_portable(model, z[list(FACTS)].to_numpy()), score(M, z), atol=1e-9)
        (OUT / "openbounce_model.json").write_text(json.dumps(model, separators=(",", ":")))
        print("new model from", len(q), "stock days")
    P = dict(prepare(D, day), rule=RULE, model=model["trained_to"], generated=now.strftime("%d %b %Y, %H:%M IST"))
    if not good_prep(P, day):
        print("too few stocks:", len(P["stocks"]), "of", len(P["close"]))
        return 1
    (OUT / "openbounce_prep.json").write_text(json.dumps(P, separators=(",", ":")))
    print("prepared", len(P["stocks"]), "stocks for", day, "out of", len(P["close"]), "liquid ones")
    return 0


def finished(F, now):
    """Leaves out today while the market is open: its last price is not a closing price yet, so a past test must not count it."""
    if now.hour >= 16:
        return F
    day = lambda x: (x.index.tz_convert(None) + dt.timedelta(hours=5, minutes=30) if x.index.tz is not None else x.index).date
    return {s: x[day(x) < now.date()] for s, x in F.items()}


def main():
    import panel
    import run
    syms = run.universe("all")
    F = run.fetch(syms[0] if isinstance(syms, tuple) else syms, period="10y")
    R = replay(panel.build(finished(F, dt.datetime.now(run.IST))))
    R["generated"] = dt.datetime.now(run.IST).strftime("%d %b %Y, %H:%M IST")
    run.dump("openbounce_replay.json", R)
    print(json.dumps(dict(real={k: v for k, v in R["real"].items() if k not in ("trades", "curve")}, perfect=R["perfect"]), indent=1))


if __name__ == "__main__":
    sys.exit(prep_main() if sys.argv[1:] == ["prep"] else main())
