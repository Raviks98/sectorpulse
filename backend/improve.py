"""Self-check: once a month it looks for a better version of Open Bounce and Open Fade in their own trade history. Educational use only; nothing here places an order.

  1. Ideas: about 270 simple filters ("only when ...") and other stop distances, each using only what is known before the order is sent (KNOWN).
  2. An idea may win only if it keeps most of the profit and enough trades (KEEP, ENOUGH). The one with the best profit factor wins.
  3. The honest question: had this been done every year, choosing on earlier years only, would the next year have been better? That is `yearly`.
  4. Today's winner goes on trial: it is frozen with a date and judged only on trades after that date. The live rules are never changed from here.

  python backend/improve.py      docs/data/improve.json (workflow "Self-check", every month)"""
import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

import openbounce as B
import openfade as S

DRAWS, SDS, START = 6, (.4, .8), 2023
KEEP, ENOUGH = .7, .4                                                     # of the profit and of the trades of the unchanged rule
MIN_TRADES, MIN_DAYS = 60, 90                                             # a trial is decided after this many trades and calendar days
STOPS = (1, 1.5, 3, 99)
KNOWN = tuple(f for f in B.FACTS if f != "weekday") + ("score", "n", "rank")


# trades -------------------------------------------------------------------------------------------------------------------------------------------
def add_paths(D, X):
    """Result in % before costs without a stop, and how far the price went against the trade, for a buyer (up) and a seller (down)."""
    o, h, l, c = (D[k] for k in "ohlc")
    t, j = c.index.get_indexer(X.date), c.columns.get_indexer(X.symbol)
    g = lambda x: x.to_numpy(float)[t, j]
    O, C, H, L = g(o), g(c), g(h), g(l)
    nxt, chg = g(o.bfill().shift(-1)), (C / g(c.shift(1)) - 1) * 100
    day = (C / O - 1) * 100
    at = lambda v: np.any([(v >= z - .12) & (v <= z + .03) for z in (5, 10, 20)], axis=0)
    low, top = at(-chg) & (C <= L * 1.0005), at(chg) & (C >= H * .9995)
    return X.assign(up=np.where(low, (np.fmin(nxt, C) / O - 1) * 100 - 1, day), up_bad=(1 - L / O) * 100,
                    down=-np.where(top, np.fmax((nxt / O - 1) * 100, day) + 1, day), down_bad=(H / O - 1) * 100)


def result(T, side, stop):
    s = stop * T["range"]
    return pd.Series(np.where(T[side + "_bad"] >= s, -s - .1, T[side]) - B.COST, T.index)


def trades(D):
    """{setup: {sd: one table with the filled trades of every draw}}. Every year is scored by a model that saw earlier years only."""
    X = add_paths(D, B.table(D))
    yr = X.date.dt.year
    out = {k: {sd: [] for sd in SDS} for k in ("bounce", "fade")}
    for y in sorted(yr[yr >= B.FIRST].unique()):
        if (yr < y).sum() < 5000:
            continue
        M, Q = B.fit(X[yr < y]), X[yr == y]
        for sd in SDS:
            for k in range(DRAWS):
                Z = B.blur(Q, np.random.default_rng(1000 * int(y) + k + int(sd * 1e4)), sd)
                Z = Z[(Z.gap_r.abs() >= B.MINGAP) & (Z.gap.abs() < B.MAXGAP)]
                Z = Z.assign(score=B.score(M, Z), draw=k)
                for name, P, ok in (("bounce", B.pick(Z), lambda P: P.entry <= P.seen * (1 + B.ROOM / 100)), ("fade", S.choose(Z), lambda P: P.entry >= P.seen * (1 - S.ROOM / 100))):
                    P = P.assign(n=P.groupby("date").symbol.transform("size"), rank=P.groupby("date").cumcount() + 1)          # counted before anyone knows which orders are filled
                    out[name][sd].append(P[ok(P) & P.done])
        print(y, len(Q), flush=True)
    return {k: {sd: pd.concat(v).reset_index(drop=True) for sd, v in d.items()} for k, d in out.items()}


# ideas --------------------------------------------------------------------------------------------------------------------------------------------
def ideas(T):
    """Every idea, with its limits taken from the given trades only."""
    out = [dict(fact="stop", cut=float(s)) for s in STOPS] + [dict(fact="weekday", cut=float(d)) for d in range(5)]
    for f in KNOWN:
        cuts = sorted({round(float(v), 4) for v in T[f].quantile([.2, .33, .5, .67, .8])})
        out += [dict(fact=f, side=s, cut=c) for c in cuts for s in ("from", "under")]
    return out


def use(T, idea, side):
    """The trades that are left, with their results."""
    f = idea["fact"] if idea else None
    r = result(T, side, idea["cut"] if f == "stop" else B.STOP)
    if f in (None, "stop"):
        return T.assign(result=r)
    keep = T.weekday != idea["cut"] if f == "weekday" else T[f] >= idea["cut"] if idea["side"] == "from" else T[f] < idea["cut"]
    return T.assign(result=r)[keep]


def stats(T, draws=DRAWS, per=B.PER):
    """The average test: all draws together, amounts and counts divided by the number of draws."""
    if not len(T):
        return dict(trades=0, days=0, win_rate=None, pf=None, pnl=0, fall=0)
    r, loss = T.result, -T.result[T.result < 0].sum()
    falls = []
    for _, d in T.groupby("draw"):
        e = (d.groupby("date").result.sum() * per / 100).cumsum()
        falls.append((e - e.cummax().clip(lower=0)).min())
    return dict(trades=round(len(T) / draws), days=round(T.groupby("draw").date.nunique().sum() / draws), win_rate=round(float((r > 0).mean() * 100), 1), pf=round(float(r[r > 0].sum() / loss), 2) if loss else None,
                pnl=round(float(r.sum() * per / 100 / draws)), fall=round(float(np.sum(falls) / draws)))


def best(T, side, draws=DRAWS):
    """The idea with the best profit factor that keeps most of the profit, or None when nothing beats the unchanged rule."""
    base, top = stats(use(T, None, side), draws), None
    if not base["trades"] or base["pnl"] <= 0:
        return None
    for i in ideas(T):
        s = stats(use(T, i, side), draws)
        if s["pf"] and s["pf"] > base["pf"] and s["pnl"] >= KEEP * base["pnl"] and s["trades"] >= ENOUGH * base["trades"] and (top is None or s["pf"] > top[1]["pf"]):
            top = (i, s)
    return top[0] if top else None


def yearly(T, side, start=START):
    """As if this check had been run every New Year: the idea is chosen on earlier years and used in the next one."""
    y, rows, A, Z = T.date.dt.year, [], [], []
    for k in sorted(y[y >= start].unique()):
        i = best(T[y < k], side)
        a, z = use(T[y == k], None, side), use(T[y == k], i, side)
        A.append(a), Z.append(z)
        rows.append(dict(year=int(k), idea=i, same=stats(a), changed=stats(z)))
    return dict(rows=rows, same=stats(pd.concat(A)), changed=stats(pd.concat(Z))) if rows else None


# the trial ----------------------------------------------------------------------------------------------------------------------------------------
def trial(old, T, side, idea, today):
    """A trial that is still open is kept, whatever wins today: changing it every month would only follow luck."""
    if old and old.get("state") == "watching":
        t = dict(old)
    elif idea and not (old and old.get("idea") == idea):
        t = dict(idea=idea, since=str(today), state="watching")
    else:
        return old
    N = T[T.date > pd.Timestamp(t["since"])]
    t["same"], t["changed"] = stats(use(N, None, side)), stats(use(N, t["idea"], side))
    if t["changed"]["trades"] >= MIN_TRADES and (today - dt.date.fromisoformat(t["since"])).days >= MIN_DAYS:
        t["state"] = "passed" if (t["changed"]["pf"] or 0) > (t["same"]["pf"] or 0) and t["changed"]["pnl"] > 0 else "failed"
        t["decided"] = str(today)
    return t


def check(T, old, today):
    out = {}
    for name, side in (("bounce", "up"), ("fade", "down")):
        A, W = T[name][SDS[0]], T[name][SDS[1]]
        i = best(A, side)
        y = A.date.dt.year
        o = dict(tried=len(ideas(A)), same=stats(use(A, None, side)), yearly=yearly(A, side), idea=i)
        if i:
            o.update(changed=stats(use(A, i, side)), left_out=stats(use(A, None, side).drop(use(A, i, side).index)), by_year=[dict(year=int(k), same=stats(use(A[y == k], None, side)), changed=stats(use(A[y == k], i, side))) for k in sorted(y.unique())],
                     worse=dict(same=stats(use(W, None, side)), changed=stats(use(W, i, side))))
        before = (old or {}).get(name) or {}
        o["trial"] = trial(before.get("trial"), A, side, i, today)
        o["past_trials"] = (before.get("past_trials") or []) + ([before["trial"]] if before.get("trial") and before["trial"] != o["trial"] and before["trial"]["state"] != "watching" else [])
        out[name] = o
    return out


def main():
    import panel
    import run
    now = dt.datetime.now(run.IST)
    u = run.universe("all")
    D = panel.build(B.finished(run.fetch(u[0] if isinstance(u, tuple) else u, period="10y"), now))
    R = check(trades(D), B.read("improve.json"), now.date())
    R["generated"] = now.strftime("%d %b %Y, %H:%M IST")
    run.dump("improve.json", R)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    sys.exit(main())
