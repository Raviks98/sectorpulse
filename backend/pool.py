"""Shared Intraday: Open Bounce (buys) and Open Fade (sells) use one pot of money together. A paper rule; nothing here places an order.

At about 9:08 the picks of both setups go on one list, the strongest score first, at most 10. Since January 2027 the list has two filters:
  buys   only when the middle liquid stock is not set to open higher (market gap 0 or lower). Sells need a gap above 0, so a day has buys or sells, never both
  sells  no stock that is set to open more than 7% higher
 The money is shared equally between them, so that as much of it works as possible,
but never more than CAP rupees in one stock: with all of the money in one or two stocks the past worst fall was larger than the whole pot.
Rule, limits, safety stops and the exit are those of openbounce.py and openfade.py.
How it was chosen (December 2026): the limit of 10 and the CAP by return for the worst fall on 2020 to 2026, checked on 2016 to 2019 and with delisted stocks included.

  python backend/pool.py      ten years of daily prices -> docs/data/pool_replay.json (by hand, the workflow "Shared Intraday replay")
share and fills are used on the PC in the morning. They need no other program."""
import datetime as dt
import json
import sys

import numpy as np

import openbounce as B
import openfade as S

MAX, CAP, OWN, LEV, DRAWS, SDS = 10, 20000, 40000, 5, 6, (.4, .8)
BUY_MKT, SELL_GAP = 0, 7                                             # % : the highest market gap for buys, and the highest own gap for sells
RULE = dict(max=MAX, cap=CAP, own=OWN, lev=LEV, cost_pct=B.COST, buy_mkt=BUY_MKT, sell_gap=SELL_GAP)


# the morning, on the PC ---------------------------------------------------------------------------------------------------------------------------
def share(res, money):
    """res: the answer of openbounce.morning, money: rupees that may be traded today, margin included. The common list with a quantity for each stock."""
    L = []
    if res.get("ok"):
        buys = [r for r in res["rows"] if r["pick"]] if res["market"] <= BUY_MKT else []
        sells = S.picks(dict(res, rows=[r for r in res["rows"] if r["gap"] <= SELL_GAP]))
        L = [dict(r, side="buy") for r in buys] + [dict(r, side="sell") for r in sells]
    L = sorted(L, key=lambda r: (-abs(r["score"]), r["symbol"]))[:MAX]
    per = min(CAP, money / len(L)) if L else 0
    return [dict({k: v for k, v in r.items() if k != "pick"}, per=round(per), qty=int(per // r["limit"]), state="ordered") for r in L]


def fills(P, opens):
    """The real opening prices are known: which orders of the common list were filled."""
    return [dict((B if r["side"] == "buy" else S).fills([r], opens, r["per"])[0], side=r["side"]) for r in P]


def net(t, now):
    """Result in % after costs."""
    return now / t["entry"] * 100 - 100 - B.COST if t["side"] == "buy" else S.net(t["entry"], now)


# the past -----------------------------------------------------------------------------------------------------------------------------------------
def orders(D):
    """Every order of both setups for each price error and draw, filled or not. Each year is scored by a model that saw earlier years only."""
    import pandas as pd
    X = B.table(D)
    yr, out = X.date.dt.year, []
    for y in sorted(yr[yr >= B.FIRST].unique()):
        if (yr < y).sum() < 5000:
            continue
        M, Q = B.fit(X[yr < y]), X[yr == y]
        for sd in SDS:
            for k in range(DRAWS):
                Z = B.blur(Q, np.random.default_rng(1000 * int(y) + k + int(sd * 1e4)), sd)
                Z = Z[(Z.gap_r.abs() >= B.MINGAP) & (Z.gap.abs() < B.MAXGAP)]
                Z = Z.assign(score=B.score(M, Z))
                for plain in (False, True):                                    # plain: without the two filters, only for the comparison
                    b, f = (B.pick(Z), S.choose(Z)) if plain else (B.pick(Z[Z.mgap <= BUY_MKT]), S.choose(Z[Z.gap <= SELL_GAP]))
                    out += [b.assign(side="buy", ok=(b.entry <= b.seen * (1 + B.ROOM / 100)) & b.done, sd=sd, draw=k, plain=plain), S.after(D, f).assign(side="sell", ok=(f.entry >= f.seen * (1 - S.ROOM / 100)) & f.done, sd=sd, draw=k, plain=plain)]
        print(y, len(Q), flush=True)
    return pd.concat(out, ignore_index=True)


def sized(Z, own=OWN, lev=LEV, cap=CAP, most=MAX):
    """The common list of each day with its money, as it was known before the orders were filled."""
    Z = Z.assign(a=Z.score.abs()).sort_values(["draw", "date", "a", "symbol"], ascending=[True, True, False, True], kind="stable").groupby(["draw", "date"]).head(most)
    per = np.minimum(cap, own * lev / Z.groupby(["draw", "date"]).symbol.transform("size"))
    return Z.assign(money=np.where(Z.ok, per, 0), pnl=np.where(Z.ok, per * Z.result / 100, 0.))


def stats(T, own=OWN, lev=LEV):
    if not len(T):
        return dict(trades=0)
    r, d = T.result, T.groupby("date")[["pnl", "money"]].sum()
    e, loss = d.pnl.cumsum(), -r[r < 0].sum()
    return dict(trades=len(T), days=len(d), win_rate=round(float((r > 0).mean() * 100), 1), pf=round(float(r[r > 0].sum() / loss), 2) if loss else None, avg_pct=round(float(r.mean()), 3), total_pnl=round(float(d.pnl.sum())),
                max_dd=round(float((e - e.cummax().clip(lower=0)).min())), worst_day=round(float(d.pnl.min())), used=round(float((d.money / (own * lev)).mean() * 100)))


def mean(L):
    L = [x for x in L if x["trades"]]
    return {k: round(float(np.mean([x[k] for x in L if x[k] is not None])), 2 if k in ("pf", "avg_pct", "win_rate") else None) for k in L[0]} if L else dict(trades=0)


def replay(D):
    O, out = orders(D), {}
    old = sized(O[O.plain & (O.sd == SDS[0])])
    O = O[~O.plain]
    for sd in SDS:
        T = sized(O[O.sd == sd])
        T = T[T.ok]
        G = [g for _, g in T.groupby("draw")]
        total = [stats(g) for g in G]
        years = sorted(set(T.date.dt.year))
        out[sd] = dict(summary=mean(total), by_year=[dict(year=int(y), **mean([stats(g[g.date.dt.year == y]) for g in G])) for y in years])
        if sd == SDS[0]:
            mid = G[int(np.argsort([x["total_pnl"] for x in total])[len(total) // 2])]
            out[sd].update(sides=[dict(side=s, **mean([stats(g[g.side == s]) for g in G])) for s in ("buy", "sell")],
                           caps=[dict(cap=c, **mean([stats(g[g.ok]) for _, g in sized(O[O.sd == sd], cap=c).groupby("draw")])) for c in (7500, 15000, 20000, 30000, 50000, 150000)],
                           curve=[[str(d.date()), round(v)] for d, v in mid.groupby("date").pnl.sum().cumsum().items()],
                           trades=[dict(date=str(x.date.date()), symbol=x.symbol, side=x.side, score=round(x.score, 2), entry=round(x.entry, 2), money=round(x.money), pct=round(x.result, 2), pnl=round(x.pnl), how=B.ended(x, B.STOP)) for x in mid.iloc[::-1].itertuples()])
            out["span"], out["sessions"] = (str(mid.date.min().date()), str(mid.date.max().date())), int((D["c"].index >= mid.date.min()).sum())
    return dict(rule=RULE, start=out["span"][0], end=out["span"][1], sessions=out["sessions"], real=out[SDS[0]], worse=out[SDS[1]], before=dict(summary=mean([stats(g) for _, g in old[old.ok].groupby("draw")])))


def main():
    import panel
    import run
    now = dt.datetime.now(run.IST)
    u = run.universe("all")
    R = replay(panel.build(B.finished(run.fetch(u[0] if isinstance(u, tuple) else u, period="10y"), now)))
    R["generated"] = now.strftime("%d %b %Y, %H:%M IST")
    run.dump("pool_replay.json", R)
    print(json.dumps({k: {a: b for a, b in v.items() if a not in ("trades", "curve")} for k, v in R.items() if k in ("real", "worse")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
