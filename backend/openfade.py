"""Open Fade: the selling side of Open Bounce, a paper-only intraday rule for the opening auction. Educational use only; nothing here places an order.

The Open Bounce model (openbounce.py) scores every stock from what is known at the opening price. Its best scores are bought by Open Bounce. Its worst ones are sold here:
sell first in the opening auction, buy back the same day.
  only on a morning when the middle liquid stock opens higher than it closed (market gap above 0)
  score -0.7 or lower, at most 10 a day, the lowest first
  the order counts only when the real opening price is not more than 0.3% under the price seen; safety stop 2 usual daily ranges above the entry; bought back at the end of the day
How it was chosen (December 2026): every filter was picked on 2020 to 2023 only and then checked once on 2024 to 2026. Selling at 10:15 or later was tested too and had no edge, with or without a model.
A stock that closes stuck at its upper circuit cannot be bought back. The past test charges the worse of the close and the next morning's opening price, and 1% more. In real life it can cost more.

  python backend/openfade.py      ten years of daily prices -> docs/data/openfade_replay.json (by hand, the workflow "Open Fade replay")
picks and fills are used on the PC in the morning. They need no other program."""
import datetime as dt
import json
import math
import sys

import numpy as np

import openbounce as B

SCORE, SLOTS, STOP, ROOM, COST, PER, DRAWS, SDS = -.7, 10, 2.0, .3, .2, 7500, 10, (.4, .8)
RULE = dict(score=SCORE, slots=SLOTS, stop=STOP, room=ROOM, cost_pct=COST, per=PER, market_gap=0)


# the morning, on the PC ---------------------------------------------------------------------------------------------------------------------------
def picks(res):
    """res: the answer of openbounce.morning. The stocks to sell, the lowest score first."""
    if not res.get("ok") or not res["market"] > 0:
        return []
    low = sorted((r for r in res["rows"] if r["score"] <= SCORE), key=lambda r: (r["score"], r["symbol"]))[:SLOTS]
    return [dict(symbol=r["symbol"], score=r["score"], seen=r["seen"], gap=r["gap"], range=r["range"], limit=round(math.ceil(r["seen"] * (1 - ROOM / 100) * 20 - 1e-6) / 20, 2)) for r in low]


def fills(P, opens, per=PER):
    """The real opening prices are known: a sell order counts only when the opening price was at or over its limit."""
    out = []
    for r in P:
        o = opens.get(r["symbol"])
        n = int(per // r["limit"])
        t = dict(r, open=o, qty=n, state="no price" if not o else "missed" if o < r["limit"] else "too dear" if n < 1 else "open")
        if t["state"] == "open":
            t.update(entry=round(o, 2), stop=round(o * (1 + STOP * r["range"] / 100), 2))
        out.append(t)
    return out


def net(entry, now, cost=COST):
    """Result of a short in % of the entry price, after costs: it earns when the price falls."""
    return 100 - now / entry * 100 - cost


# the past -----------------------------------------------------------------------------------------------------------------------------------------
def after(D, X):
    """What a seller meets after the open."""
    import pandas as pd
    o, h, c = (D[k] for k in "ohc")
    t, j = c.index.get_indexer(X.date), c.columns.get_indexer(X.symbol)
    g = lambda x: x.to_numpy(float)[t, j]
    O, chg = g(o), (g(c) / g(c.shift(1)) - 1) * 100
    day, high, nxt = (g(c) / O - 1) * 100, (g(h) / O - 1) * 100, (g(o.bfill().shift(-1)) / O - 1) * 100
    stuck = np.any([(chg >= z - .12) & (chg <= z + .03) for z in (5, 10, 20)], axis=0) & (g(c) >= g(h) * .9995)
    out, stop = np.where(stuck, np.fmax(nxt, day) + 1, day), STOP * X["range"].to_numpy()
    return X.assign(result=pd.Series(-np.where(high >= stop, stop + .1, out) - COST, X.index), locked=stuck)


def choose(X):
    return X[(X.score <= SCORE) & (X.mgap > 0)].sort_values(["date", "score"], kind="stable").groupby("date").head(SLOTS)


def replay(D):
    """Like openbounce.replay: every year scored by a model that saw earlier years only, with prices seen a little wrong and orders that may miss."""
    import pandas as pd
    X = B.table(D)
    yr, real = X.date.dt.year, {sd: [[] for _ in range(DRAWS)] for sd in SDS}
    for y in sorted(yr[yr >= B.FIRST].unique()):
        if (yr < y).sum() < 5000:
            continue
        M, Q = B.fit(X[yr < y]), X[(yr == y) & X.done]
        for sd in SDS:
            for k in range(DRAWS):
                Z = B.blur(Q, np.random.default_rng(1000 * int(y) + k + int(sd * 1e4)), sd)
                Z = Z[(Z.gap_r.abs() >= B.MINGAP) & (Z.gap.abs() < B.MAXGAP)]
                real[sd][k].append(choose(Z.assign(score=B.score(M, Z))))
        print(y, len(Q), flush=True)
    out = {}
    for sd in SDS:
        A = [pd.concat(r) for r in real[sd]]
        F = [after(D, a[a.entry >= a.seen * (1 - ROOM / 100)]) for a in A]
        years = sorted(set(F[0].date.dt.year))
        total = [B.summary(f) for f in F]
        mid = int(np.argsort([x.get("total_pnl", 0) for x in total])[len(total) // 2])
        part = lambda f, y: f[f.date.dt.year == y]
        out[sd] = dict(summary=B.typical(total), lowest=min(x.get("total_pnl", 0) for x in total), highest=max(x.get("total_pnl", 0) for x in total),
                       filled_pct=round(float(100 * np.mean([len(f) / max(1, len(a)) for f, a in zip(F, A)])), 1), by_year=[dict(year=int(y), **B.typical([B.summary(part(f, y)) for f in F])) for y in years],
                       costs=[dict(cost_pct=c, **B.typical([B.summary(f.assign(result=f.result + COST - c)) for f in F])) for c in (.3, .4)])
        if sd == SDS[0]:
            m = F[mid]
            out[sd].update(curve=[[str(d.date()), round(v)] for d, v in (m.groupby("date").result.sum() * PER / 100).cumsum().items()],
                           trades=[dict(date=str(x.date.date()), symbol=x.symbol, score=round(x.score, 2), gap=round(x.gap, 2), entry=round(x.entry, 2), pct=round(x.result, 2), stuck=bool(x.locked), how=B.ended(x, STOP)) for x in m.iloc[::-1].itertuples()])
            out["span"] = (str(m.date.min().date()), str(m.date.max().date()))
    return dict(rule=RULE, start=out["span"][0], end=out["span"][1], real=out[SDS[0]], worse=out[SDS[1]])


def futures():
    """Stocks with futures today. They have no fixed circuit limit, so a short can always be bought back. Public list."""
    try:
        import angel_data as A
        return sorted({r["name"] for r in A._download() if r.get("exch_seg") == "NFO" and r.get("instrumenttype") == "FUTSTK"})
    except Exception as ex:
        print("no futures list:", type(ex).__name__)
        return []


def main():
    import panel
    import run
    syms = run.universe("all")
    R = replay(panel.build(B.finished(run.fetch(syms[0] if isinstance(syms, tuple) else syms, period="10y"), dt.datetime.now(run.IST))))
    R["futures"] = futures()
    R["generated"] = dt.datetime.now(run.IST).strftime("%d %b %Y, %H:%M IST")
    run.dump("openfade_replay.json", R)
    print(json.dumps({k: {a: b for a, b in v.items() if a not in ("trades", "curve")} for k, v in R.items() if k in ("real", "worse")}, indent=1), len(R["futures"]), "stocks with futures")


if __name__ == "__main__":
    sys.exit(main())
