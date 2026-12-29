"""Research only: is there an intraday SELLING rule worth a paper test? Collects the raw material, decides nothing and places no order.

open   ten years of daily prices. The Open Bounce model scores every stock at the open, each year by a model that saw earlier years only; the stocks it expects to do worst are kept,
       with what happened afterwards: the day's high (for a stop), whether it closed stuck at its upper circuit (a short could not be bought back) and the next day's prices
day    two years of Yahoo hourly candles (9:15, 10:15, ... 15:15) for every liquid stock, with the facts known before the open
Output: short_out/*.parquet and names.json. Educational use only."""
import json
import pathlib

import numpy as np
import pandas as pd

import openbounce as B

BOX = pathlib.Path(__file__).resolve().parents[1] / "short_out"
KEEP, SDS, DRAWS = -.35, (.4, .8), 6


def after(D, dates, syms):
    """What a short seller meets after the open, in % of the opening price (positive = the price went up)."""
    o, h, l, c = (D[k] for k in "ohlc")
    t, j = c.index.get_indexer(dates), c.columns.get_indexer(syms)
    g = lambda x: x.to_numpy(float)[t, j]
    O, pc = g(o), g(c.shift(1))
    chg = (g(c) / pc - 1) * 100
    return dict(o=O, day=(g(c) / O - 1) * 100, high=(g(h) / O - 1) * 100, low=(g(l) / O - 1) * 100, chg=chg, hchg=(g(h) / pc - 1) * 100,
                stuck=np.any([(chg >= z - .12) & (chg <= z + .03) for z in (5, 10, 20)], axis=0) & (g(c) >= g(h) * .9995),
                next_open=(g(o.shift(-1)) / O - 1) * 100, next_high=(g(h.shift(-1)) / O - 1) * 100, val=g(D["val"].shift(1)))


def opening(D):
    X = B.table(D)
    yr, base, seen = X.date.dt.year, [], []
    for y in sorted(yr[yr >= B.FIRST].unique()):
        M, Q = B.fit(X[yr < y]), X[(yr == y) & X.done]
        base.append(Q.assign(score=B.score(M, Q)))
        for sd in SDS:
            for k in range(DRAWS):
                Z = B.blur(Q, np.random.default_rng(1000 * int(y) + k + int(sd * 1e4)), sd)
                Z = Z[(Z.gap_r.abs() >= B.MINGAP) & (Z.gap.abs() < B.MAXGAP)]
                Z = Z.assign(score=B.score(M, Z))
                seen.append(Z.loc[Z.score <= KEEP, ["date", "symbol", "seen", "score"]].assign(sd=sd, draw=k))
        print(y, len(Q), flush=True)
    W = pd.concat(base)
    print(W.groupby(pd.cut(W.score, [-9, -1.5, -1.1, -.9, -.7, -.5, -.3, -.1, .1, .3, .5, .7, 9])).y.agg(["size", "mean"]).round(3))
    ids = pd.concat([W.loc[W.score <= KEEP, ["date", "symbol"]]] + [s[["date", "symbol"]] for s in seen]).drop_duplicates()
    W = W.merge(ids, on=["date", "symbol"]).drop(columns=["entry", "locked", "result", "done"])
    return W.assign(**after(D, W.date, W.symbol)), pd.concat(seen)


def hours(D, H):
    """One row per liquid stock and day: the open of each hour, and each hour's high and low, in % of the 9:15 open."""
    F, ok, liquid = B.facts(D)
    rows = []
    for s, x in H.items():
        if s not in D["c"].columns:
            continue
        ix = x.index.tz_convert("Asia/Kolkata").tz_localize(None) if x.index.tz is not None else x.index
        x = x[["open", "high", "low"]].set_axis(ix)
        x = x[(ix.minute == 15) & (ix.hour >= 9) & (ix.hour <= 15)]
        p = x.assign(d=x.index.normalize(), k=x.index.hour).pivot_table(index="d", columns="k", values=["open", "high", "low"], aggfunc="first")
        if p.empty or ("open", 9) not in p or ("open", 15) not in p:
            continue
        p = p[p[("open", 9)].notna() & p[("open", 15)].notna()]
        r = pd.DataFrame({f"{a[0]}{k}": (p[(a, k)] / p[("open", 9)] - 1) * 100 for a in ("open", "high", "low") for k in range(9, 16) if (a, k) in p})
        r.insert(0, "symbol", s)
        rows.append(r.rename_axis("date").reset_index())
    R = pd.concat(rows)
    t, j = D["c"].index.get_indexer(R.date), D["c"].columns.get_indexer(R.symbol)
    good = t >= 0
    R, t, j = R[good].reset_index(drop=True), t[good], j[good]
    R["clean"], live = ok.to_numpy()[t, j], liquid.to_numpy()[t, j]
    for k in B.FACTS:
        R["f_" + k] = F[k].to_numpy(float)[t, j]
    R = R[live].reset_index(drop=True)
    return R.assign(**{"d_" + k: v for k, v in after(D, R.date, R.symbol).items()})


def names():
    """Stocks with futures today (they have no fixed circuit limit). Public list."""
    try:
        import angel_data as A
        return sorted({r["name"] for r in A._download() if r.get("exch_seg") == "NFO" and r.get("instrumenttype") == "FUTSTK"})
    except Exception as ex:
        print("no futures list:", type(ex).__name__)
        return []


def small(X):
    return X.assign(**{k: X[k].astype("float32") for k in X.select_dtypes("float64").columns})


def main():
    import panel
    import run
    BOX.mkdir(exist_ok=True)
    u = run.universe("all")
    syms = u[0] if isinstance(u, tuple) else u
    json.dump(names(), open(BOX / "names.json", "w"))
    D = panel.build(run.fetch(syms, period="10y"))
    W, S = opening(D)
    small(W).to_parquet(BOX / "open.parquet", compression="zstd")
    small(S).to_parquet(BOX / "seen.parquet", compression="zstd")
    recent = D["elig"].iloc[-500:].any()
    H = run.fetch(list(recent.index[recent]), interval="60m", period="729d", min_len=300)
    R = hours(D, H)
    R = small(R.assign(**{k: R[k].round(2) for k in R.select_dtypes("float").columns}))            # two decimals: GitHub takes files up to 100 MB
    for n, part in enumerate(np.array_split(np.arange(len(R)), 4)):
        R.iloc[part].reset_index(drop=True).to_parquet(BOX / f"hours{n}.parquet", compression="zstd")
    print("open", W.shape, "seen", S.shape, "hours", R.shape, R.date.min(), R.date.max(), "stocks", len(H))


if __name__ == "__main__":
    main()
