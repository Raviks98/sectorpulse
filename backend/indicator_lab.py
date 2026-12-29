"""Indicator lab, research only: collects NSE's official daily files since 2010 (stocks that later died included) as compact tables, so that many indicators can be
tested against Monthly Momentum and the other setups on the same prices. Run by hand; the tables go to the branch indicator-lab, never to main. No order, no login."""
import concurrent.futures as cf
import datetime as dt
import json
import pathlib
import time

import pandas as pd

import monthly as M
import riders as R

BOX, LIST = pathlib.Path("indicator_out"), 700


def collect(first=dt.date(2009, 12, 1), last=None):
    last = last or dt.datetime.now(R.IST).date() - dt.timedelta(days=1)
    days = [d.date() for d in pd.bdate_range(first, last)]

    def one(d):
        for n in range(6):                                            # the site refuses for a while when it is asked too fast
            time.sleep(.35 + 25 * n)
            try:
                return M.bhav(d)
            except RuntimeError as e:
                err = e
        raise err
    with cf.ThreadPoolExecutor(3) as ex:
        x = pd.concat([g for g in ex.map(one, days) if g is not None], ignore_index=True)
    funds = set(x.sym[x["isin"].str.startswith("INF")])
    acts, a = [], first
    while a <= last:
        acts += R.api("corporates-corporateActions?index=equities", "corporate-filings-actions", a, min(a + dt.timedelta(days=29), last))
        a += dt.timedelta(days=30)
        time.sleep(.3)
    ren = R.renames((R.grab(R.A + "content/equities/symbolchange.csv") or b"").decode("latin1"))
    W = R.table(x.drop(columns="isin"), acts, ren)
    return W, funds | {ren.get(s, s) for s in funds}


def keep(W, n=LIST):
    """Stocks that were ever among the n most traded ones."""
    m = W["val"].fillna(0).rolling(126, min_periods=60).median()
    return list(W["c"].columns[(m.rank(axis=1, ascending=False) <= n).any()])


def main():
    BOX.mkdir(exist_ok=True)
    W, funds = collect()
    K = keep(W)
    for k in ("o", "h", "l", "c", "val", "adj"):
        W[k][K].astype("float32").to_parquet(BOX / f"{k}.parquet", compression="zstd")
    W["eq"][K].to_parquet(BOX / "eq.parquet", compression="zstd")
    W["mkt"].to_frame("mkt").to_parquet(BOX / "mkt.parquet")
    json.dump(sorted(funds & set(K)), open(BOX / "funds.json", "w"))
    print("sessions", len(W["c"]), "stocks", len(K), "of", W["c"].shape[1], W["c"].index[0].date(), W["c"].index[-1].date())


if __name__ == "__main__":
    main()
