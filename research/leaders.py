"""The Leaders score, 0 to 100: how strong a stock is against every other liquid stock, using past prices only.
It is the average of three ranks: 6-month return for its volatility, 12-month return for its volatility, and closeness to its 250-day high.
Liquid means about 10 crore rupees or more traded a day (20-day average), a price of 50 or more, and at least 200 days of history.
From the research of December 2026 (branch research-lab). Educational use only; past results do not promise future results."""
import warnings

import numpy as np
import pandas as pd

MIN_VAL_CR, MIN_PRICE = 10.0, 50.0


def wide(frames, days=None):
    """{symbol: daily bars} -> closing prices and volumes as day x stock tables."""
    C, V = {}, {}
    for s, d in frames.items():
        if d is None or not len(d):
            continue
        x = d if days is None else d.iloc[-days:]
        ix = pd.DatetimeIndex(x.index)
        ix = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
        keep = ~ix.duplicated(keep="last")
        C[s] = pd.Series(x["close"].to_numpy(float)[keep], index=ix[keep])
        V[s] = pd.Series(x["volume"].to_numpy(float)[keep], index=ix[keep])
    return pd.DataFrame(C).sort_index(), pd.DataFrame(V).sort_index()


def table(C, V):
    """The score of every stock on every day. A day's score uses nothing after that day's close."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = C.pct_change(fill_method=None)
        r = r.where(r.abs() <= 0.35)
        val = (C * V / 1e7).rolling(20, min_periods=15).mean()
        ok = (val >= MIN_VAL_CR) & (C >= MIN_PRICE) & (C.notna().rolling(260, min_periods=1).sum() >= 200)
        half = (C.shift(5) / C.shift(126) - 1) / r.rolling(126, min_periods=100).std()
        year = (C.shift(21) / C.shift(250) - 1) / r.rolling(250, min_periods=200).std()
        near = C / C.rolling(250, min_periods=200).max()
        rank = lambda x: x.replace([np.inf, -np.inf], np.nan).where(ok).rank(axis=1, pct=True)
        mix = (rank(half) + rank(year) + rank(near)) / 3
        return mix.rank(axis=1, pct=True) * 100


def latest(frames):
    """{symbol: score} on the last day most stocks have. Stocks that cannot be scored are left out."""
    C, V = wide(frames, 300)
    if len(C) < 200:
        return {}
    full = C.notna().sum(axis=1)
    last = full[full >= 0.5 * full.max()].index[-1]
    x = table(C.loc[:last], V.loc[:last]).iloc[-1].dropna()
    return {s: round(float(v), 1) for s, v in x.items()}
