"""Day x stock tables that the Weekly Leaders and Dawn Auction rules share. Every value on a day uses nothing after that day's close.
Same definitions as the research of December 2026 (branch research-lab)."""
import warnings

import numpy as np
import pandas as pd

import leaders


def build(frames, days=None):
    """{symbol: daily bars} -> dict of tables. days: use only the last so many bars of each stock (the live scan needs about 420)."""
    P = {k: {} for k in ("open", "high", "low", "close", "volume")}
    for s, d in frames.items():
        if d is None or not len(d):
            continue
        x = d if days is None else d.iloc[-days:]
        ix = pd.DatetimeIndex(x.index)
        ix = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
        keep = ~ix.duplicated(keep="last")
        for k in P:
            P[k][s] = pd.Series(x[k].to_numpy(float)[keep], index=ix[keep])
    o, h, l, c, v = (pd.DataFrame(P[k]).sort_index() for k in P)
    n = c.notna().sum(axis=1)
    full = n > 0.3 * n.rolling(20, min_periods=1).max()              # a date that only a few stocks have is not a trading day
    o, h, l, c, v = (x[full] for x in (o, h, l, c, v))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = c.pct_change(fill_method=None)
        jump = r.abs() > 0.35
        r = r.where(~jump)
        val = (c * v / 1e7).rolling(20, min_periods=15).mean()
        elig = (val >= 10) & (c >= 50) & (c.notna().rolling(260, min_periods=1).sum() >= 200)
        pc = c.shift(1)
        atr = (np.maximum(h, pc) - np.minimum(l, pc)).rolling(20, min_periods=15).mean() / c
        comp = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(250) - 1)
        rs = comp.where(elig).rank(axis=1, pct=True) * 100
        ma50, ma200 = c.rolling(50, min_periods=45).mean(), c.rolling(200, min_periods=180).mean()
        ew = r.where(elig.shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
        level = (1 + ew).cumprod()
        avg = level.rolling(100, min_periods=80).mean()
        day = (c / pc - 1) * 100
        near = sum(((day >= b - 0.35) & (day <= b + 0.06)).astype(int) for b in (5, 10, 20)) > 0
    return dict(o=o, h=h, l=l, c=c, v=v, r=r, jump=jump, val=val, elig=elig, atr=atr, rs=rs, ma50=ma50, ma200=ma200,
                m5=(1 + ew).rolling(5).apply(np.prod, raw=True) - 1, on=level > avg, gapavg=(level / avg - 1) * 100,
                locked=near & (c >= h * 0.999), score=leaders.table(c, v))
