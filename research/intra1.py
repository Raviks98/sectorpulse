"""Intraday idea search, stage 1, data up to 2022 only. (a) How many leader-days a later-entry rule needs. (b) A fixed grid of lists that are known the evening before,
split by the market's last 5 days and by today's opening gap, open to close, to see whether anything works on ordinary days. t is on day averages."""
import numpy as np, pandas as pd


def run(D):
    c, o, h, l, v, r, a = (D[k] for k in ("c", "o", "h", "l", "v", "r", "atr"))
    y = lambda x: x.shift(1)
    pc, ya = y(c), y(a)
    hi = c.rolling(250, min_periods=200).max()
    vr = v / v.rolling(50, min_periods=35).mean().shift(1)
    clv = (c - l) / (h - l).where(h > l)
    r1, r3 = r / a.shift(1), (c / c.shift(3) - 1) / (a.shift(3) * np.sqrt(3))
    rng = ((h - l) / c).rolling(5).mean() / a
    lead, lag = (D["rs"] >= 80) & (c > D["ma200"]), D["rs"] <= 20
    S = {"fell 1 range": r1 <= -1, "fell 2 ranges": r1 <= -2, "3-day fall": r3 <= -1.5, "oversold": D["rsi2"] < 10, "leader fell 1": lead & (r1 <= -1), "leader oversold": lead & (D["rsi2"] < 10),
         "rose 1 range": r1 >= 1, "rose 2 ranges": r1 >= 2, "new high": c >= hi, "new high, volume 2x": (c >= hi) & (vr >= 2), "closed at low": (clv <= .1) & (r1 <= -1), "closed at high": (clv >= .9) & (r1 >= 1),
         "quiet leader": lead & (rng <= .7), "leader": lead, "laggard": lag, "laggard rose 1": lag & (r1 >= 1), "volume 5x up": (vr >= 5) & (r > 0), "volume 5x down": (vr >= 5) & (r < 0)}
    ok = (y(D["elig"]).fillna(False).astype(bool)) & (y(D["val"]) >= 20) & ~D["bad"] & ~y(D["bad"]).fillna(True).astype(bool) & (h > l) & o.notna()
    gap, ret = (o / pc - 1) / ya, (c / o - 1) * 100
    m5 = y(D["m5"])
    lo, up = D["cut25"], float(np.nanquantile(D["m5"].iloc[260:], .75))
    M = {"any": m5 > -9, "weak": m5 <= lo, "middle": (m5 > lo) & (m5 < up), "strong": m5 >= up}
    Gp = {"any gap": gap > -99, "opens down .5+": gap <= -.5, "opens -.5 to 0": (gap > -.5) & (gap <= 0), "opens 0 to .5": (gap > 0) & (gap < .5), "opens up .5+": gap >= .5}
    out = []
    for s, m in S.items():
        A = y(m).fillna(False).astype(bool) & ok
        for g, gm in Gp.items():
            x = ret.where(A & gm)
            d, n = x.mean(axis=1), x.notna().sum(axis=1)
            for k, mk in M.items():
                q = d[mk & (n > 0)].iloc[0:]
                if len(q) < 60:
                    continue
                yr = q.groupby(q.index.year).mean()
                out.append(dict(list=s, gap=g, market=k, days=int(len(q)), n=int(n[mk].sum()), avg=round(float(q.mean()), 3), med=round(float(q.median()), 3), t=round(float(q.mean() / q.std() * len(q) ** .5), 2), years_same=int((np.sign(yr) == np.sign(q.mean())).sum()), years=int(len(yr))))
    out.sort(key=lambda z: -abs(z["t"]))
    base = (y(D["elig"]).fillna(False).astype(bool)) & (y(D["val"]) >= 20) & y(lead).fillna(False).astype(bool) & ~D["bad"] & (h > l)
    weak = pd.Series(m5 <= lo, index=c.index)
    cnt = {}
    for d in (.5, .75, 1):
        E = base & (l <= pc * (1 - d * ya))
        E = E.loc[weak[weak].index.intersection(E.index)]
        t, j = np.nonzero(E.values)
        win = {(E.columns[b], (E.index[i].year * 12 + E.index[i].month - 1) // 6) for i, b in zip(t, j)}
        cnt[str(d)] = dict(stock_days=int(len(t)), days=int(len(set(t))), requests=len(win))
    return dict(first=str(c.index[0].date()), last=str(c.index[-1].date()), tests=len(out), top=out[:60], market_middle_strong=[z for z in out if z["market"] in ("middle", "strong", "any")][:40], count=cnt)
