"""Results Riders, the frozen rule. Fixed on 23 Dec 2026 before any session after 2022 was looked at.

RULE. A company holds its results meeting on day m. At the close of day m+1:
  the stock is up 4% or more over the two sessions, above what the average stock did,
  the delivered value of the two sessions is at least twice its 20-day normal,
  the close is within 3% of the 250-day high,
  series EQ, price 30 or more, 10 crore or more traded a day before the results.
Buy at the next open, 1/20 of the account each, most unusual delivery first. Sell at the open after a close under the 50-day average. 0.4% costs a round trip.
PASS MARKS for 2023 to Dec 2026: profit factor 1.5+, 12%+ a year, more than the average stock a year, worst fall 25% or less, at least 3 of the 4 years positive,
  still profit factor 1.4+ when bought one day late, and better than at least 9 of 10 random sets of the same jumps WITHOUT results."""
import numpy as np, pandas as pd
import src_panel as S, src_ride as Q

RULE = dict(x=4.0, dr=2.0, near=.97, val=10.0, exit="ma50", slots=20, cost=.4)


def placebo(W, X):
    """the same jumps with the same delivery at the same highs, but no results within five sessions"""
    n = len(W["c"])
    isr = np.zeros(W["c"].shape, bool)
    for z in X.itertuples():
        isr[max(0, z.m - 4):z.m + 6, z.j] = True
    mk = W["mkt"].values
    cf = W["cf"].values
    m2 = (1 + mk) * (1 + np.r_[0, mk[:-1]]) - 1
    x = np.full(cf.shape, np.nan); x[2:] = (cf[2:] / cf[:-2] - 1 - m2[2:, None]) * 100
    dv0 = W["dv"].fillna(0).rolling(20).median().shift(2).values
    dr = W["dv"].fillna(0).rolling(2).sum().values / 2 / np.maximum(dv0, .05)
    near, v = (W["cf"] / W["hi"]).values, W["v20"].shift(2).values
    el = W["el"].shift(2).fillna(False).astype(bool).values
    t, j = np.nonzero(el & ~isr & (x >= RULE["x"]) & (dr >= RULE["dr"]) & (near >= RULE["near"]) & (v >= RULE["val"]))
    return pd.DataFrame(dict(t=t, m=t - 1, j=j, x=x[t, j], dr=dr[t, j], near=near[t, j], v=v[t, j], el=True))


def run(D):
    W, X = Q.load(None)
    ix = W["c"].index
    a, b = ix.searchsorted(S.LOCK), ix.searchsorted(pd.Timestamp("2018-01-01"))
    y1 = ix.searchsorted(pd.Timestamp("2025-12-22"))
    def mk(s, e=None):
        m = (1 + W["mkt"].iloc[s:e]).cumprod(); yrs = (m.index[-1] - m.index[0]).days / 365.25
        return dict(cagr=round(float((m.iloc[-1] ** (1 / yrs) - 1) * 100), 1), dd=round(float((1 - m / m.cummax()).max() * 100), 1), yr={int(y): round(float(((1 + g).prod() - 1) * 100), 1) for y, g in W["mkt"].iloc[s:e].groupby(ix[s:e].year)})
    R = dict(table=W["note"], rule=RULE, events=len(X), events_by_year={str(k): int(v) for k, v in pd.Series(ix[X.t.values].year).value_counts().sort_index().items()}, market_unseen=mk(a), market_all=mk(b))
    R["old"] = Q.sim(W, X, RULE, b, a)
    R["unseen"] = Q.sim(W, X, RULE, a, trades=True)
    R["last12"] = Q.sim(W, X, RULE, y1)
    R["all"] = Q.sim(W, X, RULE, b, trades=True)
    for k, p in dict(late=dict(late=1), cost2=dict(cost=.8), slots10=dict(slots=10), slots15=dict(slots=15), hold60=dict(exit="60"), val5=dict(val=5.0), jump3=dict(x=3.0), jump6=dict(x=6.0), near10=dict(near=.9), deliv0=dict(dr=0.0)).items():
        R["unseen_" + k] = Q.sim(W, X, dict(RULE, **p), a)
    Z = placebo(W, X)
    q = X[X.el & (X.v >= 10) & (X.x >= 4) & (X.dr >= 2) & (X.near >= .97)]
    rng = np.random.default_rng(7)
    for nm, s, e in (("old", b, a), ("unseen", a, None)):
        zz = Z[(Z.t >= s) & (Z.t < (e or len(ix)))]; k = int(((q.t >= s) & (q.t < (e or len(ix)))).sum())
        # drawn from the same months as the real signals, so the season is the same
        qm = pd.Series(ix[q[(q.t >= s) & (q.t < (e or len(ix)))].t.values].to_period("M")).value_counts()
        zm = np.asarray(ix[zz.t.values].to_period("M"))
        out = []
        for _ in range(40):
            pick = np.concatenate([rng.choice(np.flatnonzero(zm == m), min(c, int((zm == m).sum())), replace=False) for m, c in qm.items() if (zm == m).any()])
            y = Q.sim(W, zz.iloc[np.sort(pick)], RULE, s, e); out.append((y["cagr"], y["pf"], y["avg"], y["dd"]))
        o = np.array(out); me = R[nm]
        R["placebo_" + nm] = dict(real_signals=k, pool=len(zz), cagr_mid=round(float(np.median(o[:, 0])), 1), cagr_best=float(o[:, 0].max()), pf_mid=round(float(np.median(o[:, 1])), 2), pf_best=float(o[:, 1].max()), avg_mid=round(float(np.median(o[:, 2])), 2),
                                  beaten_cagr=round(float((o[:, 0] < me["cagr"]).mean() * 100)), beaten_pf=round(float((o[:, 1] < me["pf"]).mean() * 100)))
    u = R["unseen"]; P = np.array([t[3] for t in u["trades"]])
    bs = np.array([(lambda s: s[s > 0].sum() / max(1e-9, -s[s <= 0].sum()))(rng.choice(P, len(P))) for _ in range(4000)])
    R["luck"] = dict(pf_low=round(float(np.quantile(bs, .05)), 2), pf_high=round(float(np.quantile(bs, .95)), 2), pf_without_best5=round(float((lambda s: s[s > 0].sum() / -s[s <= 0].sum())(np.sort(P)[:-5])), 2))
    R["pass"] = dict(pf=u["pf"] >= 1.5, year12=u["cagr"] >= 12, beats_market=u["cagr"] > R["market_unseen"]["cagr"], fall25=u["dd"] <= 25, years=sum(v > 0 for v in u["yr"].values()) >= 3, late=R["unseen_late"]["pf"] >= 1.4, placebo=R["placebo_unseen"]["beaten_cagr"] >= 90)
    return R
