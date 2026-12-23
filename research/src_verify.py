"""Try to break the frozen rule: another price source, crashes not smoothed, whole shares on 2 lakh, no help from single stocks or months."""
import numpy as np, pandas as pd
import src_events as V, src_final as F, src_panel as S, src_ride as Q


def run(D):
    R = {}
    W, X = Q.load(None)
    ix, cols = W["c"].index, W["c"].columns
    b, a = ix.searchsorted(pd.Timestamp("2018-01-01")), ix.searchsorted(S.LOCK)
    A = Q.sim(W, X, F.RULE, b, trades=True)
    # 1. every trade priced again from Yahoo's separate table
    yo, yc = D["o"], D["c"]
    rows = []
    for e, x, s, pct, *_ in A["trades"]:
        k = s if s in yo.columns else s + ".NS"
        if k in yo.columns and pd.Timestamp(e) in yo.index and pd.Timestamp(x) in yo.index:
            p, q = yo.at[pd.Timestamp(e), k], yo.at[pd.Timestamp(x), k]
            if p > 0 and q > 0:
                rows.append((s, e, x, pct, round((q * .998 / (p * 1.002) - 1) * 100, 2)))
    z = pd.DataFrame(rows, columns=["s", "e", "x", "nse", "yahoo"]); d = (z.nse - z.yahoo).abs()
    pf = lambda v: round(float(v[v > 0].sum() / -v[v <= 0].sum()), 2)
    R["yahoo"] = dict(trades=len(A["trades"]), compared=len(z), within1=int((d <= 1).sum()), avg_nse=round(float(z.nse.mean()), 2), avg_yahoo=round(float(z.yahoo.mean()), 2), pf_nse=pf(z.nse), pf_yahoo=pf(z.yahoo), biggest=z.assign(d=d).sort_values("d", ascending=False).head(12).values.tolist())
    names = {t[2] for t in A["trades"]}
    R["not_on_yahoo"] = [(t[2], t[0], t[1], t[3]) for t in A["trades"] if not (t[2] in yo.columns or t[2] + ".NS" in yo.columns)][:40]
    # 2. whole shares and the fixed fee, on 2 lakh, both periods
    for nm, s, cap in (("all", b, 2e5), ("unseen", a, 2e5)):
        R[f"whole_shares_{nm}"] = Q.sim(W, X, dict(F.RULE, rupees=cap), s)
    # 3. without the best stocks, and signals at a new high only when the market itself is up or down
    top = [t[2] for t in sorted(A["trades"], key=lambda t: -t[3])[:10]]
    R["without_best10_stocks"] = Q.sim(W, X[~X.j.isin([cols.get_loc(s) for s in top])], F.RULE, b)
    big = W["v20"].values[X.m.values - 1, X.j.values] >= 50
    R["only_50crore"] = Q.sim(W, X[big], F.RULE, b)
    R["slip_1pct"] = Q.sim(W, X, dict(F.RULE, cost=1.4), b)
    # 4. the way the rule reads the calendar: move every meeting by one session and it should get worse
    for k in (-5, 5):
        Y = X.copy(); 
        R[f"calendar_moved_{k}"] = Q.sim(W, shifted(W, X, k), F.RULE, b)
    # 5. month returns for a comparison with the other strategies
    E = pd.Series({pd.Timestamp(d): v for d, v in A["curve"]}); m = E.resample("ME").last(); m = (m / m.shift(1, fill_value=1) - 1) * 100
    R["months"] = {str(k.date())[:7]: round(float(v), 2) for k, v in m.items()}
    R["trades"] = A["trades"]; R["curve"] = A["curve"]; R["open"] = A["open"]
    # 6. unexplained falls kept as real losses
    W2 = S.prepare(S.build(None, crash=True)); W2["ma50"] = W2["cf"].rolling(50, min_periods=30).mean().values
    R["crashes_kept"] = Q.sim(W2, Q.events(W2, V.board()[0]), F.RULE, b)
    return R


def shifted(W, X, k):
    n = len(W["c"]); cf, mk = W["cf"].values, W["mkt"].values
    Y = X.assign(m=X.m + k, t=X.t + k); Y = Y[(Y.m >= 3) & (Y.t < n)].copy()
    t, m, j = Y.t.values, Y.m.values, Y.j.values
    dv = W["dv"].fillna(0); dv2, dv0 = dv.rolling(2).sum().values / 2, dv.rolling(20).median().values
    Y["x"] = (cf[t, j] / cf[m - 1, j] - 1 - ((1 + mk[m]) * (1 + mk[t]) - 1)) * 100
    Y["dr"] = dv2[t, j] / np.maximum(dv0[m - 1, j], .05); Y["near"] = (W["cf"] / W["hi"]).values[t, j]; Y["v"] = W["v20"].values[m - 1, j]; Y["el"] = W["el"].values[m - 1, j]
    return Y
