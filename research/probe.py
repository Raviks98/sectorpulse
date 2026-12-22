"""Second stage, still train years only: try to break the two leads from the first stage.
Checks: worst-case fill prices, circuit-locked closes removed, extreme gaps removed, signs of bad opening prints, costs, day and stock concentration, a market-wide split."""
import json
import numpy as np, pandas as pd
import leaders_lab as L


def st(d, cost, col="g"):
    if len(d) < 15:
        return dict(n=len(d))
    x = d[col] - cost
    day = x.groupby(d.day).sum().sort_values(ascending=False)
    wk = x.groupby(d.day.dt.to_period("W")).mean()
    w, l = x[x > 0].sum(), -x[x <= 0].sum()
    yr = {str(y): round(float(g[g > 0].sum() / max(1e-9, -g[g <= 0].sum())), 2) for y, g in x.groupby(d.day.dt.year)}
    return dict(n=len(d), days=int(d.day.nunique()), win=round(float((x > 0).mean() * 100), 1), avg=round(float(x.mean()), 2), med=round(float(x.median()), 2), pf=round(float(w / max(1e-9, l)), 2),
                wt=round(float(wk.mean() / wk.std() * len(wk) ** .5), 1), no3=round(float(day.iloc[3:].sum()), 0), tot=round(float(x.sum()), 0), yr=yr)


def pick(d, score, per=5):
    return d.sort_values(score, ascending=False).groupby("day", sort=False).head(per).sort_values("day")


def long(D, mask, cols):
    """rows for every True cell, with the listed frames as columns"""
    t, s = np.nonzero(mask.values)
    out = {"day": mask.index[t], "sym": mask.columns.values[s]}
    for k, f in cols.items():
        out[k] = f.values[t, s] if isinstance(f, pd.DataFrame) else f.values[t]
    return pd.DataFrame(out)


def locked(c, h, pc):
    r = (c / pc - 1) * 100
    near = sum(((r >= b - .35) & (r <= b + .06)).astype(int) for b in (2, 5, 10, 20)) > 0
    return near & (c >= h * .999)


def tables(D):
    o, h, l, c, atr, rs, val = (D[k] for k in ("o", "h", "l", "c", "atr", "rs", "val"))
    y = lambda x: x.shift(1)
    pc, a = y(c), y(atr)
    up = (c > D["ma200"])
    ok = ~D["bad"] & ~y(D["bad"]).fillna(True).astype(bool) & (h > l) & o.notna() & c.notna()
    el = y(D["elig"]).fillna(False).astype(bool)
    gap = (o / pc - 1) / a
    mg = (o / pc - 1).where(el).median(axis=1) * 100
    base = el & ok & (y(val) >= 20)
    cols = dict(o=o, h=h, l=l, c=c, pc=pc, a=a, gap=gap, rs=y(rs), up=y(up.astype(float)), val=y(val), m5=y(D["m5"]) * 100, mg=mg, pday=y(D["r"]) * 100, plow=y(l), nxo=o.shift(-1))
    G = long(D, base & (gap <= -0.5), cols)
    U = long(D, base & (gap >= 0.75), cols)
    clv = (c - l) / (h - l).where(h > l)
    N = long(D, D["elig"] & ~D["bad"] & (h > l) & (val >= 20) & up & (rs >= 90) & (clv >= .9) & (D["r"] / a >= .5) & o.shift(-1).notna(),
             dict(o=o, h=h, l=l, c=c, pc=pc, a=a, rs=rs, clv=clv, d1=D["r"] / a, r=D["r"] * 100, nxo=o.shift(-1), nxl=l.shift(-1), nxc=c.shift(-1), val=val, m5=D["m5"] * 100, lock=locked(c, h, pc).astype(float)))
    return G, U, N


def run(D):
    R = {}
    G, U, N = tables(D)
    cut = D["cut25"] * 100
    # ---- lead 1: gap-down leaders, bought in the opening auction, sold at the close
    G["lim"] = G.pc * (1 - .75 * G.a)                      # the limit price that would be left in the auction
    G["g"] = (G.c / G.o - 1) * 100
    G["g_lim"] = (G.c / G[["o", "lim"]].max(axis=1) - 1) * 100     # worst case: filled at the limit, not at the lower open
    G["g_30"] = (G.c / (G.o * 1.003) - 1) * 100
    G["stop"] = np.where(G.l <= G.o * (1 - G.a), -G.a * 100, G.g)
    G["ol"] = (G.o <= G.l * 1.0005).astype(float)
    G["neg"] = -G.gap
    lead = G[(G.rs >= 80) & (G.up > 0) & (G.gap <= -.75)]
    A = pick(lead, "neg")
    Wk = pick(lead[lead.m5 <= cut], "neg")
    for nm, d in (("any market", A), ("weak market", Wk)):
        R[f"gap leader {nm}: at open"] = st(d, .2)
        R[f"gap leader {nm}: filled at the limit"] = st(d, .2, "g_lim")
        R[f"gap leader {nm}: open +0.3%"] = st(d, .2, "g_30")
        R[f"gap leader {nm}: stop one range below"] = st(d, .2, "stop")
        R[f"gap leader {nm}: gaps over 3 ranges removed"] = st(d[d.gap > -3], .2, "g_lim")
        R[f"gap leader {nm}: open was the day's low (share)"] = round(float(d.ol.mean()), 3)
        R[f"gap leader {nm}: market also gapped down (<= -0.5%)"] = st(d[d.mg <= -.5], .2, "g_lim")
        R[f"gap leader {nm}: only the stock gapped"] = st(d[d.mg > -.5], .2, "g_lim")
        R[f"gap leader {nm}: worst and best"] = [[str(r.day.date()), r.sym, round(r.gap, 2), round(r.o, 2), round(r.pc, 2), round(r.l, 2), round(r.c, 2), round(r.g, 1)] for r in pd.concat([d.nsmallest(5, "g"), d.nlargest(20, "g")]).itertuples()]
    allg = G[(G.gap <= -.75)]
    for lo, hi in ((0, 50), (50, 80), (80, 90), (90, 101)):
        R[f"gap-down by RS {lo}-{hi}, limit fill, every signal"] = st(allg[(allg.rs >= lo) & (allg.rs < hi)], .2, "g_lim")
    for a0, a1 in ((.5, .75), (.75, 1), (1, 1.5), (1.5, 3), (3, 99)):
        q = G[(G.neg >= a0) & (G.neg < a1) & (G.rs >= 80) & (G.up > 0)]
        R[f"gap size {a0}-{a1}, leaders, at open"] = st(q, .2)
    ctl = G[(G.rs >= 80)].copy()
    R["open equals low, every gap of 0.5 or more (share)"] = round(float(G.ol.mean()), 3)
    # ---- lead 1b: the mirror, gap-up fade
    U["g"] = -(U.c / U.o - 1) * 100
    U["g_s"] = np.where(U.h >= U.o * (1 + U.a), -U.a * 100, U.g)
    U["lim"] = U.pc * (1 + U.a)
    U["g_lim"] = np.where(U.h >= U.o * (1 + U.a), -U.a * 100, -(U.c / U[["o", "lim"]].min(axis=1) - 1) * 100)
    X = pick(U[U.gap >= 1], "gap")
    R["gap-up short: at open"], R["gap-up short: filled at the limit"] = st(X, .2, "g_s"), st(X, .2, "g_lim")
    R["gap-up short: big value only (50 cr), limit"] = st(pick(U[(U.gap >= 1) & (U.val >= 50)], "gap"), .2, "g_lim")
    # ---- lead 2: strong close, sold in next morning's auction
    N["g"] = (N.nxo / N.c - 1) * 100
    N["g_h"] = (N.nxo / N.h - 1) * 100                      # worst case: bought at the day's high
    N["dd"] = N.d1
    B = N[N.d1 >= 1]
    R["overnight: as first tested"] = st(pick(B, "dd"), .35)
    R["overnight: circuit-locked closes only"] = st(pick(B[B.lock > 0], "dd"), .35)
    F = B[B.lock == 0]
    R["overnight: not locked"] = st(pick(F, "dd"), .35)
    R["overnight: not locked, bought at the high"] = st(pick(F, "dd"), .35, "g_h")
    R["overnight: not locked, bought at the high, cost 0.5"] = st(pick(F, "dd"), .5, "g_h")
    for v in (50, 100):
        R[f"overnight: not locked, value {v} cr, bought at the high"] = st(pick(F[F.val >= v], "dd"), .35, "g_h")
    for lo, hi in ((.5, 1), (1, 1.5), (1.5, 2), (2, 3), (3, 99)):
        R[f"overnight: not locked, day move {lo}-{hi} ranges, at the high"] = st(F[(F.d1 >= lo) & (F.d1 < hi)] if lo >= 1 else N[(N.lock == 0) & (N.d1 >= lo) & (N.d1 < hi)], .35, "g_h")
    for nm, q in (("weak", F.m5 <= cut), ("not weak", F.m5 > cut)):
        R[f"overnight: not locked, {nm} market, at the high"] = st(pick(F[q], "dd"), .35, "g_h")
    R["overnight sample"] = [[str(r.day.date()), r.sym, round(r.r, 2), round(r.h, 2), round(r.c, 2), round(r.nxo, 2), round(r.g, 1)] for r in pick(F, "dd").nlargest(15, "g").itertuples()]
    return R
