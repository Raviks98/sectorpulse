"""Prints the figures behind a few night call days for an explanation. Nothing is chosen or tested here."""
import numpy as np, pandas as pd
import opt_final as F


def run(D):
    M = F.M3("NIFTY", pd.Timestamp("2026-05-01"), F.A2); T = {t["d"]: t for t in F.nights(M)}; R = {}
    for i in range(20, len(M.ix)):
        d = str(M.ix[i].date())
        if d not in ("2026-06-12", "2026-07-10") and d < "2026-12-07": continue
        hh, ll, c, a = float(M.Hv[i, :346].max()), float(M.Lv[i, :346].min()), float(M.Cv[i, 345]), float(M.atr[i])
        R[d] = dict(prev=float(M.pc[i]), atr=round(a, 2), high=hh, low=ll, at3=c, at301=float(M.Cv[i, 346]), rise=round((c - M.pc[i]) / a, 3), place=round((c - ll) / (hh - ll) * 100, 1),
                    next=str(M.ix[i + 1].date()) if i + 1 < len(M.ix) else None, nopen=float(M.o[i + 1]) if i + 1 < len(M.ix) else None, n920=float(M.Cv[i + 1, 5]) if i + 1 < len(M.ix) else None, trade=T.get(d))
    return dict(days=R)
