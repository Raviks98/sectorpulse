"""Runs the exact portfolio code that goes on the dashboard over the ten-year bars, next to the earlier test, before it is published."""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import agrade_pf as A, combo as K, leaders as L, rotate as Q


def run(D):
    sig, info = K.signals(D)
    idx, cols, c = D["c"].index, list(D["c"].columns), D["c"].values
    rs = D["rs"].values
    rows = [dict(tf="1d", date=idx[i], symbol=cols[s], stop=c[i, s] * sf, risk=(1 - sf) * 100, rs=rs[i, s], ok=True) for i, s, tf, sf in sig if tf == "1d"]
    t = pd.DataFrame(rows)
    fr = {}
    for s in cols:
        f = pd.DataFrame(dict(open=D["o"][s], high=D["h"][s], low=D["l"][s], close=D["c"][s], volume=D["v"][s])).dropna()
        if len(f) > 1:
            fr[s] = f
    import json
    gp = K.ROOT / "groups_cache.json"
    gm = json.loads(gp.read_text()) if gp.exists() else {}
    rep = A.replay(t, fr, gm)
    b = A.replay(t[t.date >= "2023-01-01"], fr, gm)
    print({k: b["summary"][k] for k in b["summary"]}, b["by_year"])
    rep["from2023"] = dict(summary=b["summary"], by_year=b["by_year"])
    last = L.latest(fr)
    rep["check"] = dict(info=info["1d"], usable=len(t), index_last=str(idx[-1].date()), top=sorted(last, key=last.get, reverse=True)[:20], scored=len(last))
    return rep
