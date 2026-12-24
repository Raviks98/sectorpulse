"""International gold and silver at a few clock times (IST), from the saved 15-minute bars. Research only."""
import sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
import gold_data as G


def run(D):
    out = dict(cols=["day", "0830", "0845", "0900", "1000", "2300", "2330", "2345"])
    for s in ("XAUUSD", "XAGUSD"):
        x, i = G.fetch(s, "2026-12-23", time.time() + 60 * 12); x.index = x.index.tz_convert("Asia/Kolkata"); d = x.index.strftime("%Y-%m-%d"); h = x.index.strftime("%H%M"); T = pd.DataFrame(index=sorted(set(d)))
        for t in out["cols"][1:]: T[t] = pd.Series(x.o.values[h == t], d[h == t])
        out[s] = [[k] + [None if pd.isna(v) else round(float(v), 4) for v in r] for k, r in zip(T.index, T.values)]; out[s + "_left"] = i
    return out
