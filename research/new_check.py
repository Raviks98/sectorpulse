"""Runs the exact Weekly Leaders and Dawn Auction code that goes on the dashboard over the ten-year bars, before it is published."""
import datetime as dt, json, pathlib, sys, tempfile
import pandas as pd
sys.path.insert(1, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import dawn, panel, weekly_pf as W


def run(D0):
    fr = {}
    for s in D0["c"].columns:
        f = pd.DataFrame(dict(open=D0["o"][s], high=D0["h"][s], low=D0["l"][s], close=D0["c"][s], volume=D0["v"][s])).dropna()
        if len(f) > 1:
            fr[s] = f
    gp = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data" / "groups_cache.json"
    gm = json.loads(gp.read_text()) if gp.exists() else {}
    D = panel.build(fr)
    a, b = W.replay(D, gm), dawn.replay(D, gm)
    print(a["summary"], a["parts"], b["summary"], b["parts"])
    L, t, now = panel.build(fr, 420), pathlib.Path(tempfile.mkdtemp()), dt.datetime.now()
    return dict(stocks=len(fr), weekly=a, dawn=b, wl=W.live_update(t / "w.json", L, fr, True, now, gm), da=dawn.live_update(t / "d.json", L, True, now, gm))
