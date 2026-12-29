import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import improve as I


def made(edge, seed=0):
    g = np.random.default_rng(seed)
    d = np.repeat(pd.bdate_range("2020-01-01", "2026-12-28", freq="3B"), 4)
    T = pd.DataFrame({f: g.normal(size=len(d)) for f in I.KNOWN}).assign(date=d, symbol="A", draw=np.arange(len(d)) % I.DRAWS, weekday=pd.DatetimeIndex(d).weekday, range=3.0, up_bad=.5, down_bad=.5)
    up = g.normal(.4, 1.5, len(d)) + (np.where(T.mgap > 0, edge, -edge) if edge else 0)
    return T.assign(up=up, down=-up)


def test_only_facts_known_before_the_order_are_used():
    for bad in ("high_today", "up", "down", "up_bad", "down_bad", "result", "done", "locked", "entry", "y"):
        assert bad not in I.KNOWN
    assert {i["fact"] for i in I.ideas(made(0))} <= set(I.KNOWN) | {"stop", "weekday"}


def test_a_real_edge_is_found_and_helps_in_the_next_years():
    T = made(.5)
    assert I.best(T, "up")["fact"] == "mgap" and I.best(T, "up")["side"] == "from"
    y = I.yearly(T, "up")
    assert y["changed"]["pf"] > y["same"]["pf"] and len(y["rows"]) == 4


def test_a_wider_stop_changes_results_only():
    T = made(0).assign(up_bad=5.0)
    a, b = I.use(T, dict(fact="stop", cut=1.5), "up"), I.use(T, dict(fact="stop", cut=99.0), "up")
    assert len(a) == len(b) == len(T) and np.allclose(a.result, -4.5 - .1 - I.B.COST) and np.allclose(b.result, T.up - I.B.COST)


def test_an_open_trial_is_kept_and_judged_on_new_trades_only():
    T, idea = made(.5), dict(fact="mgap", side="from", cut=0.0)
    t = I.trial(None, T, "up", idea, dt.date(2026, 12, 29))
    assert t["state"] == "watching" and t["same"]["trades"] == 0
    kept = I.trial(dict(t, since="2026-12-01"), T, "up", dict(fact="n", side="from", cut=1.0), dt.date(2026, 12, 29))
    assert kept["idea"] == idea and kept["state"] == "watching"
    done = I.trial(dict(t, since="2024-01-01"), T, "up", None, dt.date(2026, 12, 29))
    assert done["state"] == "passed" and done["same"]["trades"] < I.stats(I.use(T, None, "up"))["trades"]
