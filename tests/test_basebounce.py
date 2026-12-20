import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import basebounce_bt as B  # noqa: E402


def build():
    """Run to a 205 pivot at bar 360, fall 16 percent to a base low near bar 405, drift up quietly, then one strong trigger bar."""
    n = 700
    c = np.linspace(100, 110, n)
    c[:300] = np.linspace(100, 120, 300)
    c[300:360] = np.linspace(120, 204, 60)
    c[360:405] = np.linspace(204, 172, 45)
    c[405:459] = np.linspace(172, 180, 54)
    c[459] = 180.0
    c[460] = 188.0                                    # trigger day: +4.4%
    c[461:] = np.linspace(192, 300, n - 461)
    wide = np.full(n, 0.022)
    wide[455:460] = 0.009
    wide[461:] = 0.004
    h = c * (1 + wide)
    l = c * (1 - wide)
    h[360] = 208
    l[460], h[460] = 184.0, 188.3
    o = np.r_[c[0], c[:-1]]
    v = np.full(n, 1000.0)
    v[459] = 600.0
    v[460] = 2500.0
    idx = pd.bdate_range("2021-01-01", periods=n)
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v), index=idx)


def test_prep_and_rules_run_on_a_built_chart():
    d = build()
    a = B.prep(d)
    g, info = B.check(a, 460, True, True)
    assert g in ("A", "B"), info
    assert info["blen"] >= 15 and 8 <= info["below"] <= 20
    assert B.check(a, 460, False, True)[0] is None       # market filter fails -> no trade


def test_simulate_pyramids_and_never_loses_more_than_planned():
    d = build()
    a = B.prep(d)
    t = B.simulate(a, 460, {}, 208.0)
    assert t and -1.0 <= t["r"] and t["entry"] == 188.0 and t["stop"] >= 188 * 0.98
    assert t["added"] and t["half"]


def test_stats_on_a_few_trades():
    rows = [dict(r=2.0, bars=5, pct=4.0, how="trail"), dict(r=-0.5, bars=1, pct=-1.0, how="stop"), dict(r=-0.5, bars=2, pct=-1.0, how="stop")]
    s = B.stats(rows)
    assert s["n"] == 3 and s["win"] == 33.3 and s["total"] == 1.0 and s["pf"] == 2.0
