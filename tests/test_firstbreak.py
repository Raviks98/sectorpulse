import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import firstbreak_bt as F  # noqa: E402
from basebounce_bt import prep  # noqa: E402


def build():
    n = 500
    c = np.empty(n)
    c[:300] = np.linspace(80, 120, 300)
    c[300:380] = np.linspace(120, 138, 80)
    c[380:425] = np.linspace(138, 160, 45)
    c[425:445] = np.linspace(160, 147, 20)
    c[445:460] = np.linspace(147, 164, 15)
    c[460:] = np.linspace(185, 260, n - 460)
    v = np.full(n, 1.5e6)
    for k in (412, 416, 421):
        c[k] = c[k - 1] * 1.06                      # fast days on volume
        v[k] = 3e6
    wide = np.full(n, 0.03)
    wide[450:460] = 0.012
    h, l = c * (1 + wide), c * (1 - wide)
    o = np.r_[c[0], c[:-1]]
    v[440:460] = 0.9e6
    idx = pd.bdate_range("2021-01-01", periods=n)
    return pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=v), index=idx)


def test_simulate_stop_and_trail():
    d = build()
    a = prep(d)
    t = F.simulate(a, 460, 163.0, 160.0, False)
    assert t and t["how"] in ("trail", "timeout", "breakeven", "stop")
    t2 = F.simulate(a, 460, 163.0, 160.0, True)
    assert t2["how"] == "stop" and t2["bars"] == 0 and t2["r"] < -1


def test_entry_modes():
    d = build()
    a = prep(d)
    s = dict(pivot=float(a["h"][455]), p=400, blow=140.0)
    st = F.setup(a, 460, True)
    assert st and st["p"] <= 450 and 8 <= st["depth"] <= 35
    e = F.entry_for(a, 460, st, "pivot", 0.05)
    assert e and e[1] < e[0]
    assert F.setup(a, 460, False) is None
