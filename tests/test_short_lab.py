import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import short_lab as SL  # noqa: E402


def test_day_sets_are_disjoint_and_the_last_days_are_locked():
    tr, te, lk, lock_from = SL.day_sets(300, 180)
    assert not (tr & te).any() and not (tr & lk).any() and not (te & lk).any()
    assert (tr | te | lk).all()
    assert lk.sum() == SL.LOCK_DAYS and lk[-1] and not lk[lock_from - 1]


def test_bar_labels():
    assert SL.hm(12) == "10:15" and SL.hm(72) == "15:15" and SL.hm(36) == "12:15" and SL.hm(3) == "9:30"


def test_dstats_matches_by_hand():
    x = np.array([0.01, -0.005, 0.02, 0.0])
    di = np.array([0, 0, 1, 2])
    s = SL.dstats(x, di, 5)
    assert s["n"] == 4 and s["days"] == 3
    assert abs(s["mean"] - x.mean() * 100) < 1e-9
    assert abs(s["pf"] - 0.03 / 0.005) < 1e-9
    assert SL.dstats(np.array([]), np.array([], int), 5) is None


def test_shuffle_keeps_each_days_values():
    rng = np.random.default_rng(1)
    net = rng.normal(size=(30, 6))
    el = rng.random((30, 6)) > 0.3
    net = np.where(el, net, np.nan)
    out = SL.shuffle_within_days(net, el, rng)
    for d in range(6):
        assert np.allclose(np.sort(out[el[:, d], d]), np.sort(net[el[:, d], d]))
        assert np.isnan(out[~el[:, d], d]).all()


def test_passes_needs_every_criterion():
    tr = dict(n=500, mean=0.2, t=2.0, pf=1.3, days=40, win=55)
    te = dict(n=200, mean=0.15, t=1.0, pf=1.2, days=20, win=54)
    assert SL.passes(tr, te)
    assert not SL.passes(tr, dict(te, mean=0.05))
    assert not SL.passes(dict(tr, t=1.0), te)
    assert not SL.passes(tr, None)
