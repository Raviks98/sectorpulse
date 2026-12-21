import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402
import reversal_short_bt as SB  # noqa: E402
from test_reversal_replay import make  # noqa: E402


def setup():
    df = make()
    syms, days, A = L.build(df)
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    cut = int(len(days) * L.TRAIN_SHARE)
    F = L.features(A, valid, avgval, prevc, dvol, cumv, SB.DECISION)
    s, _ = RL.market_series(F, A, {}, days, SB.DECISION)
    tr = np.zeros(len(days), bool)
    tr[:cut] = True
    up, dn, hi, lo = RL.regime_masks(s["trend5"], tr)
    return F, A, up, dn, hi, cut, s


def test_short_trades_are_stretched_up_on_strong_days_and_net_is_the_mirror():
    F, A, up, dn, hi, cut, s = setup()
    m = SB.pick(F, up, 1.0, "short")
    si, di = np.nonzero(m)
    assert len(si) > 0
    assert (F["z"][si, di] >= 1.0).all() and up[di].all()
    n = SB.nets(F, si, di, "short")
    ent, ex = A["o"][si, di, SB.DECISION], A["o"][si, di, L.EXIT]
    assert np.allclose(n, (ent - ex) / ent - L.COST, atol=1e-5)


def test_limit_comes_from_train_days_only_and_long_side_is_the_mirror_sign():
    F, A, up, dn, hi, cut, s = setup()
    t5 = s["trend5"]
    tr = np.zeros(len(t5), bool)
    tr[:cut] = True
    assert abs(hi - np.quantile(t5[tr & np.isfinite(t5)], 0.75)) < 1e-12
    ml = SB.pick(F, dn, 1.0, "long")
    si, di = np.nonzero(ml)
    assert (F["z"][si, di] <= -1.0).all()
    assert np.allclose(SB.nets(F, si, di, "long"), F["fwd"][si, di] - L.COST, atol=1e-6)


def test_summary_counts_add_up():
    F, A, up, dn, hi, cut, s = setup()
    r = SB.both(F, SB.pick(F, np.isfinite(s["trend5"]), 1.0, "short"), cut, "short")
    tot = int(SB.pick(F, np.isfinite(s["trend5"]), 1.0, "short").sum())
    assert r["train"].get("trades", 0) + r["test"].get("trades", 0) == tot
