import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import ledger  # noqa: E402
import patterns  # noqa: E402


def frame(closes):
    idx = pd.bdate_range("2026-11-02", periods=len(closes))
    c = np.array(closes, float)
    return pd.DataFrame(dict(open=c, high=c * 1.01, low=c * 0.99, close=c, volume=1000.0), index=idx)


ROW = dict(s="AAA", g="Banks", st=2, rs=88, vx=1.4, pt={"FB": dict(ce=100.0, sl=90.0, bw=8, bd=9.0), "BS": dict(ce=105.0, sl=95.0)})


def test_fresh_close_above_the_ceiling_is_a_breakout():
    out = patterns.breakouts([ROW], None, {"AAA": frame([95, 96, 99, 102])})
    assert len(out) == 1
    b = out[0]
    assert b["pat"] == "FB" and b["close"] == 102 and b["stop"] == 90 and b["t2"] == 126 and b["t3"] == 138
    assert round(b["risk"], 2) == round(12 / 102 * 100, 2)


def test_no_breakout_when_already_above_or_still_below():
    assert patterns.breakouts([ROW], None, {"AAA": frame([95, 101, 102, 103])}) == []   # broke out earlier
    assert patterns.breakouts([ROW], None, {"AAA": frame([95, 96, 97, 99])}) == []      # still under the ceiling
    bad = dict(ROW, pt={"FB": dict(ce=100.0, sl=103.0)})
    assert patterns.breakouts([bad], None, {"AAA": frame([95, 96, 99, 102])}) == []     # stop above the close


def test_record_is_logged_once_and_not_while_open():
    now = pd.Timestamp("2026-12-21 17:00", tz="Asia/Kolkata")
    rec = dict(symbol="AAA", pat="FB", bar="2026-12-18 00:00:00", close=102.0, trigger=100.0, stop=90.0, risk=11.76, t2=126.0,
               t3=138.0, rs=88, group="Banks", stage=2, vol_x=1.4)
    led = []
    assert ledger.add_patterns(led, [rec], {"Banks": "Surging"}, "Defensive", now) == 1
    assert led[0]["pat"] == "FB" and led[0]["gs"] == "Surging" and led[0]["ms"] == "Defensive" and led[0]["o"] == "open"
    assert ledger.add_patterns(led, [rec], {}, "x", now) == 0
    again = dict(rec, bar="2026-12-19 00:00:00")
    assert ledger.add_patterns(led, [again], {}, "x", now) == 0   # still open for the same stock and pattern
    other = dict(rec, pat="HF")
    assert ledger.add_patterns(led, [other], {}, "x", now) == 1
