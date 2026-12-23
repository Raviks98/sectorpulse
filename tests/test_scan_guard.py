import datetime as dt
import pathlib
import sys
import types

import pandas as pd

try:
    import yfinance  # noqa: F401
except ImportError:  # these tests never touch the network
    sys.modules["yfinance"] = types.ModuleType("yfinance")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import run  # noqa: E402

OLD = dict(symbols=10, data_date="22 Dec 2026")


def frames(n, end):
    ix = pd.bdate_range(end=end, periods=20)
    return {f"S{i}": pd.DataFrame(dict(close=1.0), index=ix) for i in range(n)}


def test_a_scan_with_few_stocks_or_without_the_last_session_is_not_published():
    day = dt.date(2026, 12, 23)
    assert run.incomplete(frames(10, "2026-12-22"), 10, OLD, day) is None
    assert run.incomplete(frames(10, "2026-12-23"), 9, OLD, day) is None
    assert "only 2" in run.incomplete(frames(2, "2026-12-22"), 2, OLD, day)
    assert "missing" in run.incomplete(frames(10, "2026-12-21"), 10, OLD, day)
    gap = {s: d.drop(pd.Timestamp("2026-12-22")) for s, d in frames(10, "2026-12-23").items()}
    assert "missing" in run.incomplete(gap, 10, OLD, day)
    assert run.incomplete(gap, 10, OLD, dt.date(2026, 12, 28)) is None and run.incomplete(gap, 10, {}, day) is None


def test_a_session_yahoo_left_out_is_taken_from_nse():
    day, d = dt.date(2026, 12, 23), pd.Timestamp("2026-12-22")
    fr = {s: pd.DataFrame(dict(open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0), index=pd.bdate_range(end="2026-12-23", periods=200).drop(d)) for s in ("A", "B", "SPLIT")}
    asked = []

    def nse(x):
        asked.append(x)
        return pd.DataFrame(dict(d=d, sym=["A", "B", "SPLIT"], ser="EQ", o=[101.0, 99.0, 200.0], h=[103.0, 100.0, 201.0], l=[100.0, 97.0, 199.0], c=[102.0, 98.0, 200.0], qty=5000, val=1.0, dq=1.0))
    assert run.fill_sessions(fr, day, nse) == [("2026-12-22", 2)] and asked == [d.date()]
    assert fr["A"].loc[d].tolist() == [101.0, 103.0, 100.0, 102.0, 5000.0] and fr["A"].index.is_monotonic_increasing and len(fr["A"]) == 200 and d not in fr["SPLIT"].index
    assert run.incomplete(fr, 10, OLD, day) is None
    assert run.fill_sessions(fr, day, nse) == [] and run.fill_sessions({s: f.drop(d, errors="ignore") for s, f in fr.items()}, day, lambda x: None) == []
