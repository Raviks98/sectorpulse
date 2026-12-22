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
