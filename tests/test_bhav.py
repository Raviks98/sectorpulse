import datetime as dt

import pandas as pd

import bhav

D28, D29, D30 = dt.date(2026, 12, 28), dt.date(2026, 12, 29), dt.date(2026, 12, 30)


def bars(days, close=100.0):
    return pd.DataFrame([dict(open=close, high=close, low=close, close=close, volume=1000.0)] * len(days), index=pd.DatetimeIndex(days, tz="Asia/Kolkata"))


def row(prev=100.0, close=102.0):
    return dict(open=101.0, high=103.0, low=99.0, close=close, volume=5000.0, prev=prev)


def test_parse():
    head = "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY\n"
    text = head + "ABC, EQ, 30-Dec-2026, 100, 101, 103, 99, 102, 102.5, 101, 5000\nBOND, GB, 30-Dec-2026, 1, 1, 1, 1, 1, 1, 1, 1\n"
    assert bhav.parse(text, D30) == {"ABC": dict(open=101.0, high=103.0, low=99.0, close=102.5, volume=5000.0, prev=100.0)}
    assert bhav.parse(text, D29) == {}


def test_adds_the_missing_day():
    F, added = bhav.add({"ABC": bars([D28, D29])}, D30, get=lambda d: {"ABC": row()})
    assert added == [D30] and F["ABC"]["close"].tolist() == [100, 100, 102]


def test_split_brings_old_prices_to_the_new_scale():
    F, _ = bhav.add({"ABC": bars([D28, D29])}, D30, get=lambda d: {"ABC": row(prev=50, close=51)})
    assert F["ABC"]["close"].tolist() == [50, 50, 51] and F["ABC"]["volume"].iloc[0] == 2000


def test_no_file_changes_nothing():
    F, added = bhav.add({"ABC": bars([D28, D29])}, D30, get=lambda d: {})
    assert added == [] and len(F["ABC"]) == 2


def test_stock_with_a_gap_is_left():
    F, _ = bhav.add({"ABC": bars([D28, D29]), "DEF": bars([D28, D29]), "OLD": bars([D28])}, D30, get=lambda d: {s: row() for s in ("ABC", "DEF", "OLD")})
    assert len(F["OLD"]) == 1
