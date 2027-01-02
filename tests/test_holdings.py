import datetime as dt

import pandas as pd

import holdings as H


def test_the_newest_file_gives_the_prices_and_a_missing_stock_keeps_its_last():
    f = lambda d: pd.DataFrame(dict(sym=["AAA", "ZZZ"], c=[12.5, 9.0])) if d == dt.date(2027, 1, 1) else None
    got = H.latest(["AAA", "BBB"], dt.date(2027, 1, 3), dict(px={"BBB": 7.0, "OLD": 1.0}), f)
    assert got == dict(date="2027-01-01", px={"AAA": 12.5, "BBB": 7.0})
    assert H.latest(["AAA"], dt.date(2027, 1, 3), None, lambda d: None) is None


def test_every_held_stock_of_the_plan_is_asked_for():
    assert H.held(dict(b=[dict(held=[dict(sym="B"), dict(sym="A"), dict(sym="B")]), dict()])) == ["A", "B"]
