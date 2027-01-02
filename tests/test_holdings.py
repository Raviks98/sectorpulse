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


def world():
    ix = pd.DatetimeIndex(["2027-01-28", "2027-01-29"])
    return dict(c=pd.DataFrame(index=ix), raw=pd.DataFrame(dict(AAA=[10.0, 11.0], BBB=[20.0, 21.0]), index=ix))


def test_a_held_stock_that_its_setup_drops_at_the_month_end_is_told_once(tmp_path):
    import json
    import notify
    plan = dict(b=[dict(held=[dict(k="momentum", sym="AAA", n=3, p=10.0, e="2027-01-01"), dict(k="momentum", sym="BBB", n=1, p=19.0, e="2027-01-01")])])

    def decide(st, W, t, funds):
        for p in st["positions"]:
            p["go"] = p["symbol"] == "AAA"

    use = dict(momentum=(decide, lambda ix, t: t == 1))
    got = H.exits(world(), set(), tmp_path, plan, use)
    assert [x["sym"] for x in got["sell"]] == ["AAA"] and got["checked"] == "2027-01-29"
    assert H.exits(world(), set(), tmp_path, plan, use) == got                               # a second run changes nothing
    now = dt.datetime(2027, 1, 29, 20, 30)
    (key, text), = notify.holdings_items(tmp_path, now, tmp_path / "t.json")
    assert key == ["heldsell:momentum:2027-01-29:AAA"] and "Sell 3 shares" in text and notify.wanted(key[0])
    assert H.exits(world(), set(), tmp_path, dict(b=[]), use)["sell"] == []                  # sold and taken out of the plan
