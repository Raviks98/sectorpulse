import datetime as dt
import sys

import fno
import market_day as M
import overview
import reclaim_live as L
import reversal as V

IST = V.IST
XMAS = dt.datetime(2026, 12, 25, 10, 16, tzinfo=IST)


def test_days():
    assert not M.is_open("2026-12-25") and not M.is_open(XMAS) and not M.is_open("2026-12-26") and not M.is_open("2027-10-29")
    assert M.is_open("2026-12-24") and M.is_open("2026-12-28") and M.is_open(dt.date(2027, 3, 23))
    assert all(dt.date.fromisoformat(d).weekday() < 5 for d in M.HOLIDAYS)


def test_nothing_runs_on_a_holiday(monkeypatch):
    def no(*a, **k):
        raise AssertionError("must not run on a holiday")
    monkeypatch.setattr(L, "tell", no)
    assert L.scan(api_factory=no, sleep=no, clock=lambda: XMAS) == 0
    assert L.follow(api_factory=no, sleep=no, clock=lambda: XMAS) == 0
    assert fno.todo(dict(open=[dict(day="2026-12-24")]), XMAS.replace(hour=15, minute=5)) == (False, [])

    class T(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return XMAS
    monkeypatch.setattr(V.dt, "datetime", T)
    monkeypatch.setattr(V, "fetch_frames", no)
    V.main()
    V.prep_main()


def test_last_trade_time_decides_not_the_feed_time():
    feed = "25-Dec-2026 06:55:06"
    old = {f"S{i}": dict(t=feed, tt="24-Dec-2026 15:59:50") for i in range(100)}
    assert L.feed_date(old) == dt.date(2026, 12, 24)
    # just after a normal open most small stocks have not traded yet
    morning = {f"S{i}": dict(t="28-Dec-2026 09:15:08", tt="28-Dec-2026 09:15:01" if i < 10 else "24-Dec-2026 15:29:10") for i in range(100)}
    assert L.feed_date(morning) == dt.date(2026, 12, 28)
    assert L.feed_date({"A": dict(t="28-Dec-2026 09:20:00", tt=None)}) == dt.date(2026, 12, 28)
    assert L.feed_date({"A": dict(t=None)}) is None


def test_holiday_entries_leave_the_record():
    t = lambda d, **k: dict(symbol="X", date=d, entry=100.0, qty=10, z=-2, fall_pct=-3, **k)
    st = dict(today=dict(date="2026-12-25", status="closed"), open=[t("2026-12-25")], closed=[t("2026-12-23", exit=101, net_pct=.008, pnl=8.0), t("2026-12-25", exit=100, net_pct=-.002, pnl=-2.0)],
              days=[dict(date="2026-12-23", regime_on=True, trades=1), dict(date="2026-12-25", regime_on=True, trades=1)])
    V.drop_closed(st)
    assert st["open"] == [] and [x["date"] for x in st["closed"]] == ["2026-12-23"] and [x["date"] for x in st["days"]] == ["2026-12-23"]
    assert st["today"] is None and st["summary"]["trades"] == 1 and st["summary"]["total_pnl"] == 8


def test_no_history_row_on_a_holiday(tmp_path):
    p = tmp_path / "h.json"
    p.write_text('[{"d": "2026-12-24", "a": 1}, {"d": "2026-12-25", "a": 1}]')
    assert [x["d"] for x in overview.history(p, XMAS, dict(a=2))] == ["2026-12-24"]
    assert [x["d"] for x in overview.history(p, XMAS + dt.timedelta(days=3), dict(a=2))] == ["2026-12-24", "2026-12-28"]
