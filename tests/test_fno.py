import datetime as dt
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import fno as F  # noqa: E402

at = lambda d, hm: dt.datetime.fromisoformat(d + "T" + hm + ":30").replace(tzinfo=F.IST)
quiet = lambda s: None


def session(day, o, h, l, c, end="15:30", start="09:15"):
    t, out = dt.datetime.fromisoformat(day + "T" + start), []
    while t.strftime("%H:%M") < end:
        out.append([t.strftime("%Y-%m-%dT%H:%M:00+05:30"), o, o, o, o, 0]); t += dt.timedelta(minutes=5)
    out[1][2], out[2][3], out[-1][4] = h, l, c
    return out


def history(day, up=True, end="15:30"):
    d, B, n = dt.date.fromisoformat(day), [], 0
    while n < 20:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5 and d.isoformat() not in F.HOLIDAYS:
            B = session(d.isoformat(), 1000, 1005, 995, 1000) + B; n += 1
    x = session(day, 1000, 1006 if up else 1010, 999, 1000, end)
    for b in x:
        if b[0][11:16] == "14:55": b[4] = 1005.5 if up else 1003
    return B + x


def test_signal_needs_rise_and_place_and_full_data():
    assert F.signal(history("2026-12-28"), "2026-12-28") is True and F.signal(history("2026-12-28", False), "2026-12-28") is False
    assert F.signal(history("2026-12-28", end="14:40"), "2026-12-28") is None and F.signal(history("2026-12-28")[-150:], "2026-12-28") is None


def test_what_happens_after_three_does_not_matter_and_muhurat_is_left_out():
    B = history("2026-12-28"); B[-1][4] = 900; B[-2][3] = 800
    assert F.signal(B, "2026-12-28") is True
    assert F.signal(session("2026-12-26", 500, 501, 499, 500, "14:45", "13:45") + B, "2026-12-28") is True


def test_expiry_lies_after_the_next_session():
    r = lambda e, k: dict(name="NIFTY", exch_seg="NFO", instrumenttype="OPTIDX", symbol=f"X{k}CE", expiry=e, strike=str(k * 100), token="1", lotsize="65")
    L = [r(e, k) for e in ("29DEC2026", "05JAN2027") for k in (25900, 25950, 26000)]
    assert F.next_session("2026-12-24").isoformat() == "2026-12-28"
    a, b = F.pick(L, "NIFTY", "NFO", 25930, "2026-12-24"), F.pick(L, "NIFTY", "NFO", 25990, "2026-12-28")
    assert (a["expiry"], a["strike"], a["lot"]) == ("2026-12-29", 25950, 65) and (b["expiry"], b["strike"]) == ("2027-01-05", 26000)


class Api:
    def __init__(self, day, ups, depth=True):
        self.day, self.ups, self.depth, self.opt = day, ups, depth, []

    def getCandleData(self, q):
        if q["symboltoken"] == "9": return dict(status=True, data=self.opt)
        return dict(status=True, data=history(self.day, q["symboltoken"] in self.ups))

    def getMarketData(self, mode, x):
        return dict(data=dict(fetched=[dict(depth=dict(buy=[dict(price=119.0)], sell=[dict(price=101.0)]) if self.depth else {})]))


ROWS = [dict(name="NIFTY", exch_seg="NFO", instrumenttype="OPTIDX", symbol="XCE", expiry="05JAN2027", strike="100000", token="9", lotsize="65")]


def test_buy_then_both_sales_and_it_runs_once():
    api, st = Api("2026-12-28", {"99926000"}), dict(open=[], closed=[])
    go = lambda d, hm: F.step(st, at(d, hm), lambda: api, lambda: ROWS, quiet)
    assert not go("2026-12-28", "14:55") and go("2026-12-28", "15:00") and not go("2026-12-28", "15:05")
    t = st["open"][0]
    assert t["buy"] == 101 and t["src"] == "quote" and st["pending"] == ["NIFTY"] and "NIFTY 1000 CE, 05 Jan" == t["opt"]
    assert not go("2026-12-29", "09:16")
    api.opt = [["2026-12-29T09:15:00+05:30", 125.0, 1, 1, 1, 1], ["2026-12-29T09:20:00+05:30", 118.0, 1, 1, 1, 1]]
    assert go("2026-12-29", "09:20") and not st["open"]
    c = st["closed"][0]
    assert c["p915"] == 125 and c["p920"] == 119 and c["src920"] == "quote" and 1480 < c["r915"] < 1510 and st["summary"]["t915"] == c["r915"] and st["pending"] == []


def test_a_late_run_uses_the_candles():
    api, st = Api("2026-12-28", {"99926000"}, depth=False), dict(open=[], closed=[])
    api.opt = [["2026-12-28T15:00:00+05:30", 90.0, 1, 1, 1, 1], ["2026-12-28T15:01:00+05:30", 100.0, 1, 1, 1, 1]]
    assert F.step(st, at("2026-12-28", "15:20"), lambda: api, lambda: ROWS, quiet) and st["open"][0]["buy"] == 100 and st["open"][0]["src"] == "candle"


def test_nothing_to_do_means_no_login():
    boom = lambda: 1 / 0
    for d, hm in (("2026-12-26", "15:00"), ("2026-12-28", "11:00")):
        assert F.step(dict(open=[], closed=[]), at(d, hm), boom, boom) is False


def test_missing_prices_are_tried_again():
    api, st = Api("2026-12-28", set()), dict(open=[], closed=[])
    api.getCandleData = lambda q: dict(status=False)
    assert not F.step(st, at("2026-12-28", "15:00"), lambda: api, lambda: ROWS, quiet) and st.get("checked") is None
