import datetime as dt
import json
import pathlib
import sys
import urllib.error

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import notify as N  # noqa: E402

DAY = "2026-12-23"
at = lambda d, hm: dt.datetime.fromisoformat(d + "T" + hm).replace(tzinfo=N.IST)


@pytest.fixture
def box(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "1:SECRET")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "7")
    got = []
    return tmp_path, got, lambda t: got.append(t) or True


def put(p, n, o):
    (p / n).write_text(json.dumps(o))


def trade(s, **k):
    return dict(dict(id=s + "-" + DAY, s=s, d=DAY, st="open", entry=50.0, stop=49.0, target=52.0, sig_t="09:40", seen="09:45"), **k)


def test_one_card_per_stock_sent_once(box):
    p, got, post = box
    put(p, "reclaim_ledger.json", [trade("OLD", d="2026-12-22"), trade("M&M"), trade("Y")])
    assert N.morning(p, at(DAY, "09:45:50"), post) == 2 and N.morning(p, at(DAY, "09:50:50"), post) == 0
    assert "<b>M&amp;M</b>" in got[0] and "₹49.00  (-2.0%)" in got[0] and got[0].chart == "M&M" and got[1].chart == "Y"


def test_dawn_and_dip(box):
    p, got, post = box
    pick = dict(symbol="A", expect=95.0, limit=96.0, target=100.0, gap=-5.0)
    put(p, "dawn_live.json", dict(date=DAY, status="expected", clock="09:03:04", picks=[pick]))
    assert N.morning(p, at(DAY, "09:03:05"), post) == 0 and N.morning(p, at(DAY, "09:05:34"), post) == 1 and N.morning(p, at(DAY, "09:06:04"), post) == 0
    t, d = dict(symbol="A", entry=95.0, target=100.0, gap=-5.0), dict(trades=[dict(symbol="A", entry=None)])
    put(p, "dawn_live.json", dict(date=DAY, status="live", trades=[t], dip=d))
    assert N.morning(p, at(DAY, "09:15:10"), post) == 1
    d["trades"][0]["entry"] = 94.0
    put(p, "dawn_live.json", dict(date=DAY, status="live", trades=[t], dip=d))
    assert N.morning(p, at(DAY, "09:30:03"), post) == 1 and "LEADER DIP" in got[-1] and N.morning(p, at("2026-12-24", "09:30:03"), post) == 0


def test_when_telegram_is_down_it_stops_after_two_and_tries_again_later(box):
    p, got, post = box
    put(p, "reclaim_ledger.json", [trade(s) for s in "ABCDE"])
    tried = []
    assert N.morning(p, at(DAY, "09:46:00"), lambda t: tried.append(t)) == 0 and len(tried) == 2
    assert N.morning(p, at(DAY, "09:51:00"), post) == 5


def test_a_grade_and_weekly(box):
    p, got, post = box
    fri = "2026-12-18"
    s = dict(symbol="AAA", signal=fri, stop=90.0, target=120.0, close=100.0)
    put(p, "portfolio.json", dict(pending=[s, dict(s, symbol="OLD", signal="2026-12-01")]))
    L = [dict(rank=i + 1, symbol=f"S{i}", close=10.0, score=99.0) for i in range(20)]
    w = dict(slots=20, positions=[dict(symbol="S0"), dict(symbol="Z", go=True, last=9.0, entry=10.0)] + [dict(symbol=f"H{i}") for i in range(16)], market=dict(date=fri, on=True, week_done=True, list=L), now={})
    put(p, "weekly_leaders.json", w)
    assert N.daily(p, at(fri, "16:10:00"), post) == 3 and N.daily(p, at(fri, "19:00:00"), post) == 0
    assert "AAA" in got[0] and [f"<b>S{i}</b>" in got[1] for i in range(5)] == [False, True, True, True, False]


def test_samples_cover_every_kind_and_the_chart_code(box):
    S = N.samples()
    assert len(S) == 7 and all("SAMPLE" in m for m in S)
    assert sum("NSE%3AM_M" in json.dumps(N.buttons(m)) for m in S) == 1 and sum(not N.buttons(m) for m in S) == 1


def test_the_token_is_never_printed(box, monkeypatch, capsys):
    def bad(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 500, "x", {}, None)
    monkeypatch.setattr(N.urllib.request, "urlopen", bad)
    assert N.send("x", sleep=lambda s: None) is False
    assert "SECRET" not in capsys.readouterr().out


def day(p, now, reclaim=(), dawn=(), dip=()):
    put(p, "reclaim_ledger.json", list(reclaim))
    put(p, "dawn_live.json", dict(date=DAY, status="live", ts=int(now.timestamp()), trades=list(dawn), dip=dict(trades=list(dip))))


def rec(s, st, r=1.9, **k):
    return trade(s, st=st, r=r, exit=52.0, exit_t="10:10", risk_pct=2.0, done=st != "open", **k)


def dw(s, reason, pct):
    return dict(symbol=s, entry=100.0, target=105.0, gap=-5.0, exit=100 + pct, reason=reason, pct=pct, pnl=200 * pct)


def test_exits_reminder_and_summary(box):
    p, got, post = box
    now = at(DAY, "11:00:20")
    day(p, now, [rec("WIN", "target"), rec("OPEN", "open", -0.2)], [dw("D", "open", -1.0)], [dw("D", "open", 0.5)])
    assert N.morning(p, now, post) == 5 and "RECLAIM · EXIT" in got[-1] and "+3.8% after costs" in got[-1] and "10:10 candle" in got[-1]
    assert N.morning(p, at(DAY, "11:05:20"), post) == 0
    assert N.reminder(p, at(DAY, "15:00:20"), post) == 1 and N.reminder(p, at(DAY, "15:05:20"), post) == 0
    assert "3 trades still open" in got[-1] and "WIN" not in got[-1]
    now = at(DAY, "15:36:00")
    day(p, now, [rec("WIN", "target"), rec("OPEN", "eod", -0.2)], [dw("D", "open", -1.0)], [dw("D", "open", 0.5)])
    assert N.morning(p, now, post) == 3 and N.summary(p, now, post) == 1 and N.summary(p, now, post) == 0
    assert "4 trades: 2 won, 2 lost" in got[-1] and "+₹580" in got[-1]                      # 760 - 80 - 200 + 100


def test_a_signal_that_never_became_a_trade_is_taken_back_only_if_it_was_told(box):
    p, got, post = box
    now = at(DAY, "09:45:50")
    day(p, now, [trade("A")])
    assert N.morning(p, now, post) == 1
    day(p, now, [trade("A", st="gap", done=True), trade("B", st="gap", done=True)])
    assert N.morning(p, now, post) == 1 and "CANCELLED" in got[-1] and "<b>A</b>" in got[-1]
    assert N.summary(p, now, post) == 0 and N.reminder(p, now, post) == 0


def test_a_grade_and_weekly_exits(box):
    p, got, post = box
    c = dict(symbol="C", entry=100.0, exit=90.0, pct=-10.4, reason="stop", exit_date=DAY)
    put(p, "portfolio.json", dict(pending=[], closed=[c, dict(c, symbol="LONGAGO", exit_date="2026-11-02")]))
    pos = [dict(symbol="GO", go=True, last=110.0, entry=100.0), dict(symbol="STAY", last=110.0, entry=100.0)]
    w = dict(slots=20, positions=pos, market=dict(date=DAY, on=True, week_done=False, list=[]), now={}, closed=[dict(c, symbol="SOLD")])
    put(p, "weekly_leaders.json", w)
    assert N.daily(p, at(DAY, "16:10:00"), post) == 3 and N.daily(p, at(DAY, "19:10:00"), post) == 0
    assert "Stop hit" in got[0] and "GO" in got[1] and "STAY" not in got[1] and "SOLD" in got[2] and not any("LONGAGO" in g for g in got)


def rev(status="entered", live=(), closed=()):
    return dict(today=dict(date=DAY, status=status, regime=dict(trend5_pct=-0.35, cut_pct=-1.469)), open=list(live), closed=list(closed), days=[dict(date=DAY)])


def test_intraday_reversal(box):
    p, got, post = box
    t = dict(symbol="R", date=DAY, entry=100.0, qty=200, fall_pct=-3.5)
    old = dict(t, symbol="YESTERDAY", date="2026-12-22", exit=1.0, net_pct=-0.5, pnl=-1.0)
    put(p, "reversal.json", rev(live=[t, dict(t, symbol="S", last=101.0)], closed=[old]))
    assert N.morning(p, at(DAY, "10:15:05"), post) == 2 and N.morning(p, at(DAY, "10:20:05"), post) == 0
    assert "INTRADAY REVERSAL" in got[0] and "since the open" not in got[0] and got[0].chart == "R"
    assert N.reminder(p, at(DAY, "15:00:20"), post) == 1 and "15:15" not in got[-1]
    done = [dict(t, exit=99.0, net_pct=-0.012, pnl=-240.0), dict(t, symbol="S", exit=102.0, net_pct=0.018, pnl=360.0)]
    put(p, "reversal_now.json", rev("closed", closed=[old] + done))
    assert N.morning(p, at(DAY, "15:25:20"), post) == 2 and N.summary(p, at(DAY, "15:36:00"), post) == 1
    assert "2 trades: 1 won, 1 lost" in got[-1] and "+₹120" in got[-1] and "YESTERDAY" not in "".join(got)
    put(p, "reclaim_ledger.json", [rec("LATE", "eod", 0.5)])                                 # one more result: the summary is sent again, once
    assert N.summary(p, at(DAY, "15:50:00"), post) == 1 and N.summary(p, at(DAY, "15:51:00"), post) == 0


def test_intraday_reversal_says_once_that_it_stays_out(box):
    p, got, post = box
    put(p, "reversal.json", rev("regime_off"))
    assert N.morning(p, at(DAY, "10:15:05"), post) == 1 and N.morning(p, at(DAY, "10:20:05"), post) == 0 and "%" not in got[0]
    assert N.morning(p, at("2026-12-24", "10:00:00"), post) == 0


def test_no_message_explains_a_rule(box):
    text = "\n".join(N.samples())
    for w in ("average", "Exit at", "Exit when", "Delivery", "top fifth", "since the open", "last close  (", "15:05", "15:15", "weak", "results against"):
        assert w not in text, w
