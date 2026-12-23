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
    w = dict(slots=20, positions=[dict(symbol="S0"), dict(symbol="Z", go=True)] + [dict(symbol=f"H{i}") for i in range(16)], market=dict(date=fri, on=True, week_done=True, list=L), now={})
    put(p, "weekly_leaders.json", w)
    assert N.daily(p, at(fri, "16:10:00"), post) == 2 and N.daily(p, at(fri, "19:00:00"), post) == 0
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
