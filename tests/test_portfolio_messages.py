import datetime as dt
import json

import notify as N

DAY = "2026-12-28"
at = lambda t: dt.datetime.fromisoformat(f"{DAY}T{t}").replace(tzinfo=N.IST)


def box(tmp, monkeypatch, pick):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(N, "chosen", lambda: pick)
    put = lambda n, o: (tmp / n).write_text(json.dumps(o))
    t = dict(symbol="DAWNS", group="", entry=95.0, target=100.0, exit=95.0, pct=-.2, pnl=-2.0, reason="open")
    put("dawn_live.json", dict(date=DAY, status="live", ts=at("10:00:00").timestamp(), trades=[t], dip=dict(trades=[dict(t, symbol="DIPS")])))
    put("reversal.json", dict(today=dict(date=DAY), open=[dict(symbol="REVS", date=DAY, entry=100.0, qty=10)], closed=[]))
    put("reclaim_ledger.json", [dict(id="q", s="RECL", d=DAY, st="open", entry=50.0, stop=49.0, target=52.0, seen="09:45", exit=50.0, r=0.0, risk_pct=2.0, done=False)])
    L = [dict(rank=1, symbol="WEEK", close=10.0)]
    put("weekly_leaders.json", dict(slots=20, positions=[], market=dict(date=DAY, on=True, week_done=True, list=L), now={}))
    put("portfolio.json", dict(pending=[dict(symbol="AGR", signal=DAY, close=100.0, stop=95.0, target=110.0)]))


def run(tmp):
    got = []
    post = lambda m: got.append(m) or True
    N.started(tmp, at("08:56:00"), post); N.morning(tmp, at("10:20:00"), post); N.reminder(tmp, at("15:00:30"), post); N.squareoff(tmp, at("15:14:30"), post); N.squareoff(tmp, at("15:14:50"), post); N.daily(tmp, at("19:00:00"), post)
    return got


def test_only_the_portfolio(tmp_path, monkeypatch):
    box(tmp_path, monkeypatch, {"riders", "agrade", "momentum", "reversal", "dip", "fno"})
    got = run(tmp_path)
    all_ = "\n".join(got)
    assert not any(x in all_ for x in ("DAWNS", "RECL", "WEEK", "Dawn Auction", "Reclaim", "WEEKLY"))
    assert all(x in all_ for x in ("DIPS", "REVS", "AGR"))
    assert [m.side for m in got] == [None, "BUY", "BUY", "SELL", "SELL", "BUY"]
    assert "SELL NOW" in got[4] and "DIPS" in got[4] and "REVS" in got[4]


def test_everything_without_a_list(tmp_path, monkeypatch):
    box(tmp_path, monkeypatch, None)
    all_ = "\n".join(run(tmp_path))
    assert all(x in all_ for x in ("DAWNS", "RECL", "WEEK", "DIPS", "REVS", "AGR"))


def test_night_call_follows_the_ticked_indices(monkeypatch):
    monkeypatch.setattr(N, "chosen", lambda: {"fno"})
    monkeypatch.setattr(N, "indexes", lambda: {"SENSEX", "BANKNIFTY"})
    assert N.wanted("night:2026-12-28:SENSEX") and N.wanted("nightdue:2026-12-28:BANKNIFTY") and not N.wanted("night:2026-12-28:NIFTY")
    assert N.wanted("nightdue:2026-12-28:NIFTY", {"night:2026-12-28:NIFTY": "x"}) and not N.wanted("nightdue:2026-12-28:NIFTY", {"night:2026-12-24:NIFTY": "x"})


def test_night_call_is_nifty_only_without_a_plan(monkeypatch):
    monkeypatch.setattr(N, "chosen", lambda: {"fno"})
    assert N.wanted("night:2026-12-28:NIFTY") and not N.wanted("night:2026-12-28:SENSEX") and not N.wanted("nightout:2026-12-28:BANKNIFTY")


def test_silent_summary_counts_as_done(tmp_path, monkeypatch):
    box(tmp_path, monkeypatch, {"agrade"})
    got = []
    N.summary(tmp_path, at("15:40:00"), lambda m: got.append(m) or True)
    assert got == [] and N.summary_key(DAY, N.day_trades(tmp_path, at("15:40:00"))) in json.loads((tmp_path / "telegram_morning.json").read_text())["sent"]


def test_the_saved_list():
    assert N.chosen_file() == set()                  # the PC sends by My plan; GitHub cannot see the plan
