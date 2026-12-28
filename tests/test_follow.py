import datetime as dt
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import notify  # noqa: E402
import reclaim_live as RL  # noqa: E402

DAY = "2026-12-23"


def run(tmp_path, monkeypatch, start, fail_login=0):
    """A whole afternoon on a made-up clock. Stock A reaches its target at 11:20, B is held to the cut-off; D is a Dawn Auction and 9:30 Leader Dip stock."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(RL, "OUT", tmp_path)
    monkeypatch.setattr(RL.D, "load_universe", lambda *a, **k: dict(A="1", B="2", D="3"))
    monkeypatch.setattr(RL, "feed_date", lambda s: None)
    monkeypatch.setattr(RL.D, "snapshot", lambda *a, **k: dict(D=dict(open=95.0, high=96.0, ltp=96.0, prev=100.0)))
    box = dict(now=dt.datetime.fromisoformat(f"{DAY}T{start}").replace(tzinfo=RL.IST), logins=0)
    t0 = dt.datetime.fromisoformat(f"{DAY}T09:15:00+05:30")

    def candles(api, tok, frm, to, pc, sleep=None, **k):
        out = []
        for i in range(75):
            t = t0 + dt.timedelta(minutes=5 * i)
            if t <= box["now"]:
                hi = 103.0 if tok == "1" and i >= 25 else 100.5
                out.append([t.strftime("%Y-%m-%d %H:%M"), 100.0, hi, 99.8, 100.2, 1000])
        return out
    monkeypatch.setattr(RL.D, "candles5", candles)

    def login():
        box["logins"] += 1
        if box["logins"] <= fail_login:
            raise RuntimeError("down")
        return object()
    e = lambda s: dict(id=f"{s}-{DAY}", s=s, d=DAY, sig_t="09:40", seen="09:45", entry=100.0, stop=99.0, target=102.0, risk_pct=1.0, vol_x=2, st="open", exit=100.0, exit_t="10:35", r=0.0, prov=False, done=False)
    (tmp_path / "reclaim_ledger.json").write_text(json.dumps([e("A"), e("B")]))
    t = dict(symbol="D", group="", date=DAY, limit=96.0, entry=95.0, target=100.0, exit=95.0, qty=10, gap=-5.0, reason="open", pct=-.2, pnl=-2.0, rs=90)
    (tmp_path / "dawn_live.json").write_text(json.dumps(dict(date=DAY, status="live", trades=[t], dip=dict(status="live", bought="09:30:01", trades=[dict(t)]))))
    (tmp_path / "dawn.json").write_text(json.dumps(dict(next=dict(after="2026-12-22", on=True, list=[dict(symbol="D", close=100.0, limit=96.0)]))))
    (tmp_path / "telegram_morning.json").write_text(json.dumps(dict(sent={k: DAY for k in (f"reclaim:A-{DAY}", f"reclaim:B-{DAY}", f"dawn:{DAY}:D", f"dip:{DAY}:D")})))
    got = []
    real = notify.once
    monkeypatch.setattr(notify, "once", lambda path, items, today, post: real(path, items, today, lambda m: got.append((box["now"].strftime("%H:%M"), m.split("\n")[0], m)) or True))
    go = lambda: RL.follow(login, sleep=lambda s: box.update(now=box["now"] + dt.timedelta(seconds=s)), clock=lambda: box["now"])
    assert go() == 0
    return got, box, go


def test_a_whole_afternoon(tmp_path, monkeypatch):
    got, box, go = run(tmp_path, monkeypatch, "10:42:00")
    assert [(t, h.split("<b>")[1].split("</b>")[0]) for t, h, _ in got] == [
        ("11:25", "9:15 RECLAIM · EXIT"), ("15:00", "SQUARE-OFF REMINDER"), ("15:10", "9:15 RECLAIM · EXIT"), ("15:10", "SELL NOW · SQUARE-OFF 3:15"),
        ("15:36", "DAWN AUCTION · EXIT"), ("15:36", "9:30 LEADER DIP · EXIT"), ("15:36", "DAY SUMMARY")]
    assert "4 trades: 3 won, 1 lost" in got[-1][2] and box["now"].strftime("%H:%M") == "15:36" and box["logins"] <= 6
    n = len(got)
    assert go() == 0 and len(got) == n                       # a second run the same day says nothing again


def test_a_late_start_and_failed_logins(tmp_path, monkeypatch):
    got, box, _ = run(tmp_path, monkeypatch, "15:50:00", fail_login=1)
    assert sum("EXIT" in h for _, h, _ in got) == 4 and "SUMMARY" in got[-1][1] and not any("REMINDER" in h for _, h, _ in got)


def idle(tmp_path, monkeypatch, published):
    """A day without trades of our own. published(clock) is the Intraday Reversal file on GitHub at that moment."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr(RL, "OUT", tmp_path)
    box = dict(now=dt.datetime(2026, 12, 23, 10, 42, tzinfo=RL.IST))
    monkeypatch.setattr(RL.V, "published", lambda: published(box["now"].strftime("%H:%M")))
    got = []
    real = notify.once
    monkeypatch.setattr(notify, "once", lambda path, items, today, post: real(path, items, today, lambda m: got.append((box["now"].strftime("%H:%M"), m.split("<b>")[1].split("</b>")[0])) or True))
    assert RL.follow(lambda: 1 / 0, sleep=lambda s: box.update(now=box["now"] + dt.timedelta(seconds=s)), clock=lambda: box["now"]) == 0
    return got, box["now"].strftime("%H:%M")


def test_nothing_to_follow(tmp_path, monkeypatch):
    assert idle(tmp_path, monkeypatch, lambda hm: dict(days=[dict(date=DAY)], open=[], closed=[], today=dict(date=DAY, status="entered"))) == ([], "10:42")


def test_a_day_without_any_decision_ends_when_the_reversal_can_no_longer_enter(tmp_path, monkeypatch):
    assert idle(tmp_path, monkeypatch, lambda hm: None) == ([], "11:35")


def test_only_reversal_trades_are_followed_without_a_login(tmp_path, monkeypatch):
    t = dict(symbol="R", date=DAY, entry=100.0, qty=200, fall_pct=-3.5, last=101.0)

    def published(hm):
        if hm < "10:50":
            return None
        over = hm >= "15:24"
        return dict(days=[dict(date=DAY)], today=dict(date=DAY, status="closed" if over else "entered"), open=[] if over else [t], closed=[dict(t, exit=102.0, net_pct=0.018, pnl=360.0)] if over else [])
    assert idle(tmp_path, monkeypatch, published)[0] == [("10:50", "INTRADAY REVERSAL"), ("15:00", "SQUARE-OFF REMINDER"), ("15:10", "SELL NOW · SQUARE-OFF 3:15"), ("15:25", "INTRADAY REVERSAL · EXIT"), ("15:36", "DAY SUMMARY")]


def test_a_big_fall_is_told_once_a_step(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    now, got = dt.datetime(2026, 12, 23, 11, 0, tzinfo=RL.IST), []
    (tmp_path / "reversal.json").write_text(json.dumps(dict(open=[dict(symbol="R", date=DAY, entry=100.0, qty=200, fall_pct=-5.0)], closed=[], today=dict(date=DAY, status="entered"))))
    tell = lambda p, lc=50.0: notify.falls(tmp_path, now, dict(R=dict(ltp=p, lc=lc)), lambda m: got.append(m) or True)
    assert [tell(98.0), tell(96.9), tell(96.0), tell(91.0), tell(94.0), tell(92.5, 92.0)] == [0, 1, 0, 1, 0, 1]
    assert "-3.1%" in got[0] and "BIG FALL" in got[1] and "Lower circuit" in got[2] and tell(0) == 0
