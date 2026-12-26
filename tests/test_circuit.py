import datetime as dt
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import circuit as C  # noqa: E402
import dawn  # noqa: E402
import dip  # noqa: E402
import notify  # noqa: E402
import reclaim_live as L  # noqa: E402
import reversal as R  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def test_at_floor():
    q = lambda ltp, prev=100., low=None, **k: dict(ltp=ltp, prev=prev, low=low or ltp, **k)
    assert C.at_floor(q(90, lc=90)) and C.at_floor(q(90.4, lc=90)) and not C.at_floor(q(91, lc=90))
    assert not C.at_floor(q(95, lc=80))                       # exactly 5% down, but the official limit is 20%
    assert C.at_floor(q(95)) and C.at_floor(q(80.05)) and not C.at_floor(q(93))
    assert not C.at_floor(q(95, low=92))                      # it has already traded lower, so 5% is not its limit
    assert C.at_floor(q(95, lc=90, newest=90))                # fell into it between the two quotes
    assert C.at_floor(q(97, lc=90, open=90), 90) and not C.at_floor({}) and not C.at_floor(None)


def test_reversal_skips_and_fills_from_the_next():
    prep = dict(date="2026-12-17", regime=dict(ok=True, trend5_pct=-2, cut_pct=-1.469, on=True, stocks=200), stocks={f"S{i}": .02 for i in range(120)})
    snap = {f"S{i}": dict(open=100., ltp=100 - (12 - i * .5 if i < 14 else 0), low=80., prev=100., lc=60.) for i in range(120)}
    snap["S0"]["lc"], snap["S3"]["lc"] = 88., 89.5
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 10, 15, 5, tzinfo=IST), {}, given=(prep["regime"], R.rows_from_quotes(prep, snap)))
    assert [t["symbol"] for t in st["open"]] == [f"S{i}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11)]
    assert st["today"]["locked"] == ["S0", "S3"] and st["today"]["taken"][0] == "S1"


def test_dawn_and_dip():
    now = dt.datetime(2026, 12, 17, 9, 15, 8, tzinfo=IST)
    nxt = dict(on=True, after="2026-12-16", list=[dict(symbol=f"A{i}", close=100., limit=96., rs=90) for i in range(8)])
    snap = {f"A{i}": dict(open=90. + i * .5, high=95., low=89., ltp=93., prev=100., lc=80.) for i in range(8)}
    snap["A0"].update(lc=90.)
    r = dawn.from_quotes(nxt, snap, now)
    assert [t["symbol"] for t in r["trades"]] == ["A1", "A2", "A3", "A4", "A5"] and r["locked"] == ["A0"]
    P = [dip.pick(t) for t in r["trades"]]
    snap["A2"].update(ltp=85., lc=85.)
    dip.enter(P, snap)
    assert [t["reason"] for t in P] == ["open", "locked", "open", "open", "open"] and P[1]["entry"] is None
    dip.follow(P, {"A2": dict(ltp=99.)})
    assert P[1]["reason"] == "locked" and P[1]["entry"] is None


class Api:
    def __init__(self, lc):
        self.lc, self.asked = lc, []

    def getMarketData(self, mode, ex):
        self.asked.append((mode, ex["NSE"]))
        return dict(status=True, data=dict(fetched=[dict(symbolToken=t, lowerCircuit=self.lc[t], ltp=50.) for t in ex["NSE"]]))


def test_official_limit_is_asked_only_when_missing(capsys):
    a = Api({"1": 50., "2": 40.})
    snap = L.with_limits(a, {"X": "1", "Y": "2", "Z": "3"}, dict(X=dict(ltp=60.), Y=dict(ltp=50.), Z=dict(ltp=1., lc=1.)), ["X", "Y", "Z"], lambda s: None)
    assert a.asked == [("FULL", ["1", "2"])] and snap["X"]["lc"] == 50. and C.at_floor(snap["X"]) and not C.at_floor(snap["Y"])

    class Bad:
        def getMarketData(self, *k):
            raise OSError("down")
    assert L.with_limits(Bad(), {"X": "1"}, dict(X=dict(ltp=95., prev=100., low=95.)), ["X"], lambda s: None)["X"].get("lc") is None


def test_telegram_says_what_was_left_out(tmp_path):
    now = dt.datetime(2026, 12, 17, 10, 16, tzinfo=IST)
    (tmp_path / "dawn_live.json").write_text(json.dumps(dict(date="2026-12-17", status="live", trades=[], locked=["AAA"], dip=dict(trades=[dict(symbol="BBB", reason="locked", entry=None)]))))
    (tmp_path / "reversal.json").write_text(json.dumps(dict(today=dict(date="2026-12-17", status="entered", locked=["CCC"]), open=[], closed=[])))
    t = "\n".join(m for _, m in notify.morning_items(tmp_path, now, tmp_path / "t.json"))
    assert all(x in t for x in ("AAA", "BBB", "CCC")) and t.count("NOT BOUGHT") == 3
    assert notify.day_trades(tmp_path, now) == []


def test_evening_record_leaves_out_the_same_stocks(tmp_path):
    import numpy as np
    import pandas as pd
    d = pd.bdate_range("2026-12-01", periods=4)
    S = ["A", "B"]
    f = lambda v: pd.DataFrame([[v, v]] * 4, d, S, dtype=float)
    D = dict(c=f(100), o=f(100), h=f(101), l=f(99), atr=f(.04), elig=f(1) > 0, jump=f(0) > 0, rs=f(90), ma200=f(50), val=f(50), m5=pd.Series([-.03] * 4, d))
    D["o"].iloc[2] = 90.
    D["l"].iloc[2] = 90.
    D["c"].iloc[2] = 92.
    D["h"].iloc[2] = 93.
    st = dict(ver=dawn.VER, rule=dawn.RULE, started="2026-12-02", last_date="2026-12-02", closed=[], days=[])
    p = tmp_path / "dawn.json"
    p.write_text(json.dumps(st))
    r = dawn.live_update(p, D, True, dt.datetime(2026, 12, 3, 18, tzinfo=IST), None, dict(date="2026-12-03", locked=["A"]))
    assert [c["symbol"] for c in r["closed"] if c["date"] == "2026-12-03"] == ["B"]
    r = dawn.live_update(p, D, True, dt.datetime(2026, 12, 3, 18, tzinfo=IST), None, dict(date="2026-12-01", locked=["A"]))
    assert len([c for c in r["closed"] if c["date"] == "2026-12-03"]) == 2
