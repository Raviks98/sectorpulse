import pathlib
import sys
import types

import numpy as np
import pandas as pd

try:
    import yfinance  # noqa: F401
except ImportError:
    sys.modules["yfinance"] = types.ModuleType("yfinance")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import swing_live as sl  # noqa: E402

DAYS = pd.bdate_range(end="2026-12-14", periods=260)


def hourly(seed):
    r = np.random.default_rng(seed)
    rows, p = [], 100.0
    for d in DAYS:
        for k in range(7):
            t = pd.Timestamp(d.strftime("%Y-%m-%d") + " 09:15", tz="Asia/Kolkata") + pd.Timedelta(minutes=60 * k)
            o = p
            c = o * (1 + r.normal(0.0004, 0.004))
            rows.append((t, o, max(o, c) * 1.001, min(o, c) * 0.999, c, 1e5 * (1 + abs(r.normal(0, .3)))))
            p = c
    return pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume"]).set_index("t")


def test_forming_bar_is_dropped_and_last_bar_ends_at_1530():
    x = hourly(1)
    assert sl.drop_forming(x, pd.Timestamp("2026-12-14 11:30", tz="Asia/Kolkata")).index[-1].hour == 10
    assert sl.drop_forming(x, pd.Timestamp("2026-12-14 15:35", tz="Asia/Kolkata")).index[-1].hour == 15


def test_list_is_the_79_plus_104_stocks_without_repeats():
    lst = sl.load_list()["symbols"]
    names = [x["symbol"] for x in lst]
    assert len(names) == len(set(names)) == 164 and all("symbol" in x for x in lst)
    sets = [x["set"] for x in lst]
    assert sets.count("yahoo79") + sets.count("both") == 79 and sets.count("dhan104") + sets.count("both") == 104


def test_signal_record_follows_the_pine_levels():
    b = hourly(2)
    last = b.index[-1].date()
    d = np.asarray(b.index.date)
    h = np.asarray(b.index.hour)
    prior = b.high.iloc[:-7].tail(200).max()
    for hrs, last_bar in (([11, 12], False), ([13, 14], True)):
        m = (d == last) & np.isin(h, hrs)
        b.loc[m, "volume"] *= 6
        if last_bar:
            b.loc[m, ["open", "low"]] = prior
            b.loc[m, "close"] = prior * 1.12
            b.loc[m, "high"] = prior * 1.125
        else:
            b.loc[m, "close"] = b.loc[m, "open"] * 1.001
    m = (d == last) & (h == 15)  # the short closing bar carries on from the breakout
    b.loc[m, ["open", "close", "high", "low"]] = [prior * 1.12, prior * 1.13, prior * 1.135, prior * 1.115]
    idx = hourly(9)
    idx["close"] = idx["close"] * np.linspace(0.5, 1.5, len(idx))
    now = pd.Timestamp("2026-12-14 15:20", tz="Asia/Kolkata")  # the 13:15 bar has just finished
    trig, live, frames = sl.scan({"BBB": b}, idx, now, {"BBB": {"symbol": "BBB", "trades": 4}})
    assert len(trig) == 1 and not live and "BBB" in frames
    r = trig[0]
    assert r["swing"] and r["tf"] == "2h" and r["status"] == "trigger"
    risk = r["close"] - r["stop"]
    assert abs(r["t2"] - (r["close"] + 2 * risk)) < 0.02  # target = signal close + 2 x risk
    assert abs(r["t3"] - (r["close"] + 3 * risk)) < 0.02
    # one bar later it is no longer a new trigger but is still running
    later = pd.Timestamp("2026-12-14 16:05", tz="Asia/Kolkata")
    trig2, live2, _ = sl.scan({"BBB": b}, idx, later, {})
    assert not trig2 and len(live2) == 1 and live2[0]["age"] >= 1


def test_swing_exit_full_at_target_or_stop():
    import ledger
    n = 10
    o = np.full(n, 100.0); c = o.copy(); h = np.full(n, 101.0); l = np.full(n, 99.0)
    # signal bar 0 closes at 100 (the entry), stop 95, target 110
    h[2] = 111.0                      # the target is reached on bar 2: the whole position leaves at 110
    st, r, how, bars, *_ = ledger.pine(o, h, l, c, 0, 95.0, 110.0, 20)
    assert st == "done" and how == "target" and bars == 2 and abs(r - 2.0) < 1e-9
    # straight to the stop
    l2 = np.full(n, 99.0); l2[1] = 94.0
    assert ledger.pine(o, h, l2, c, 0, 95.0, 110.0, 20)[:3] == ("done", -1.0, "stop")
    # one bar touches both: the stop counts first
    h4 = h.copy(); h4[1] = 111.0
    assert ledger.pine(o, h4, l2, c, 0, 95.0, 110.0, 20)[2] == "stop"
    # a gap above the target fills at the open
    o5 = o.copy(); o5[3] = 112.0
    h5 = np.full(n, 101.0); h5[3] = 113.0
    assert abs(ledger.pine(o5, h5, l, c, 0, 95.0, 110.0, 20)[1] - 2.4) < 1e-9
    # closed at or below the stop: skipped
    c3 = c.copy(); c3[0] = 94.0
    assert ledger.pine(o, h, l, c3, 0, 95.0, 110.0, 20)[2] == "skip"


def test_older_swing_records_are_recalculated_once():
    import pandas as pd
    import ledger
    idx = pd.date_range("2026-12-15 09:15", periods=10, freq="h")
    d = pd.DataFrame(dict(open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0), index=idx)
    d.loc[idx[2], "high"] = 111.0
    e = dict(id="x", tf="2h", s="AAA", b=str(idx[0]), e=100.0, st=95.0, t2=110.0, ts=0, o="target", done=True, sw=True, r=1.43)
    ledger.settle([e], "2h", lambda s: d.assign(e9=1.0, e21=1.0), 20, pd.Timestamp("2026-12-16"))
    assert e["v"] == 2 and e["o"] == "target" and abs(e["r"] - 2.0) < 1e-9
    # a record whose bar is no longer in the data is left alone
    f = dict(e, v=1, b="2020-01-01 09:15:00", r=1.43)
    ledger.settle([f], "2h", lambda s: d.assign(e9=1.0, e21=1.0), 20, pd.Timestamp("2026-12-30"))
    assert f["o"] == "target" and f["r"] == 1.43


def test_lab_summary_matches_the_trade_file(tmp_path):
    import json
    rows = []
    for k in range(12):
        rows.append(["AAA", f"2025-0{1 + k % 9}-1{k % 9} 13:15", 100, 95, 110, 2.0 if k % 2 else -1.0, 1, 3, 0, 5, 3, 100, 0.5, 80, 10, "x"])
    cols = ["sym", "signal", "entry", "stop", "target", "R", "hit", "bars", "open", "risk_pct", "vol_x", "room_pct", "avg_gap", "body_pct", "value_cr", "exit"]
    tp = tmp_path / "t.json"; tp.write_text(json.dumps(dict(cols=cols, user_rows=rows)))
    out = sl.lab_summary(tp, None, tmp_path / "o.json")
    assert out["rows"][0]["all"]["n"] == 12 and (tmp_path / "o.json").exists()


def test_extra_frames_follow_open_records_outside_the_list():
    import pandas as pd
    import swing_live as S
    ix = pd.date_range("2026-12-10 09:15", periods=60, freq="h", tz="Asia/Kolkata")
    ix = ix[(ix.hour >= 9) & (ix.hour <= 15)]
    x = pd.DataFrame(dict(open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0), index=ix)
    now = pd.Timestamp("2026-12-21 12:40", tz="Asia/Kolkata")
    out = S.extra_frames(["ZZZ", "NONE"], lambda syms: {"ZZZ": x}, now)
    assert list(out) == ["ZZZ"] and len(out["ZZZ"]) > 0 and list(out["ZZZ"].columns) == ["open", "high", "low", "close", "volume"]
    assert S.extra_frames([], lambda syms: 1 / 0, now) == {}
    assert S.extra_frames(["ZZZ"], lambda syms: 1 / 0, now) == {}
