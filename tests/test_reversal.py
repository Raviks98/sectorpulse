import datetime as dt
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import reversal as R  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def make(nst=150, ndays=26, drift=-0.006, fall=None, seed=3):
    """Stocks with price 300. The last 5 past days drift by `drift` a day. Today: stock i opens flat, then at bar 12 is down fall[i]."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end="2026-12-17", periods=ndays)
    frames = {}
    for s in range(nst):
        parts, p = [], 300.0
        for di, d in enumerate(days):
            today = di == len(days) - 1
            dr = drift if len(days) - 7 <= di < len(days) - 1 else 0.0
            ts = d + pd.to_timedelta(np.arange(75) * 5 + 555, unit="m")
            if today:
                tgt = (fall[s] if fall is not None else 0.0)
                path = np.full(75, p)
                path[:12] = p * (1 + np.linspace(0, tgt, 12))
                path[12:] = path[11] * (1 + np.linspace(0, 0.01, 63))   # recovers 1% by the close
                c = path
            else:
                c = p * (1 + dr) ** (np.arange(1, 76) / 75) * (1 + rng.normal(0, 0.0005, 75))
            o = np.r_[c[0], c[:-1]] if not today else np.r_[c[0], c[:-1]]
            if today:
                o = c.copy(); o[0] = p
            h = np.maximum(o, c) * 1.004; l = np.minimum(o, c) * 0.996
            parts.append(pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 200000.0}, index=ts.tz_localize("Asia/Kolkata")))
            p = c[-1]
        frames[f"S{s}"] = pd.concat(parts)
    return frames


def test_regime_on_enters_top_ten_and_exits():
    fall = np.linspace(-0.05, 0.0, 150)           # S0 falls most
    fr = make(fall=fall)
    st = R.blank()
    now = dt.datetime(2026, 12, 17, 10, 23, tzinfo=IST)
    R.step(st, now, fr)
    td = st["today"]
    assert td["regime"]["on"] and td["status"] == "entered"
    assert len(st["open"]) == 10
    assert [t["symbol"] for t in st["open"]][0] == "S0"        # biggest fall first
    assert st["open"][0]["qty"] == int(R.PER // st["open"][0]["entry"])
    R.step(st, dt.datetime(2026, 12, 17, 10, 38, tzinfo=IST), fr)   # a second call does not double up
    assert len(st["open"]) == 10 and len(st["days"]) == 1
    R.step(st, dt.datetime(2026, 12, 17, 15, 22, tzinfo=IST), fr)
    assert not st["open"] and len(st["closed"]) == 10
    t = st["closed"][0]
    assert abs(t["net_pct"] - (t["exit"] / t["entry"] - 1 - R.COST)) < 1e-4
    assert st["summary"]["trades"] == 10 and st["today"]["status"] == "closed"


def test_regime_off_takes_no_trade():
    fr = make(drift=0.0, fall=np.linspace(-0.05, 0.0, 150))
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 10, 23, tzinfo=IST), fr)
    assert st["today"]["status"] == "regime_off" and not st["open"] and st["days"][0]["regime_on"] is False
    assert st["today"]["n_qualify"] > 0                      # shown for information only


def test_too_late_is_missed_and_early_waits():
    fr = make(fall=np.linspace(-0.05, 0.0, 150))
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 9, 40, tzinfo=IST), fr)
    assert st["today"]["status"] == "waiting" and not st["open"]
    R.step(st, dt.datetime(2026, 12, 17, 12, 10, tzinfo=IST), fr)
    assert st["today"]["status"] == "missed" and not st["open"]


def test_light_path_marks_and_exits_with_open_symbols_only():
    fr = make(fall=np.linspace(-0.05, 0.0, 150))
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 10, 23, tzinfo=IST), fr)
    syms = {t["symbol"] for t in st["open"]}
    few = {k: v for k, v in fr.items() if k in syms}
    R.settle(st, dt.datetime(2026, 12, 17, 12, 0, tzinfo=IST), few)
    assert len(st["open"]) == 10 and all("last" in t for t in st["open"])
    R.settle(st, dt.datetime(2026, 12, 17, 15, 21, tzinfo=IST), few)
    assert not st["open"] and len(st["closed"]) == 10


def test_missing_exit_bar_waits_then_uses_last_price():
    fr = make(fall=np.linspace(-0.05, 0.0, 150))
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 10, 23, tzinfo=IST), fr)
    cut = {k: v[v.index < pd.Timestamp("2026-12-17 15:10", tz="Asia/Kolkata")] for k, v in fr.items()}
    R.settle(st, dt.datetime(2026, 12, 17, 15, 21, tzinfo=IST), cut)
    assert len(st["open"]) == 10                         # no 15:15 bar yet, wait
    R.settle(st, dt.datetime(2026, 12, 17, 15, 31, tzinfo=IST), cut)
    assert not st["open"] and st["closed"][0].get("note") == "closed late"


def quotes(fr):
    """What a live feed shows at 10:15:02: today's open and the price at the open of the 10:15 bar."""
    out = {}
    for s, f in fr.items():
        d = f[f.index.normalize() == f.index[-1].normalize()]
        out[s] = dict(open=float(d["open"].iloc[0]), ltp=float(d["open"].iloc[12]))
    return out


def prepared(tmp_path, monkeypatch, fr):
    monkeypatch.setattr(R, "OUT", tmp_path / "reversal.json")
    monkeypatch.setattr(R, "PREP", tmp_path / "c" / "prep.json")
    monkeypatch.setattr(R, "published", lambda: None)
    return R.prepare(fr, dt.date(2026, 12, 17))


def test_quotes_give_the_same_decision_as_the_bars(tmp_path, monkeypatch):
    fr = make(fall=np.linspace(-0.05, 0.0, 150))
    p = prepared(tmp_path, monkeypatch, fr)
    st = R.blank()
    R.step(st, dt.datetime(2026, 12, 17, 10, 23, tzinfo=IST), fr)
    assert R.enter_from_quotes(p, quotes(fr), dt.datetime(2026, 12, 17, 10, 15, 25, tzinfo=IST))
    live = R.load()
    assert live["today"]["regime"]["trend5_pct"] == st["today"]["regime"]["trend5_pct"] and live["today"]["n_qualify"] == st["today"]["n_qualify"]
    assert [(t["symbol"], t["entry"], t["qty"]) for t in live["open"]] == [(t["symbol"], t["entry"], t["qty"]) for t in st["open"]]
    assert live["today"]["source"] == "Angel One" and live["today"]["seen"] == "10:15:25"
    # a second try the same day changes nothing
    assert not R.enter_from_quotes(p, quotes(fr), dt.datetime(2026, 12, 17, 10, 16, tzinfo=IST))


def test_quotes_on_a_normal_day_and_with_missing_prices(tmp_path, monkeypatch):
    fr = make(drift=0.0, fall=np.linspace(-0.05, 0.0, 150))
    p = prepared(tmp_path, monkeypatch, fr)
    now = dt.datetime(2026, 12, 17, 10, 15, 25, tzinfo=IST)
    few = dict(list(quotes(fr).items())[:40])
    assert not R.enter_from_quotes(p, few, now) and R.load() is None      # left to the Market loop
    assert R.enter_from_quotes(p, quotes(fr), now)
    assert R.load()["today"]["status"] == "regime_off" and not R.load()["open"]


def test_prepared_numbers_are_only_used_on_their_day(tmp_path, monkeypatch):
    import json
    fr = make()
    p = prepared(tmp_path, monkeypatch, fr)
    R.PREP.parent.mkdir()
    R.PREP.write_text(json.dumps(p, default=float))
    assert R.load_prep(dt.date(2026, 12, 17)) and R.load_prep(dt.date(2026, 12, 18)) is None


def test_the_copy_with_todays_decision_wins():
    now = dt.datetime(2026, 12, 17, 10, 21, tzinfo=IST)
    old, new = dict(days=[]), dict(days=[dict(date="2026-12-17")])
    assert R.newest(old, new, now) is new and R.newest(new, old, now) is new
    assert R.newest(old, None, now) is old and R.newest(None, None, now) is None
