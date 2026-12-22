import datetime as dt
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import reclaim_data as D
import reclaim_live as L

import pytest
import reclaim as R


@pytest.fixture(autouse=True)
def entry_filters_off(monkeypatch):
    """The fixtures trade near 100 rupees, so the entry filters are switched off unless a test sets them."""
    for k, v in dict(min_entry=0.0, up_min=-99.0, up_max=99.0, vol_max=99.0).items():
        monkeypatch.setitem(R.P, k, v)


IST = D.IST
DAY = "2026-12-18"
BASE = [(100, 101, 99.5, 100.5, 10000), (100.4, 100.9, 100.1, 100.7, 3000), (100.7, 100.95, 100.4, 100.8, 3000),
        (100.8, 101.0, 100.5, 100.9, 3000), (100.9, 102.6, 100.8, 102.5, 8000)]
AFTER = [(102.6, 103.0, 102.4, 102.8, 3000), (102.8, 107.0, 102.6, 106.8, 3000)] + [(106.8, 107, 106.5, 106.8, 2000)] * 80


def rows(extra, day=DAY, scale=1.0, price=1.0):
    out, m = [], 9 * 60 + 15
    for (o, h, l, c, v) in BASE + extra:
        out.append((f"{day} {m // 60:02d}:{m % 60:02d}", o * price, h * price, l * price, c * price, v * 100 * scale))
        m += 5
    return out


def at(h, m, s=30):
    return dt.datetime(2026, 12, 18, h, m, s, tzinfo=IST)


class FakeApi:
    """Quotes and candles as of self.now. AAA breaks out, BBB sits just under its 9:15 high, CCC is a quiet stock under the price floor."""

    def __init__(self):
        self.now = at(9, 20)
        self.data = {"1": rows(AFTER), "2": rows([(100.9, 100.9, 100.6, 100.8, 3000)] * 90), "3": rows(AFTER, price=0.2)}
        self.mdcalls = 0

    def _upto(self, tok, to=None):
        to = to or self.now
        return [b for b in self.data[tok] if L.bar_start(b[0]) <= to]

    def getMarketData(self, mode, ex):
        self.mdcalls += 1
        fetched = []
        for tok in ex["NSE"]:
            bs = self._upto(tok)
            fetched.append(dict(symbolToken=tok, ltp=bs[-1][4], open=bs[0][1], high=max(b[2] for b in bs), low=min(b[3] for b in bs), close=99.0,
                                tradeVolume=sum(b[5] for b in bs), exchFeedTime=self.now.strftime("%d-%b-%Y %H:%M:%S")))
        return dict(status=True, data=dict(fetched=fetched, unfetched=[]))

    def getCandleData(self, p):
        to = dt.datetime.strptime(p["todate"], "%Y-%m-%d %H:%M").replace(tzinfo=IST)
        return dict(status=True, data=[[b[0].replace(" ", "T") + ":00+05:30", *b[1:]] for b in self._upto(p["symboltoken"], to)])


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "OUT", tmp_path)
    toks = {"AAA": "1", "BBB": "2", "CCC": "3"}
    return toks


def run_cycle(api, toks, st, ledger, now):
    api.now = now
    return L.cycle(api, toks, st, ledger, {}, {"AAA": "Banks"}, now, D.Pacer(base=0, sleep=lambda x: None), D.Pacer(base=0, sleep=lambda x: None), sleep=lambda x: None)


def test_full_morning(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    api, st, ledger = FakeApi(), L.new_state(DAY), []
    assert run_cycle(api, toks, st, ledger, at(9, 20, 20)) == "ok"
    assert st["fh"]["AAA"] == 101 and st["fh"]["BBB"] == 101
    assert ledger == []
    assert run_cycle(api, toks, st, ledger, at(9, 30, 20)) == "ok"
    assert ledger == []
    live = json.loads((tmp_path / "reclaim_live.json").read_text())
    assert live["status"] == "scanning" and live["quotes"] == 3
    assert [w["s"] for w in live["watching"]] == ["AAA", "BBB"]   # closest to the 9:15 high first; CCC is under the price floor
    # 09:35 candle is the trigger; at 9:41 it has finished and the 9:40 candle (entry) exists
    assert run_cycle(api, toks, st, ledger, at(9, 41, 20)) == "ok"
    assert [e["s"] for e in ledger] == ["AAA"]
    e = ledger[0]
    assert e["sig_t"] == "09:35" and e["entry"] == 102.6 and e["stop"] == 100.8 and e["st"] == "open" and e["prov"] is False
    assert "AAA" in st["consumed"] and "CCC" not in [x["s"] for x in ledger]
    # next cycle the target has been reached
    run_cycle(api, toks, st, ledger, at(9, 46, 20))
    assert ledger[0]["st"] == "open"            # the candle that reaches the target is still forming
    run_cycle(api, toks, st, ledger, at(9, 51, 20))
    assert ledger[0]["st"] == "target" and ledger[0]["done"] and ledger[0]["r"] > 1.9
    # no duplicate entry on later cycles
    run_cycle(api, toks, st, ledger, at(9, 56, 20))
    assert len(ledger) == 1
    live = json.loads((tmp_path / "reclaim_live.json").read_text())
    assert live["today"][0]["grp"] == "Banks" and live["stats"]["n"] == 1


def test_late_start_still_finds_the_signal_and_uses_next_open(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    api, st, ledger = FakeApi(), L.new_state(DAY), []
    assert run_cycle(api, toks, st, ledger, at(9, 41, 20)) == "ok"      # first cycle of the run is already after the trigger
    assert st["fh"] == {}                                              # no 9:15 high on record, so fallback candidates
    assert [e["s"] for e in ledger] == ["AAA"]


def test_signal_on_latest_candle_gets_a_provisional_entry(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    api, st, ledger = FakeApi(), L.new_state(DAY), []
    run_cycle(api, toks, st, ledger, at(9, 20, 20))
    # at 9:40:05 the 9:35 candle has just finished; the API has not produced the 9:40 candle yet
    orig = api.getCandleData

    def no_forming(p):
        r = orig(p)
        r["data"] = [x for x in r["data"] if not x[0].endswith("09:40:00+05:30")]
        return r
    api.getCandleData = no_forming
    run_cycle(api, toks, st, ledger, at(9, 40, 5))
    e = ledger[0]
    assert e["prov"] is True and e["st"] == "open" and e["entry"] > 100
    api.getCandleData = orig
    run_cycle(api, toks, st, ledger, at(9, 46, 20))
    assert ledger[0]["prov"] is False and ledger[0]["entry"] == 102.6


def test_closed_market_is_detected(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    api = FakeApi()
    orig = api.getMarketData

    def old(mode, ex):
        r = orig(mode, ex)
        for x in r["data"]["fetched"]:
            x["exchFeedTime"] = "17-Dec-2026 15:30:00"
        return r
    api.getMarketData = old
    ledger = []
    assert run_cycle(api, toks, L.new_state(DAY), ledger, at(9, 25)) == "closed"
    assert json.loads((tmp_path / "reclaim_live.json").read_text())["status"] == "closed"


def test_too_few_quotes_is_an_error(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    api = FakeApi()
    api.getMarketData = lambda mode, ex: dict(status=True, data=dict(fetched=[]))
    try:
        run_cycle(api, toks, L.new_state(DAY), [], at(9, 25))
        assert False
    except RuntimeError as e:
        assert "quotes" in str(e)


def test_track_settles_open_entries_at_the_end_of_day(tmp_path, monkeypatch):
    toks = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(D, "load_universe", lambda **k: toks)
    api = FakeApi()
    api.data["1"] = rows([(102.6, 103.0, 102.4, 102.8, 3000)] * 90)   # never reaches the target
    e = dict(id="AAA-" + DAY, s="AAA", d=DAY, sig_t="09:35", seen="09:41", entry=102.6, stop=100.8, target=106.2, risk_pct=1.75, vol_x=2.7, st="open",
             exit=None, exit_t=None, r=None, prov=False, done=False)
    (tmp_path / "reclaim_ledger.json").write_text(json.dumps([e]))
    api.now = at(15, 45)
    assert L.track(api_factory=lambda: api, sleep=lambda x: None, clock=lambda: at(15, 45)) == 0
    led = json.loads((tmp_path / "reclaim_ledger.json").read_text())
    assert led[0]["st"] == "eod" and led[0]["done"] and led[0]["exit_t"] == "15:05"
    # mid-day: still open, marked to the last close
    (tmp_path / "reclaim_ledger.json").write_text(json.dumps([dict(e)]))
    L.track(api_factory=lambda: api, sleep=lambda x: None, clock=lambda: at(11, 0))
    led = json.loads((tmp_path / "reclaim_ledger.json").read_text())
    assert led[0]["st"] == "open" and not led[0]["done"] and led[0]["r"] is not None


def test_feed_date_parsing():
    snap = {"A": dict(t="18-Dec-2026 09:41:00"), "B": dict(t="18-Dec-2026 09:41:02"), "C": dict(t="17-Dec-2026 15:30:00"), "D": dict(t=None)}
    assert L.feed_date(snap) == dt.date(2026, 12, 18)
    assert L.feed_date({"A": dict(t="garbage")}) is None


def test_a_trigger_outside_the_entry_filters_is_not_saved(tmp_path, monkeypatch):
    # AAA triggers at 9:35 with an entry of 102.6, 3.6% above the previous close of 99
    for up_max, want in ((3.0, 0), (4.0, 1)):
        toks = setup(tmp_path, monkeypatch)
        monkeypatch.setitem(R.P, "up_max", up_max)
        api, st, ledger = FakeApi(), L.new_state(DAY), []
        for h, m in ((9, 20), (9, 25), (9, 30), (9, 35), (9, 40), (9, 45)):
            assert run_cycle(api, toks, st, ledger, at(h, m)) == "ok"
        assert len(ledger) == want and "AAA" in st["consumed"]


def test_low_priced_stocks_are_not_followed(tmp_path, monkeypatch):
    monkeypatch.setitem(R.P, "min_entry", 500.0)
    snap = {"LOW": dict(ltp=480.0, high=481.0, vol=1e5), "OK": dict(ltp=510.0, high=511.0, vol=1e5)}
    st = L.new_state(DAY)
    st["fh"] = {"LOW": 470.0, "OK": 500.0}
    assert L.pick_candidates(snap, st, {})[0] == ["OK"]
