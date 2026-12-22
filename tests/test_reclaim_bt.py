import datetime as dt
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import reclaim_bt as B
import reclaim_data as D
import pytest
import reclaim as R


@pytest.fixture(autouse=True)
def entry_filters_off(monkeypatch):
    """The fixtures trade near 100 rupees, so the entry filters are switched off unless a test sets them."""
    for k, v in dict(min_entry=0.0, up_min=-99.0, up_max=99.0, vol_max=99.0).items():
        monkeypatch.setitem(R.P, k, v)


BASE = [(100, 101, 99.5, 100.5, 10000), (100.4, 100.9, 100.1, 100.7, 3000), (100.7, 100.95, 100.4, 100.8, 3000),
        (100.8, 101.0, 100.5, 100.9, 3000), (100.9, 102.6, 100.8, 102.5, 8000), (102.6, 107.0, 102.5, 105.5, 3000)]


def day_rows(d, mult):
    rows, m = [], 9 * 60 + 15
    for (o, h, l, c, v) in BASE + [(105.5, 105.6, 99.0, 99.2, 3000)] * 70:
        rows.append([f"{d}T{m // 60:02d}:{m % 60:02d}:00+05:30", o, h, l, c, v * mult])
        m += 5
    return rows


class FakeApi:
    def __init__(self, mult, bad=()):
        self.mult, self.bad, self.calls, self.closed = mult, set(bad), 0, False

    def getCandleData(self, p):
        self.calls += 1
        if p["symboltoken"] in self.bad:
            raise RuntimeError("Access denied because of exceeding access rate")
        a, b = p["fromdate"][:10], p["todate"][:10]
        d = dt.date.fromisoformat(a)
        rows = []
        while d.isoformat() <= b:
            if d.weekday() < 5:
                rows += day_rows(d.isoformat(), self.mult[p["symboltoken"]])
            d += dt.timedelta(days=1)
        return dict(status=True, data=rows)

    def terminateSession(self, *a):
        pass


def setup(tmp_path, monkeypatch, **env):
    monkeypatch.setattr(B, "OUT", tmp_path)
    monkeypatch.delenv("RECLAIM_LIMIT", raising=False)
    monkeypatch.delenv("RECLAIM_RESTART", raising=False)
    monkeypatch.setenv("RECLAIM_PAUSE", "0.0")
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_universe_filter():
    rows = [dict(exch_seg="NSE", symbol="TCS-EQ", token="11536", name="TCS"), dict(exch_seg="NSE", symbol="GOLDBEES-EQ", token="1", name="NIPPON GOLD BEES"),
            dict(exch_seg="NSE", symbol="TCS-BE", token="2", name="TCS"), dict(exch_seg="BSE", symbol="X-EQ", token="3", name="X"),
            dict(exch_seg="NSE", symbol="NIFTYIETF-EQ", token="4", name="NIFTY ETF"), dict(exch_seg="NSE", symbol="INFY-EQ", token="1594", name="INFOSYS")]
    assert D.build_universe(rows) == {"TCS": "11536", "INFY": "1594"}


def test_windows_cover_the_whole_range_without_gaps():
    st = B.new_state(dt.date(2026, 12, 18))
    w = B.windows(st)
    assert len(w) == 3
    assert w[0][0].startswith("2026-05-") and w[-1][1].startswith("2026-12-18")
    for (a, b), (c, d) in zip(w, w[1:]):
        assert dt.date.fromisoformat(c[:10]) - dt.date.fromisoformat(b[:10]) == dt.timedelta(days=1)
        assert (dt.date.fromisoformat(b[:10]) - dt.date.fromisoformat(a[:10])).days < 100


def test_full_run_resumes_and_finishes(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch, RECLAIM_CHUNK="2")
    uni = {"AAA": "1", "BBB": "2", "CCC": "3", "DDD": "4"}
    api = FakeApi({"1": 5000, "2": 5000, "3": 0.1, "4": 5000})
    codes = []
    while True:
        c = B.run(api_factory=lambda: api, universe=uni, sleep=lambda x: None, today=dt.date(2026, 12, 18))
        codes.append(c)
        if c != 0:
            break
    assert codes == [0, 3]
    st = json.loads((tmp_path / "reclaim_state.json").read_text())
    assert sorted(st["done"]) == ["AAA", "BBB", "CCC", "DDD"] and st["complete"] is True
    bt = json.loads((tmp_path / "reclaim_bt.json").read_text())
    tr = json.loads((tmp_path / "reclaim_trades.json").read_text())["trades"]
    assert bt["all"]["n"] == len(tr) > 100
    assert {t[0] for t in tr} == {"AAA", "BBB", "DDD"}   # CCC is too thin for the liquidity floor
    assert all(t[8] == "target" for t in tr)
    liq = json.loads((tmp_path / "reclaim_liq.json").read_text())
    assert liq["CCC"] < 1 < liq["AAA"]
    # nothing left: a further run changes nothing and says finished
    assert B.run(api_factory=lambda: api, universe=uni, sleep=lambda x: None, today=dt.date(2026, 12, 18)) == 3


def test_failing_stock_is_retried_then_dropped(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    uni = {"AAA": "1", "BBB": "2"}
    api = FakeApi({"1": 5000, "2": 5000}, bad={"2"})
    for _ in range(B.MAX_FAILS):
        B.run(api_factory=lambda: api, universe=uni, sleep=lambda x: None, today=dt.date(2026, 12, 18))
    st = json.loads((tmp_path / "reclaim_state.json").read_text())
    assert st["done"] == ["AAA"] and st["nodata"] == ["BBB"] and st["fails"]["BBB"] == B.MAX_FAILS


def test_pacer_slows_and_recovers():
    p = D.Pacer(base=0.4, sleep=lambda x: None)
    for _ in range(3):
        p.slow()
    assert p.pause > 1.0
    for _ in range(300):
        p.ok()
    assert abs(p.pause - 0.4) < 1e-9


def test_secrets_missing_returns_error(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    for k in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET"):
        monkeypatch.delenv(k, raising=False)
    assert B.run(universe={"AAA": "1"}) == 1


def test_a_fixed_list_is_never_touched(tmp_path, monkeypatch):
    setup(tmp_path, monkeypatch)
    st = B.new_state(dt.date(2026, 12, 18))
    st.update(fixed=True, note="chosen", complete=True)
    (tmp_path / "reclaim_state.json").write_text(json.dumps(st))
    (tmp_path / "reclaim_trades.json").write_text('{"trades":[]}')
    api = FakeApi({"1": 5000})
    assert B.run(api_factory=lambda: api, universe={"AAA": "1"}, sleep=lambda x: None, today=dt.date(2026, 12, 18)) == 3
    assert api.calls == 0 and not (tmp_path / "reclaim_bt.json").exists()
