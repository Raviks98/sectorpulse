import datetime as dt
import sys, pathlib
import numpy as np
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import monthly as M
import riders as R


def world(n=700, k=90, seed=1):
    g = np.random.default_rng(seed)
    d = pd.bdate_range(end="2026-12-24", periods=n)
    drift = np.linspace(-.001, .003, k)
    c = 100 * np.exp(np.cumsum(g.normal(drift, .015, (n, k)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * (1 + g.normal(0, .002, (n, k)))
    rows = []
    for j in range(k):
        rows.append(pd.DataFrame(dict(d=d, sym=f"S{j:02d}", ser="EQ", o=o[:, j], h=np.maximum(o[:, j], c[:, j]) * 1.004, l=np.minimum(o[:, j], c[:, j]) * .996, c=c[:, j], qty=1e5, val=(50. + j) * g.uniform(.9, 1.1, n), dq=5e4)))
    return pd.concat(rows, ignore_index=True)


def test_month_end():
    ix = pd.DatetimeIndex(["2026-12-29", "2026-12-30"])
    assert not M.month_end(ix, 1)
    assert M.month_end(pd.DatetimeIndex(["2026-12-30", "2026-12-31"]), 1)
    assert M.month_end(pd.DatetimeIndex(["2027-01-28", "2027-01-29"]), 1)


def test_run_follows_the_rule_and_does_not_look_ahead():
    x = world()
    W = R.table(x, [], {})
    st, inv = M.run(W, set(), "2025-06-02")
    assert len(st["positions"]) <= 10 and np.mean(inv) > .8
    ix = W["c"].index
    firsts = {str(ix[t + 1].date()) for t in range(len(ix) - 1) if ix[t + 1].month != ix[t].month}
    assert {c["entry_date"] for c in st["closed"]} | {p["entry_date"] for p in st["positions"]} <= firsts
    assert {c["exit_date"] for c in st["closed"]} <= firsts
    late = W["c"].index[-60]                                          # later prices must not change earlier choices
    y = x.copy(); y.loc[y.d > late, ["o", "h", "l", "c"]] *= np.random.default_rng(5).uniform(.8, 1.2, (int((y.d > late).sum()), 1))
    t = int(W["c"].index.get_loc(late))
    assert M.ranking(W, t, set()) == M.ranking(R.table(y, [], {}), t, set())


def test_costs_and_cash_add_up():
    W = R.table(world(), [], {})
    st, _ = M.run(W, set(), "2025-06-02")
    booked = sum(c["pnl"] for c in st["closed"])
    opened = sum(p["qty"] * (p["last"] - p["entry"] * (1 + M.COST / 2)) - M.FEE for p in st["positions"])
    assert abs(R.worth(st) - M.CAP - booked - opened) < 1


def test_live_matches_replay():
    x = world()
    W = R.table(x, [], {})
    ix, now = W["c"].index, dt.datetime(2026, 12, 24, 20, tzinfo=M.IST)
    full = M.blank(str(ix[400].date()))
    for t in range(401, len(ix)):
        M.step(full, W, t, set())
    live = M.blank(str(ix[400].date()))
    for cut in (450, 520, 521, 600, len(ix)):
        live = M.advance(live, R.table(x[x.d <= ix[cut - 1]], [], {}), set(), now)
    assert [p["symbol"] for p in live["positions"]] == [p["symbol"] for p in full["positions"]] and abs(R.worth(live) - R.worth(full)) < 1
    assert live["next_check"] == "2026-12-31"


def test_funds_left_out():
    W = R.table(world(), [], {})
    t = len(W["c"]) - 1
    top = W["c"].columns[M.ranking(W, t, set())[0]]
    assert top not in [W["c"].columns[j] for j in M.ranking(W, t, {top})]


def test_telegram_message_once_a_month(tmp_path):
    import json, notify
    now = dt.datetime(2026, 12, 31, 20, tzinfo=M.IST)
    st = dict(last_date="2026-12-31", picked="2026-12-31", place=8000, free=1, pending=[dict(symbol="AAA", close=400.), dict(symbol="SPARE", close=10.)], positions=[dict(symbol="BBB", go=True, last=90., entry=100.)])
    (tmp_path / "monthly.json").write_text(json.dumps(st))
    items = notify.monthly_items(tmp_path, now, tmp_path / "t.json")
    assert len(items) == 1 and "1 out, 1 in" in items[0][1] and "AAA" in items[0][1] and "BBB" in items[0][1] and "take the next: SPARE" in items[0][1]
    (tmp_path / "t.json").write_text(json.dumps(dict(sent={"monthly:2026-12-31": "2026-12-31"})))
    assert not notify.monthly_items(tmp_path, now, tmp_path / "t.json")
    st["picked"] = "2026-11-30"
    (tmp_path / "monthly.json").write_text(json.dumps(st))
    assert not notify.monthly_items(tmp_path, now, tmp_path / "t.json")


def test_first_buys_on_1_january():
    x = world()
    a = x.copy(); a["d"] = a.d + pd.offsets.BDay(5)                    # ends on 31 December 2026
    W = R.table(a, [], {})
    now = dt.datetime(2026, 12, 31, 20, tzinfo=M.IST)
    st = M.advance(M.blank("2026-12-24"), W, set(), now)
    assert st["last_date"] == "2026-12-31" and st["picked"] == "2026-12-31" and st["free"] == 10 and len(st["pending"]) >= 10 and not st["positions"]
    assert st["next_check"] == "2027-01-29"


def test_a_new_record_starts_at_the_first_check_even_when_the_job_is_late():
    a = world(); a["d"] = a.d + pd.offsets.BDay(8)                     # the files go on to 5 January 2027
    W = R.table(a, [], {})
    st = M.advance(None, W, set(), dt.datetime(2027, 1, 5, 20, tzinfo=M.IST))
    assert st["ver"] == 2 and st["started"] == "2026-12-31" and len(st["positions"]) == 10 and {p["entry_date"] for p in st["positions"]} == {"2027-01-01"} and st["last_date"] == str(W["c"].index[-1].date())


def test_a_stock_dearer_than_one_place_is_passed_over(tmp_path):
    import json, notify
    st = dict(last_date="2026-12-31", picked="2026-12-31", place=14000, free=1, pending=[dict(symbol="DEAR", close=20000.), dict(symbol="AAA", close=400.)], positions=[])
    (tmp_path / "monthly.json").write_text(json.dumps(st))
    m = notify.monthly_items(tmp_path, dt.datetime(2026, 12, 31, 20, tzinfo=M.IST), tmp_path / "t.json")[0][1]
    assert "AAA  about 35 shares" in m and "DEAR" not in m


def test_the_records_have_the_money_of_the_plan():
    import json, calm
    b = {x["id"]: x for x in json.loads((pathlib.Path(__file__).resolve().parents[1] / "config" / "plan.json").read_text())["b"]}
    # part of Calm Trend's money sits in the Expiry Day pot while it waits
    assert b["pos"]["mom"] == M.CAP and b["pos"]["amt"] - b["pos"]["mom"] <= calm.B.CAP and b["pos"]["places"] == M.SLOTS + calm.B.SLOTS
    import pool
    assert b["intra"]["amt"] == pool.OWN and b["intra"]["lev"] == pool.LEV and b["intra"]["cap"] == pool.CAP and [s for x in b.values() for s in x["s"]] == ["momentum", "calm", "pool", "expiry"]
