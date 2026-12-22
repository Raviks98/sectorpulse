import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import combo as C  # noqa: E402
import panel  # noqa: E402
import weekly_pf as W  # noqa: E402
from test_new_setups import IX, N, NOW, market  # noqa: E402


@pytest.fixture(scope="module")
def fr():
    return market()


def trade(day, sym="DIP1", entry=100.0, exit=104.0):
    return dict(symbol=sym, date=day, entry=entry, exit=exit)


def test_without_same_day_trades_it_is_weekly_leaders(fr):
    D = W.fast(panel.build(fr))
    a, b = C.blank("x", False), W.blank("x")
    for t in range(260, N):
        C.day_step(a, D, t, [])
        W.step(b, D, t)
    assert a["equity"] == b["equity"] and abs(a["cash"] - b["cash"]) < 0.01 and len(a["closed"]) == len(b["closed"]) > 5


def test_same_day_trades_use_only_idle_cash_and_at_most_a_fifth(fr):
    D = W.fast(panel.build(fr))
    st, t = C.blank("x"), 260
    D2 = dict(D, on=D["on"] & False)                                            # market check off: all cash
    T = C.day_step(st, D2, t, [trade("d", s) for s in "ABC"])
    assert [x["qty"] for x in T] == [400, 400, 400]                             # 40,000 each
    assert abs(T[0]["pnl"] - (400 * 4 - 0.002 * 400 * 100)) < 0.01 and abs(st["cash"] - (200000 + 3 * T[0]["pnl"])) < 0.01
    t = next(i for i in range(270, N) if IX[i].isocalendar()[1] != IX[i - 1].isocalendar()[1] and D["on"].iloc[i - 1] and len(W.picks(D, i - 1)) >= 8)
    st = C.blank("x")
    st["cash"] = 200000.0
    T = C.day_step(st, D, t, [trade("d", s, 10.0, 10.0) for s in "ABCDE"])
    spent, idle = sum(x["qty"] * 10 for x in T), st["idle"]
    assert st["positions"] and spent <= idle + 1 and all(x["qty"] * 10 <= 40000 for x in T)
    st["cash"], st["equity"][-1]["eq"] = 50.0, 200000                           # fully invested: no trade
    for p in st["positions"]:
        p["go"] = False
    assert C.day_step(st, dict(D, on=D["on"] | True), t + 1, [trade("d")]) == []


def test_limits_halve_the_size_then_stop_for_good(fr):
    D = W.fast(panel.build(fr))
    t = next(i for i in range(270, N - 9) if IX[i].isocalendar()[1] != IX[i - 1].isocalendar()[1] and D["on"].iloc[i - 1:i + 8].all() and W.picks(D, i - 1))
    full, half = C.blank("x"), C.blank("x")
    for s in (full, half):
        s["cash"] = 165000.0
        s["equity"] = [dict(d="a", eq=165000.0)]
    full["brakes"] = False
    C.day_step(full, D, t, [])
    C.day_step(half, D, t, [])
    assert half["size"] == 0.5 and full["size"] == 1.0
    assert all(p["qty"] * p["entry"] <= 165000 / 40 + 1 for p in half["positions"]) and max(p["qty"] * p["entry"] for p in full["positions"]) > 5000
    half["equity"][-1]["eq"] = 149000
    C.day_step(half, D, t + 1, [trade("d")])
    assert half["halt"] and half["positions"] == [] and {c["reason"] for c in half["closed"]} == {"limit"}
    half["equity"][-1]["eq"] = 190000                                           # recovering does not switch it on again
    for k in range(2, 8):
        C.day_step(half, D, t + k, [trade("d")])
    assert half["positions"] == [] and all(c["kind"] == "wl" for c in half["closed"])


def test_replay_books_add_up(fr):
    D = panel.build(fr)
    dips = [trade(str(IX[i].date()), "Z", 50.0, 51.0 if i % 2 else 49.8) for i in range(280, N, 9)]
    r = C.replay(D, dips)
    S = r["summary"]
    assert {"wl", "dp"} == {x["kind"] for x in r["trades"]} and S["trades"] == len(r["trades"]) and [c["name"] for c in r["compare"]][0].endswith("with the limits")
    assert abs(sum(y["wl"] + y["dp"] for y in r["by_year"]) + S["unrealized"] - (S["final_equity"] - C.CAP)) < 5
    assert r["compare"][0]["final"] == S["final_equity"]
    json.dumps(r)


def test_live_equals_the_replay_and_waits_for_the_same_day_trades(fr, tmp_path):
    f = tmp_path / "c.json"
    done = [trade(str(IX[i].date()), "Z", 50.0, 51.0) for i in (433, 437, 441)]
    for n in range(430, 446):
        x = {s: d.iloc[:n] for s, d in fr.items()}
        D, day = panel.build(x, 420), str(IX[n - 1].date())
        dp = dict(last_date=day, closed=[c for c in done if c["date"] <= day])
        if f.exists():
            before = json.loads(f.read_text())
            mid = C.live_update(f, D, x, False, NOW, None, dict(dp, last_date=before["last_date"], closed=[c for c in done if c["date"] < day]))
            assert mid["cash"] == before["cash"] and mid["closed"] == before["closed"] and mid["now"]["live"] and mid["now"]["date"] == day
            late = C.live_update(f, D, x, True, NOW, None, dict(dp, last_date=before["last_date"]))
            assert late["last_date"] == before["last_date"] and late["closed"] == before["closed"]
        f.write_text(json.dumps(C.live_update(f, D, x, True, NOW, None, dp)))
    st, ref, D = json.loads(f.read_text()), C.blank("x"), W.fast(panel.build(fr))
    B = C.by_day(done)
    for t in range(430, 445):
        C.day_step(ref, D, t, B.get(str(IX[t].date()), []))
    assert abs(st["cash"] - ref["cash"]) < 0.01 and [p["symbol"] for p in st["positions"]] == [p["symbol"] for p in ref["positions"]]
    assert st["kinds"]["dp"]["trades"] == sum(c["kind"] == "dp" for c in ref["closed"]) and st["now"]["plan"]["cap"] == round(st["now"]["plan"]["value"] * 0.2)
