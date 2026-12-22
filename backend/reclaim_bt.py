"""Historic record of the 9:15 reclaim rules: replays the rules on about six months of 5-minute candles for every NSE stock.
Resumable: each run works through the stocks that are not done yet, saves after every chunk and exits with
  0 = more stocks left, 3 = finished, 1 = something went wrong.
Env: RECLAIM_CHUNK (stocks per run, default 150), RECLAIM_LIMIT (smoke test, only the first N stocks), RECLAIM_RESTART=1 (start over).
Output (docs/data): reclaim_trades.json, reclaim_bt.json, reclaim_state.json, reclaim_liq.json. Read-only, educational use only."""
import datetime as dt
import json
import os
import pathlib
import sys
import time

import angel_data as A
import reclaim as R
import reclaim_data as D

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
IST = D.IST
MONTHS_DAYS = 183
WARM_DAYS = 32      # extra days before the start, only used for the liquidity average
BLOCK = 95          # calendar days per candle request (Angel One allows 100 for 5-minute candles)
MAX_FAILS = 3


def jload(name, default):
    try:
        return json.loads((OUT / name).read_text())
    except Exception:
        return default


def jsave(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def new_state(today):
    end = today
    start = today - dt.timedelta(days=MONTHS_DAYS)
    return dict(ver=R.VERSION, start=start.isoformat(), end=end.isoformat(), done=[], fails={}, nodata=[], gaps=0, created=dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST"))


def windows(state):
    """(from, to) strings for every candle request of one stock."""
    a = dt.date.fromisoformat(state["start"]) - dt.timedelta(days=WARM_DAYS)
    b = dt.date.fromisoformat(state["end"])
    out = []
    cur = a
    while cur <= b:
        nxt = min(b, cur + dt.timedelta(days=BLOCK - 1))
        out.append((cur.strftime("%Y-%m-%d 09:15"), nxt.strftime("%Y-%m-%d 15:30")))
        cur = nxt + dt.timedelta(days=1)
    return out


def fetch_stock(api, token, state, pacer, sleep=time.sleep):
    allc = {}
    for frm, to in windows(state):
        for c in D.candles5(api, token, frm, to, pacer, sleep=sleep):
            allc[c[0]] = c
    return [allc[k] for k in sorted(allc)]


def write_outputs(state, packed):
    trades = [R.unpack(a) for a in packed]
    S = R.summarise(trades)
    S.update(ver=R.VERSION, generated=dt.datetime.now(IST).strftime("%d %b %Y, %H:%M IST"), start=state["start"], end=state["end"],
             stocks_total=state.get("total"), stocks_done=len(state["done"]), stocks_nodata=len(state["nodata"]),
             gap_skips=state["gaps"], complete=bool(state.get("complete")), params={k: R.P[k] for k in ("rr", "min_below", "quiet_ratio", "vol_mult", "min_close_pos", "min_body", "min_price", "min_entry", "up_min", "up_max", "vol_max", "min_value_cr", "cost_pct", "hold_low", "hold_high", "first_up")},
             rules=R.RULES, note=state.get("note"))
    jsave("reclaim_bt.json", S)
    jsave("reclaim_trades.json", dict(cols=["s", "d", "sig_t", "entry", "stop", "target", "exit_t", "exit", "how", "r", "risk_pct", "vol_x"], start=state["start"], end=state["end"], trades=packed))
    jsave("reclaim_state.json", state)


def run(api_factory=None, sleep=time.sleep, universe=None, today=None):
    if not all(os.environ.get(k) for k in A.SECRET_KEYS) and api_factory is None:
        print("Angel One secrets are missing")
        return 1
    today = today or dt.datetime.now(IST).date()
    uni = universe or D.load_universe()
    state = jload("reclaim_state.json", None)
    if state is None or state.get("ver") != R.VERSION or os.environ.get("RECLAIM_RESTART") == "1":
        state = new_state(today)
        packed = []
        liq = {}
    else:
        packed = jload("reclaim_trades.json", {}).get("trades", [])
        liq = jload("reclaim_liq.json", {})
    if state.get("fixed"):      # the saved list is a chosen set of trades: never add to it or rebuild it by accident
        print("The saved trade list is fixed. Set RECLAIM_RESTART=1 to replay every stock again.")
        return 3
    syms = sorted(uni)
    limit = int(os.environ.get("RECLAIM_LIMIT") or 0)
    if limit:
        syms = syms[:limit]
    state["total"] = len(syms)
    todo = [s for s in syms if s not in set(state["done"]) and s not in set(state["nodata"])]
    if not todo:
        state["complete"] = True
        write_outputs(state, packed)
        print("Nothing left to do:", len(state["done"]), "stocks done")
        return 3
    chunk = int(os.environ.get("RECLAIM_CHUNK") or 150)
    api = (api_factory or A.login)()
    pacer = D.Pacer(base=float(os.environ.get("RECLAIM_PAUSE") or 0.4), sleep=sleep)
    start = state["start"]
    t0 = time.time()
    n = 0
    for s in todo[:chunk]:
        try:
            cs = fetch_stock(api, uni[s], state, pacer, sleep=sleep)
        except Exception as e:
            state["fails"][s] = state["fails"].get(s, 0) + 1
            print("skipped", s, A.scrub(e))
            if state["fails"][s] >= MAX_FAILS:
                state["nodata"].append(s)
            continue
        if not cs:
            state["nodata"].append(s)
            continue
        ts, gaps, avg = R.trades_for_stock(s, cs, start)
        packed.extend(R.pack(t) for t in ts)
        state["gaps"] += gaps
        liq[s] = round(avg, 2)
        state["done"].append(s)
        n += 1
    left = [s for s in syms if s not in set(state["done"]) and s not in set(state["nodata"])]
    state["complete"] = not left
    write_outputs(state, packed)
    jsave("reclaim_liq.json", liq)
    try:
        api.terminateSession(os.environ.get("ANGEL_CLIENT_CODE"))
    except Exception:
        pass
    print(f"chunk done: {n} stocks in {time.time() - t0:.0f}s, {len(left)} left, {len(packed)} trades, pacer pause {pacer.pause:.2f}s, slowed {pacer.slowed} times")
    return 3 if not left else 0


if __name__ == "__main__":
    try:
        code = run()
    except Exception as e:
        print("failed:", A.scrub(e))
        code = 1
    sys.exit(code)
