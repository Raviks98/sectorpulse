"""Live scan of the 9:15 reclaim rules on every NSE stock, and the Live record that follows each signal.
Read-only: Angel One is only asked for prices and candles; nothing is ever ordered. Educational use only.

Modes (python backend/reclaim_live.py <mode>):
  scan   from about 9:18 to 10:40 IST, one cycle every 5 minutes (see cycle()).
  track  update the open Live record entries with the candles so far; after 15:35 settle them for good.
  follow the job after the scan: looks at every open trade each 5 minutes until the close and sends the exit alerts, the 15:00 reminder and the day summary.
  diag   a short check of the Angel One calls and their speed, saved to docs/data/reclaim_diag.json.

A cycle: (1) one quote per stock, fifty per request, (2) the first quote of the morning gives each stock's 9:15 high,
(3) stocks trading above that high that have not yet had their first close above it get their 5-minute candles and the rules are run,
(4) stocks still just below the high are listed as Watching. To keep a cycle inside five minutes, only stocks that can still qualify are asked for
(see can_qualify and mark_dead), no candles are fetched before the first possible trigger, and candle fetching stops after CYCLE_BUDGET seconds.
At 10:15 the same loop also runs the Intraday Reversal check (reversal_check), because it already holds an Angel One login. Files (docs/data): reclaim_live.json (the page), reclaim_ledger.json (Live record),
reclaim_live_state.json (the scan's memory for the day)."""
import datetime as dt
import json
import os
import pathlib
import sys
import time

import angel_data as A
import circuit
import dawn
import dip
import market_day
import notify
import reclaim as R
import reclaim_data as D
import reversal as V

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"
IST = D.IST
CAP = 250            # most stocks whose candles are fetched in one cycle
WATCH_BAND = 1.5     # percent below the 9:15 high that counts as Watching
WATCH_MAX = 60
SCAN_END = "10:40"
FIRST_CYCLE = "09:20"
FIRST_TRIGGER = "09:35"   # the 9:15 candle and at least three quiet ones come first, so no earlier candle can trigger
CYCLE_BUDGET = 150        # seconds; stocks not reached in this time are fetched in the next cycle
LIVE_WAITS = (0, 2, 5)    # short retries: a refused stock is tried again next cycle anyway
FOLLOW_END = "15:36"      # the last look, when the final candles are in
PREOPEN_END = "09:12"
DAWN_AT = (9, 15, 8)       # the opening prices are fixed by now
DIP_AT = (9, 30, 1)        # the 9:30 Leader Dip buys at this price
REVERSAL_AT = (10, 15, 2)
REVERSAL_LATEST = "10:20"   # later than this the Market loop's own check takes over


def jload(name, default):
    try:
        return json.loads((OUT / name).read_text())
    except Exception:
        return default


def jsave(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":"), ensure_ascii=False))


def now_ist():
    return dt.datetime.now(IST)


def tell(now, step=None):
    """Telegram alerts for what the files now hold. Never allowed to disturb the scan."""
    try:
        (step or notify.morning)(OUT, now)
    except Exception as e:
        print("telegram alerts skipped:", type(e).__name__)


def look_reversal(now):
    """Takes the Intraday Reversal file as it is on GitHub, because the Market loop writes its exits (and its entries when the 10:15 check here could not).
    Kept as a separate working file that is never committed. True when today's decision is known."""
    st = V.published()
    today = now.strftime("%Y-%m-%d")
    if st and any(d["date"] == today for d in st.get("days", [])):
        jsave("reversal_now.json", st)
    return any(d["date"] == today for d in (jload("reversal_now.json", None) or jload("reversal.json", {})).get("days", []))


def bar_start(t):
    return dt.datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=IST)


def completed(bars, now):
    """Candles that have finished by now (the one still forming is left out)."""
    return [b for b in bars if bar_start(b[0]) + dt.timedelta(minutes=5) <= now]


def quote_day(t):
    for f in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return dt.datetime.strptime(str(t)[:19], f).date()
        except ValueError:
            continue
    return None


def feed_date(snap):
    """The newest day on which at least one stock in twenty has traded, or None when it cannot be read.
    The time of the last trade counts: on a holiday the feed time still carries today's date (25 Dec 2026)."""
    for key in ("tt", "t"):
        days = [d for d in (quote_day(q[key]) for q in snap.values() if q.get(key)) if d]
        if days:
            return max(d for d in set(days) if days.count(d) >= max(1, len(days) * .05))
    return None


def new_state(today):
    return dict(date=today, fh={}, fl={}, prev={}, consumed=[], cycles=0, fetched=0)


def first_trigger_done(p=R.P):
    """Clock time at which the first candle that can trigger has finished."""
    t = dt.datetime.strptime(FIRST_TRIGGER, "%H:%M") + dt.timedelta(minutes=5)
    return t.strftime("%H:%M")


def can_qualify(s, state, p=R.P):
    """False when a break of the 9:15 high can no longer pass the entry filters: the share is too cheap or its 9:15 high is already too far
    above the previous close. A small margin is left because the entry is the next open and not the high itself."""
    fh, pv = state["fh"].get(s), (state.get("prev") or {}).get(s)
    if not fh:
        return True
    if fh < p["min_entry"] * 0.97:
        return False
    return not (pv and (fh / pv - 1) * 100 >= p["up_max"] + 0.2)


def mark_dead(snap, state, hm, p=R.P):
    """Stocks whose day is over by the quotes alone, without asking for candles: outside the 9:15 range before any candle could trigger,
    or under the 9:15 low while still below the high."""
    cons = set(state["consumed"])
    n = 0
    for s, q in snap.items():
        fh, fl = state["fh"].get(s), (state.get("fl") or {}).get(s)
        if s in cons or not fh:
            continue
        above = p["hold_high"] and q.get("high") and q["high"] > fh * (1 + p["high_tol"] / 100)
        below = p["hold_low"] and fl and q.get("low") and q["low"] < fl * (1 - p["low_tol"] / 100)
        if (hm < FIRST_TRIGGER and (above or below)) or (below and q.get("ltp") and q["ltp"] <= fh):
            state["consumed"].append(s)
            n += 1
    return n


def still_needed(toks, state):
    """The stocks whose quotes the next cycle needs."""
    if not state["fh"]:
        return toks
    cons = set(state["consumed"])
    return {s: t for s, t in toks.items() if s not in cons and can_qualify(s, state)}


def pick_candidates(snap, state, liq, p=R.P):
    """Stocks to fetch candles for, and the Watching list. Both come from the quotes only."""
    cons = set(state["consumed"])
    cand, watch = [], []
    for s, q in snap.items():
        ltp, hi, vol = q.get("ltp"), q.get("high"), q.get("vol") or 0
        if not ltp or not hi or ltp < max(p["min_price"], p["min_entry"] * 0.98):
            continue
        if liq and s in liq and liq[s] < p["min_value_cr"]:
            continue
        fh = state["fh"].get(s)
        turn = ltp * vol
        if fh:
            if s in cons or not can_qualify(s, state, p):
                continue
            if ltp > fh:
                cand.append((turn, s))
            elif ltp >= fh * (1 - WATCH_BAND / 100):
                fl = (state.get("fl") or {}).get(s)
                if p["hold_high"] and hi > fh * (1 + p["high_tol"] / 100):
                    continue    # it already traded above the 9:15 high without a close above it
                if p["hold_low"] and fl and q.get("low") and q["low"] < fl * (1 - p["low_tol"] / 100):
                    continue    # it already traded below the 9:15 low
                pv = (state.get("prev") or {}).get(s)
                if pv and (fh / pv - 1) * 100 >= p["up_max"]:
                    continue    # a break of the 9:15 high would already be too far above the previous close
                watch.append(dict(s=s, fh=fh, ltp=ltp, gap=round((fh - ltp) / fh * 100, 2)))
        elif ltp >= hi * 0.997 and s not in cons:   # no 9:15 high on record (late start): only stocks at their day high
            cand.append((turn, s))
    cand.sort(reverse=True)
    watch.sort(key=lambda w: w["gap"])
    return [s for _, s in cand[:CAP]], watch[:WATCH_MAX], len(cand)


def new_entry(sym, day, sig, bars, snap_q, now, p=R.P):
    """A ledger entry from a fresh trigger. The entry price is the next candle open; when that candle does not exist yet the last quote stands in."""
    i = sig["i"]
    stop = sig["l"]
    if i + 1 < len(bars):
        entry, prov = bars[i + 1][1], False
    else:
        entry, prov = (snap_q or {}).get("ltp") or sig["c"], True
    if entry <= stop:
        return dict(id=f"{sym}-{day}", s=sym, d=day, sig_t=R.hm(sig["t"]), seen=now.strftime("%H:%M"), entry=round(entry, 2), stop=round(stop, 2),
                    target=None, risk_pct=None, vol_x=round(sig["vol_x"], 2), st="gap", exit=None, exit_t=None, r=None, prov=False, done=True)
    risk = entry - stop
    return dict(id=f"{sym}-{day}", s=sym, d=day, sig_t=R.hm(sig["t"]), seen=now.strftime("%H:%M"), entry=round(entry, 2), stop=round(stop, 2),
                target=round(entry + p["rr"] * risk, 2), risk_pct=round(risk / entry * 100, 2), vol_x=round(sig["vol_x"], 2), st="open",
                exit=None, exit_t=None, r=None, prov=prov, done=False)


def settle(e, bars, now, final, p=R.P):
    """Update one ledger entry from the day's candles so far. Candles still forming are ignored unless final."""
    use = bars if final else completed(bars, now)
    idx = [i for i, b in enumerate(use) if R.hm(b[0]) == e["sig_t"]]
    if not idx:
        return e
    i = idx[0]
    if i + 1 >= len(use):
        return e
    if e.get("prov"):  # the entry candle has appeared: use its real open
        e["entry"] = round(use[i + 1][1], 2)
        e["prov"] = False
    sig = dict(i=i, l=e["stop"])
    t = R.simulate(use, sig, p, final=final)
    if t == "gap":
        e.update(st="gap", done=True, target=None, risk_pct=None)
        return e
    if not t:
        return e
    e.update(entry=round(t["entry"], 2), target=round(t["target"], 2), risk_pct=round(t["risk_pct"], 2), exit=round(t["exit"], 2),
             exit_t=R.hm(t["exit_t"]), r=round(t["r"], 3), st=t["how"], done=t["how"] != "open")
    return e


def write_live(st, ledger, snap_n, extra, groups):
    today = st["date"]
    day = [e for e in ledger if e["d"] == today]
    for e in day:
        e["grp"] = groups.get(e["s"])
    fin = [e["r"] for e in ledger if e.get("done") and e.get("r") is not None]
    out = dict(generated=now_ist().strftime("%d %b %Y, %H:%M IST"), date=today, today=day, stats=R.stats(fin), live_days=len({e["d"] for e in ledger if e.get("done")}),
               rules=R.RULES, **extra)
    for w in out.get("watching", []):
        w["grp"] = groups.get(w["s"])
    jsave("reclaim_live.json", out)
    jsave("reclaim_ledger.json", ledger)
    jsave("reclaim_live_state.json", st)


def cycle(api, toks, st, ledger, liq, groups, now, pacer_q, pacer_c, sleep=time.sleep, tick=time.monotonic):
    today = now.strftime("%Y-%m-%d")
    t0 = tick()
    need = still_needed(toks, st)
    snap = D.snapshot(api, need, pacer_q, sleep=sleep)
    if len(snap) < len(need) * 0.5:
        raise RuntimeError(f"only {len(snap)} of {len(need)} quotes came back")
    fd = feed_date(snap)
    if fd and fd.isoformat() != today:
        write_live(st, ledger, len(snap), dict(status="closed", note="No trading today: the quotes are from " + fd.isoformat() + ".", universe=len(toks), quotes=len(snap), watching=[]), groups)
        return "closed"
    if not st["fh"] and now.strftime("%H:%M") <= "09:34":
        st["fh"] = {s: q["high"] for s, q in snap.items() if q.get("high")}
        st["fl"] = {s: q["low"] for s, q in snap.items() if q.get("low")}
    st.setdefault("prev", {})
    for s_, q_ in snap.items():
        if q_.get("prev") and s_ not in st["prev"]:
            st["prev"][s_] = q_["prev"]
    mark_dead(snap, st, now.strftime("%H:%M"))
    cand, watch, ncand = pick_candidates(snap, st, liq)
    if now.strftime("%H:%M") < first_trigger_done():
        cand = []      # no candle that could trigger has finished yet
    fetched, failed, newsig, left, errs = 0, 0, 0, 0, {}
    have = {e["id"] for e in ledger}
    for k, s in enumerate(cand):
        if tick() - t0 > CYCLE_BUDGET:
            left = len(cand) - k
            break
        try:
            bars = D.candles5(api, toks[s], today + " 09:15", now.strftime("%Y-%m-%d %H:%M"), pacer_c, sleep=sleep, waits=LIVE_WAITS)
        except Exception as ex:
            failed += 1
            why = A.scrub(ex)[:60]
            errs[why] = errs.get(why, 0) + 1
            continue
        fetched += 1
        done_bars = completed(bars, now)
        if not done_bars:
            continue
        pc = st["prev"].get(s)
        if R.broke_above(done_bars) or R.day_dead(done_bars, prev_close=pc):
            st["consumed"].append(s)
        sig = R.day_signal(done_bars, prev_close=pc)
        if sig and f"{s}-{today}" not in have:
            e = new_entry(s, today, sig, bars, snap.get(s), now)
            if R.entry_ok(e["entry"], pc, sig["vol_x"]) and not circuit.at_floor(snap.get(s)):
                ledger.append(e)
                newsig += 1
    # follow today's open entries
    for e in [x for x in ledger if x["d"] == today and not x["done"]]:
        try:
            bars = D.candles5(api, toks[e["s"]], today + " 09:15", now.strftime("%Y-%m-%d %H:%M"), pacer_c, sleep=sleep, waits=LIVE_WAITS)
            settle(e, bars, now, False)
        except Exception:
            pass
    st["cycles"] += 1
    st["fetched"] += fetched
    st.setdefault("log", []).append(dict(at=now.strftime("%H:%M:%S"), took=round(tick() - t0), quotes=len(snap), fetched=fetched, failed=failed, left=left, new=newsig, errs=errs))
    write_live(st, ledger, len(snap), dict(status="scanning", universe=len(toks), quotes=len(snap), candidates=ncand, fetched=fetched, failed=failed,
                                          new_signals=newsig, cycles=st["cycles"], watching=watch, consumed=len(st["consumed"]),
                                          note="Quotes for every stock in the first cycle, then only for those that can still qualify; 5-minute candles only for stocks trading above their 9:15 high that have not yet had their first close above it and have not already traded outside the 9:15 range."), groups)
    return "ok"


def universe_tokens(liq):
    uni = D.load_universe()
    return {s: t for s, t in uni.items() if not (s in liq and liq[s] < R.P["min_value_cr"])}


def with_limits(api, uni, snap, syms, sleep=time.sleep):
    """Adds today's lower limit to the quotes of the stocks that are about to be bought. When Angel One does not give it, circuit.py judges from the price."""
    miss = {s: uni[s] for s in syms if s in uni and snap.get(s) and not snap[s].get("lc")}
    try:
        got = D.limits(api, miss, sleep=sleep) if miss else {}
    except Exception as e:
        print("lower limits not read:", A.scrub(e))
        got = {}
    for s, x in got.items():
        snap[s] = dict(snap[s], lc=x.get("lc"), newest=x.get("ltp"))
    return snap


def reversal_check(api, now, sleep=time.sleep, clock=now_ist):
    """The 10:15 Intraday Reversal decision on Angel One prices. Any problem leaves it to the Market loop's own check a few minutes later."""
    prep = V.load_prep(now.date())
    if not prep:
        print("reversal: no prepared stock list, left to the Market loop")
        return False
    uni = D.load_universe()
    toks = {s: uni[s] for s in prep["stocks"] if s in uni}
    snap = D.snapshot(api, toks, D.Pacer(base=1.1, sleep=sleep), sleep=sleep)
    fd = feed_date(snap)
    if fd and fd != now.date():
        return False
    if prep["regime"].get("on"):
        near = sorted((r for r in V.rows_from_quotes(prep, snap) if r["z"] <= V.Z_CUT), key=lambda r: r["z"])[:50]
        with_limits(api, uni, snap, [r["symbol"] for r in near], sleep)
    return V.enter_from_quotes(prep, snap, clock())


def preopen(api, sleep=time.sleep, clock=now_ist):
    """8:58 to 9:12: looks twice a minute at the opening price Angel One shows for each Dawn Auction stock, and publishes who would be bought.
    Every look is also kept in dawn_probe.json, to learn whether the feed really shows the expected price before the auction closes."""
    nxt = jload("dawn.json", {}).get("next") or {}
    now = clock()
    if not nxt.get("on") or not nxt.get("list") or nxt.get("after", "9") >= now.date().isoformat() or now.strftime("%H:%M") >= PREOPEN_END:
        return "not needed"
    uni = D.load_universe()
    toks = {x["symbol"]: uni[x["symbol"]] for x in nxt["list"] if x["symbol"] in uni}
    pq = D.Pacer(base=1.1, sleep=sleep)
    first, log = {}, dict(date=now.date().isoformat(), times=[], open={s: [] for s in toks}, ltp={s: [] for s in toks}, feed=[], moving=[])
    while clock().strftime("%H:%M") < PREOPEN_END:
        began = clock()
        try:
            snap = D.snapshot(api, toks, pq, sleep=sleep)
        except Exception as e:
            print("pre-open look failed:", A.scrub(e))
            snap = {}
        if snap:
            for s, q in snap.items():
                first.setdefault(s, q)
            log["times"].append(clock().strftime("%H:%M:%S"))
            log["feed"].append(str(next(iter(snap.values())).get("t")))
            for s in toks:
                log["open"][s].append((snap.get(s) or {}).get("open"))
                log["ltp"][s].append((snap.get(s) or {}).get("ltp"))
            res = dawn.expected(nxt, first, snap, clock())
            log["moving"].append(res["moving"])
            if began.strftime("%H:%M") >= "09:00":
                jsave("dawn_live.json", res)
                tell(clock())
            jsave("dawn_probe.json", log)
        sleep(max(3, 30 - (clock() - began).total_seconds()))
    return f"{len(log['times'])} looks, {log['moving'][-1] if log['moving'] else 0} stocks with a moving price"


def dawn_check(api, now, sleep=time.sleep):
    """The Dawn Auction trades of this morning from live quotes, saved for the page. All listed stocks are asked first; afterwards only the ones bought."""
    nxt = jload("dawn.json", {}).get("next") or {}
    today = now.date().isoformat()
    if not nxt.get("list") or not nxt.get("after") or nxt["after"] >= today:
        return "no list"
    old = jload("dawn_live.json", {})
    again = old.get("date") == today and old.get("status") == "live"
    if again and not old["trades"]:
        return "nothing bought"
    if not nxt.get("on"):
        if old.get("date") != today:
            jsave("dawn_live.json", dawn.from_quotes(nxt, {}, now))
        return "off"
    uni = D.load_universe()
    want = [t["symbol"] for t in old["trades"]] if again else [x["symbol"] for x in nxt["list"]]
    snap = D.snapshot(api, {s: uni[s] for s in want if s in uni}, D.Pacer(base=1.1, sleep=sleep), sleep=sleep)
    fd = feed_date(snap)
    if fd and fd != now.date():
        return "quotes are from " + fd.isoformat()
    if again:                                                   # who was bought was settled at the open; only the prices move
        for t in old["trades"]:
            q = snap.get(t["symbol"]) or {}
            if t["reason"] == "target" or not q.get("ltp"):
                continue
            hit = (q.get("high") or 0) >= t["target"]
            p = t["target"] if hit else float(q["ltp"])
            net = p / t["entry"] - 1 - dawn.COST
            t.update(exit=round(p, 2), reason="target" if hit else "open", pct=round(net * 100, 2), pnl=round(net * t["qty"] * t["entry"], 2))
        old.update(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()))
        jsave("dawn_live.json", old)
        return "updated"
    low = [x["symbol"] for x in nxt["list"] if 0 < circuit.num((snap.get(x["symbol"]) or {}).get("open")) <= x["limit"]]
    res = dawn.from_quotes(nxt, with_limits(api, uni, snap, low, sleep), now)
    if res["status"] == "live":
        res["dip"] = dict(status="wait", trades=[dip.pick(t) for t in res["trades"]])
    jsave("dawn_live.json", res)
    return f"{res['status']}, {len(res['trades'])} bought"


def dip_check(api, now, sleep=time.sleep):
    """9:30 Leader Dip: buys this morning's Dawn Auction stocks at the 9:30 price on paper, then follows them."""
    live = jload("dawn_live.json", {})
    d = live.get("dip")
    if live.get("date") != now.date().isoformat() or not d or not d["trades"] or now.strftime("%H:%M") < dip.BUY:
        return "nothing to do"
    uni = D.load_universe()
    snap = D.snapshot(api, {t["symbol"]: uni[t["symbol"]] for t in d["trades"] if t["symbol"] in uni}, D.Pacer(base=1.1, sleep=sleep), sleep=sleep)
    if d["status"] == "wait":
        if now.strftime("%H:%M") > "09:33":                      # too late to call it the 9:30 price; settled from the candles after the close
            return "9:30 missed"
        dip.enter(d["trades"], with_limits(api, uni, snap, [t["symbol"] for t in d["trades"]], sleep))
        if any(t["reason"] == "open" for t in d["trades"]) or all(t["reason"] == "locked" for t in d["trades"]):
            d.update(status="live", bought=now.strftime("%H:%M:%S"))
    else:
        dip.follow(d["trades"], snap)
    live.update(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()))
    jsave("dawn_live.json", live)
    return f"{d['status']}, {sum(t['reason'] == 'open' for t in d['trades'])} open"


def scan(api_factory=None, sleep=time.sleep, clock=now_ist):
    if api_factory is None and not A.enabled():
        print("Angel One secrets are missing")
        return 1
    if not market_day.is_open(clock()):
        print("the market is closed today")
        return 0
    liq = jload("reclaim_liq.json", {})
    toks = universe_tokens(liq)
    groups = jload("groups_cache.json", {})
    api = (api_factory or A.login)()
    pq, pc = D.Pacer(base=1.1, sleep=sleep), D.Pacer(base=0.4, top=1.5, sleep=sleep)
    now = clock()
    today = now.strftime("%Y-%m-%d")
    st = jload("reclaim_live_state.json", None)
    if not st or st.get("date") != today:
        st = new_state(today)
    ledger = jload("reclaim_ledger.json", [])
    errors = 0
    rev_at = now.replace(hour=REVERSAL_AT[0], minute=REVERSAL_AT[1], second=REVERSAL_AT[2], microsecond=0)
    rev_done = False
    dawn_at = now.replace(hour=DAWN_AT[0], minute=DAWN_AT[1], second=DAWN_AT[2], microsecond=0)

    def dawn_step():
        try:
            print("dawn auction:", dawn_check(api, clock(), sleep=sleep))
        except Exception as e:
            print("dawn auction check failed:", A.scrub(e))
        tell(clock())

    dip_at = now.replace(hour=DIP_AT[0], minute=DIP_AT[1], second=DIP_AT[2], microsecond=0)
    dip_done = False

    def dip_step():
        try:
            print("leader dip:", dip_check(api, clock(), sleep=sleep))
        except Exception as e:
            print("leader dip check failed:", A.scrub(e))
        tell(clock())

    if clock().strftime("%H:%M") < SCAN_END:
        tell(clock(), notify.started)
    try:
        print("pre-open:", preopen(api, sleep=sleep, clock=clock))
    except Exception as e:
        print("pre-open check failed:", A.scrub(e))
    if clock().strftime("%H:%M") >= FIRST_CYCLE:                # a late start still shows the morning's trades first
        dawn_step()
    while True:
        now = clock()
        if not rev_done and now >= rev_at:
            rev_done = True
            if now.strftime("%H:%M") < REVERSAL_LATEST:
                try:
                    print("reversal check:", reversal_check(api, now, sleep=sleep, clock=clock))
                except Exception as e:
                    print("reversal check failed:", A.scrub(e))
                tell(clock())
                now = clock()
        if not dip_done and now >= dip_at:
            dip_done = True
            dip_step()
            now = clock()
        hm = now.strftime("%H:%M")
        if hm >= SCAN_END:
            break
        if hm < FIRST_CYCLE:
            if now < dawn_at:
                sleep(max(1, (dawn_at - now).total_seconds()))
                continue
            dawn_step()                                         # 9:15:08, then every minute until the first cycle
            now = clock()
            wait = (now.replace(hour=9, minute=20, second=20, microsecond=0) - now).total_seconds()
            sleep(max(5, min(wait, 60)))
            continue
        try:
            r = cycle(api, toks, st, ledger, liq, groups, now, pq, pc, sleep=sleep)
            if r != "closed":
                if rev_done and clock().strftime("%H:%M") >= "10:20":
                    look_reversal(clock())
                tell(clock())
                dawn_step()
                if dip_done:
                    dip_step()
            errors = 0
            if r == "closed":
                print("market closed today")
                return 0
        except Exception as e:
            errors += 1
            print("cycle failed:", A.scrub(e))
            if errors >= 4:
                try:
                    api = (api_factory or A.login)()
                    errors = 0
                except Exception as e2:
                    print("login failed:", A.scrub(e2))
        began, now = now, clock()
        nxt = began.replace(minute=began.minute // 5 * 5, second=20, microsecond=0) + dt.timedelta(minutes=5)
        nxt = max(nxt, now)      # a cycle that overran is followed by the next one straight away
        if not rev_done and now < rev_at < nxt:
            nxt = rev_at
        if not dip_done and now < dip_at < nxt:
            nxt = dip_at
        sleep(max(1 if nxt in (rev_at, dip_at) else 5, (nxt - now).total_seconds()))
    st_live = jload("reclaim_live.json", {})
    st_live.update(status="done", note="The morning scan has finished. Open trades are followed until 15:05.")
    jsave("reclaim_live.json", st_live)
    return 0


def track(api_factory=None, sleep=time.sleep, clock=now_ist):
    if api_factory is None and not A.enabled():
        print("Angel One secrets are missing")
        return 1
    ledger = jload("reclaim_ledger.json", [])
    now = clock()
    today = now.strftime("%Y-%m-%d")
    openx = [e for e in ledger if not e["done"]]
    if not openx:
        print("nothing open")
        return 0
    uni = D.load_universe()
    api = (api_factory or A.login)()
    pc = D.Pacer(base=0.4, sleep=sleep)
    for e in openx:
        final = e["d"] < today or now.strftime("%H:%M") >= "15:35"
        try:
            bars = D.candles5(api, uni[e["s"]], e["d"] + " 09:15", e["d"] + " 15:30", pc, sleep=sleep)
        except Exception as ex:
            print("could not follow", e["s"], A.scrub(ex))
            continue
        settle(e, bars, now, final)
    st = jload("reclaim_live_state.json", new_state(today))
    live = jload("reclaim_live.json", {})
    groups = jload("groups_cache.json", {})
    write_live(st if st.get("date") == today else new_state(today), ledger, live.get("quotes", 0),
               {k: v for k, v in live.items() if k in ("status", "note", "universe", "quotes", "candidates", "fetched", "failed", "new_signals", "cycles", "watching", "consumed")} if live.get("date") == today else dict(status="waiting", watching=[]), groups)
    return 0


def watch_reversal(api, now, sleep=time.sleep):
    """The live price of every open Intraday Reversal stock, for the big-fall warnings."""
    held = [t["symbol"] for t in notify.reversal_today(OUT, now.date().isoformat())[1]]
    if api is None or not held or not "10:15" <= now.strftime("%H:%M") < "15:15":
        return
    try:
        uni = D.load_universe()
        snap = D.snapshot(api, {s: uni[s] for s in held if s in uni}, D.Pacer(base=1.1, sleep=sleep), sleep=sleep)
        fd = feed_date(snap)
        if not fd or fd == now.date():
            tell(now, lambda out, n: notify.falls(out, n, snap))
        print("reversal watch:", len(snap), "of", len(held))
    except Exception as e:
        print("reversal watch failed:", A.scrub(e))


def follow(api_factory=None, sleep=time.sleep, clock=now_ist):
    """From the end of the morning scan to the close: every five minutes it settles what is open and lets the Telegram alerts tell what ended.
    At 15:00 a reminder of what is still open; after the close the last prices and the day's summary."""
    if api_factory is None and not A.enabled():
        print("Angel One secrets are missing")
        return 1
    if not market_day.is_open(clock()):
        print("the market is closed today")
        return 0
    today = clock().strftime("%Y-%m-%d")
    live = jload("dawn_live.json", {})
    ledger = jload("reclaim_ledger.json", [])
    own = bool(live.get("date") == today and live.get("trades")) or any(e["d"] == today for e in ledger)      # trades that this job settles itself
    decided = look_reversal(clock())
    T = notify.day_trades(OUT, clock())
    if T and all(t["done"] for t in T) and notify.summary_key(today, T) in jload("telegram_morning.json", {}).get("sent", {}):
        print("today is already summed up")
        return 0
    api, since, last = None, None, 0
    while True:
        now = clock()
        if not own and not notify.day_trades(OUT, now) and (decided or now.strftime("%H:%M") >= "11:35"):       # the last time the Reversal can still enter is 11:30
            tell(now)
            print("no trades today, nothing to follow")
            return 0
        if (own or notify.reversal_today(OUT, today)[1]) and (api is None or (now - since).total_seconds() > 3600):        # a fresh session every hour, and after a failed login
            try:
                api, since = (api_factory or A.login)(), now
            except Exception as e:
                print("login failed:", A.scrub(e))
        final = now.strftime("%H:%M") >= FOLLOW_END
        if api is not None and own:
            for what, step in (("reclaim", lambda: track(lambda: api, sleep, clock)), ("dawn auction", lambda: dawn_check(api, clock(), sleep)), ("leader dip", lambda: dip_check(api, clock(), sleep))):
                try:
                    print(what + ":", step())
                except Exception as e:
                    print(what, "follow-up failed:", A.scrub(e))
        decided = look_reversal(clock())
        tell(clock())
        if "15:00" <= now.strftime("%H:%M") < "15:20":
            tell(clock(), notify.reminder)
        if "15:10" <= now.strftime("%H:%M") < "15:20":
            tell(clock(), notify.squareoff)
        if final:
            last += 1
            if last >= 3 or all(t["done"] for t in notify.day_trades(OUT, clock())):
                tell(clock(), notify.summary)
                return 0
            sleep(60)
            continue
        now = clock()
        nxt = now.replace(minute=now.minute // 5 * 5, second=20, microsecond=0) + dt.timedelta(minutes=5)      # 20 seconds after a candle is complete
        end = now.replace(hour=int(FOLLOW_END[:2]), minute=int(FOLLOW_END[3:]), second=0, microsecond=0)
        if now < end < nxt:
            nxt = end
        until = now + dt.timedelta(seconds=max(5, (nxt - now).total_seconds()))
        watch_reversal(api, clock(), sleep)
        while (left := (until - clock()).total_seconds()) > 0:                                                 # the reversal stocks are looked at every minute in between
            sleep(min(left, 60))
            if left > 60:
                watch_reversal(api, clock(), sleep)


def diag(api_factory=None, sleep=time.sleep):
    """Checks the calls the scan depends on and how fast Angel One lets us go. Saves numbers only."""
    res = dict(generated=now_ist().strftime("%d %b %Y, %H:%M IST"), ok=False, steps={})
    try:
        t0 = time.time()
        api = (api_factory or A.login)()
        res["steps"]["login_s"] = round(time.time() - t0, 1)
        uni = D.load_universe(refresh=True)
        res["universe"] = len(uni)
        toks = dict(list(uni.items())[:200])
        pq = D.Pacer(base=1.1, sleep=sleep)
        t0 = time.time()
        snap = D.snapshot(api, toks, pq, sleep=sleep)
        res["steps"]["quote_200_stocks_s"] = round(time.time() - t0, 1)
        res["steps"]["quotes_back"] = len(snap)
        res["quote_keys"] = sorted(next(iter(snap.values())).keys()) if snap else []
        fd = feed_date(snap)
        res["feed_date"] = fd.isoformat() if fd else None
        res["sample_quote_time"] = next(iter(snap.values())).get("t") if snap else None
        res["with_volume"] = sum(1 for q in snap.values() if q.get("vol"))
        pc = D.Pacer(base=0.35, sleep=sleep)
        keys = list(toks)[:60]
        to = now_ist()
        frm = to - dt.timedelta(days=7)
        t0, got, bad = time.time(), 0, 0
        for s in keys:
            try:
                b = D.candles5(api, toks[s], frm.strftime("%Y-%m-%d 09:15"), to.strftime("%Y-%m-%d %H:%M"), pc, sleep=sleep)
                got += 1 if b else 0
                if b and "bars_sample" not in res:
                    res["bars_sample"] = [list(x) for x in b[:2]] + [list(b[-1])]
            except Exception as e:
                bad += 1
                res["last_error"] = A.scrub(e)
        res["steps"]["candles_60_stocks_s"] = round(time.time() - t0, 1)
        res["steps"]["candles_with_data"] = got
        res["steps"]["candles_failed"] = bad
        res["steps"]["pause_after_s"] = round(pc.pause, 2)
        res["steps"]["pacer_slowed"] = pc.slowed
        res["ok"] = bool(snap) and got > 0
    except Exception as e:
        res["error"] = A.scrub(e)
    jsave("reclaim_diag.json", res)
    print(json.dumps(res)[:1500])
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "scan"
    try:
        code = {"scan": scan, "track": track, "follow": follow, "diag": diag}[mode]()
    except Exception as e:
        print("failed:", A.scrub(e))
        code = 1
    sys.exit(code)
