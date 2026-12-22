"""Live scan of the 9:15 reclaim rules on every NSE stock, and the Live record that follows each signal.
Read-only: Angel One is only asked for prices and candles; nothing is ever ordered. Educational use only.

Modes (python backend/reclaim_live.py <mode>):
  scan   from about 9:18 to 10:40 IST, one cycle every 5 minutes (see cycle()).
  track  update the open Live record entries with the candles so far; after 15:35 settle them for good.
  diag   a short check of the Angel One calls and their speed, saved to docs/data/reclaim_diag.json.

A cycle: (1) one quote per stock, fifty per request, (2) the first quote of the morning gives each stock's 9:15 high,
(3) stocks trading above that high that have not yet had their first close above it get their 5-minute candles and the rules are run,
(4) stocks still just below the high are listed as Watching. Files (docs/data): reclaim_live.json (the page), reclaim_ledger.json (Live record),
reclaim_live_state.json (the scan's memory for the day)."""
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
CAP = 250            # most stocks whose candles are fetched in one cycle
WATCH_BAND = 1.5     # percent below the 9:15 high that counts as Watching
WATCH_MAX = 60
SCAN_END = "10:40"
FIRST_CYCLE = "09:20"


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


def bar_start(t):
    return dt.datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=IST)


def completed(bars, now):
    """Candles that have finished by now (the one still forming is left out)."""
    return [b for b in bars if bar_start(b[0]) + dt.timedelta(minutes=5) <= now]


def feed_date(snap):
    """The calendar date most quotes were last updated on, or None when it cannot be read."""
    days = {}
    for q in snap.values():
        t = q.get("t")
        if not t:
            continue
        for f in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
            try:
                d = dt.datetime.strptime(str(t)[:19], f).date()
                days[d] = days.get(d, 0) + 1
                break
            except ValueError:
                continue
    return max(days, key=days.get) if days else None


def new_state(today):
    return dict(date=today, fh={}, fl={}, prev={}, consumed=[], cycles=0, fetched=0)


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
            if s in cons:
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


def cycle(api, toks, st, ledger, liq, groups, now, pacer_q, pacer_c, sleep=time.sleep):
    today = now.strftime("%Y-%m-%d")
    snap = D.snapshot(api, toks, pacer_q, sleep=sleep)
    if len(snap) < len(toks) * 0.5:
        raise RuntimeError(f"only {len(snap)} of {len(toks)} quotes came back")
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
    cand, watch, ncand = pick_candidates(snap, st, liq)
    fetched, failed, newsig = 0, 0, 0
    have = {e["id"] for e in ledger}
    for s in cand:
        try:
            bars = D.candles5(api, toks[s], today + " 09:15", now.strftime("%Y-%m-%d %H:%M"), pacer_c, sleep=sleep)
        except Exception as ex:
            failed += 1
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
            if R.entry_ok(e["entry"], pc, sig["vol_x"]):
                ledger.append(e)
                newsig += 1
    # follow today's open entries
    for e in [x for x in ledger if x["d"] == today and not x["done"]]:
        try:
            bars = D.candles5(api, toks[e["s"]], today + " 09:15", now.strftime("%Y-%m-%d %H:%M"), pacer_c, sleep=sleep)
            settle(e, bars, now, False)
        except Exception:
            pass
    st["cycles"] += 1
    st["fetched"] += fetched
    write_live(st, ledger, len(snap), dict(status="scanning", universe=len(toks), quotes=len(snap), candidates=ncand, fetched=fetched, failed=failed,
                                          new_signals=newsig, cycles=st["cycles"], watching=watch, consumed=len(st["consumed"]),
                                          note="Quotes for every stock each cycle; 5-minute candles only for stocks trading above their 9:15 high that have not yet had their first close above it and have not already traded outside the 9:15 range."), groups)
    return "ok"


def universe_tokens(liq):
    uni = D.load_universe()
    return {s: t for s, t in uni.items() if not (s in liq and liq[s] < R.P["min_value_cr"])}


def scan(api_factory=None, sleep=time.sleep, clock=now_ist):
    if api_factory is None and not A.enabled():
        print("Angel One secrets are missing")
        return 1
    liq = jload("reclaim_liq.json", {})
    toks = universe_tokens(liq)
    groups = jload("groups_cache.json", {})
    api = (api_factory or A.login)()
    pq, pc = D.Pacer(base=1.1, sleep=sleep), D.Pacer(base=0.4, sleep=sleep)
    now = clock()
    today = now.strftime("%Y-%m-%d")
    st = jload("reclaim_live_state.json", None)
    if not st or st.get("date") != today:
        st = new_state(today)
    ledger = jload("reclaim_ledger.json", [])
    errors = 0
    while True:
        now = clock()
        hm = now.strftime("%H:%M")
        if hm >= SCAN_END:
            break
        if hm < FIRST_CYCLE:
            wait = (now.replace(hour=9, minute=20, second=20, microsecond=0) - now).total_seconds()
            sleep(max(5, min(wait, 600)))
            continue
        try:
            r = cycle(api, toks, st, ledger, liq, groups, now, pq, pc, sleep=sleep)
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
        now = clock()
        nxt = (now.replace(second=20, microsecond=0) + dt.timedelta(minutes=5 - now.minute % 5))
        sleep(max(5, (nxt - now).total_seconds()))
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
        code = {"scan": scan, "track": track, "diag": diag}[mode]()
    except Exception as e:
        print("failed:", A.scrub(e))
        code = 1
    sys.exit(code)
