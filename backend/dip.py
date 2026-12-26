"""9:30 Leader Dip: a paper record of one intraday rule that can be traded by hand.

The same five stocks as Dawn Auction (a weak market, strong stocks, opened at or under their limit, deepest first), but bought at 9:30 at the market price
and sold at the end of the same day. No target and no stop. 20,000 rupees a stock, 0.2% costs a trade.
  enter, follow    - during the morning, from Angel One quotes, kept inside docs/data/dawn_live.json for the page
  live_update(...) - on every full scan; after the close each trade is settled on real one-minute prices (the 9:30 opening price and the last price of the day),
                     the way the past test was done. State in docs/data/dip.json
The past test is docs/data/dip_replay.json: real one-minute prices, 2018 to December 2026. The 9:30 entry and the day-end exit were picked after seeing those years."""
import circuit
import dawn
import portfolio as P

VER, SLOTS, PER, COST = 1, dawn.SLOTS, dawn.PER, dawn.COST
CAP = SLOTS * PER
BUY = "09:30"
RULE = dict(dawn.RULE, buy=BUY, per=PER, slots=SLOTS, capital=CAP, cost_pct=COST * 100)


def price(t, entry, now, reason):
    net = now / entry - 1 - COST
    t.update(entry=round(float(entry), 2), exit=round(float(now), 2), qty=int(PER // entry), reason=reason, pct=round(net * 100, 2))
    t["pnl"] = round(net * t["qty"] * entry, 2)
    return t


def pick(t):
    """A Dawn Auction trade -> the same stock waiting for 9:30."""
    return dict(symbol=t["symbol"], group=t.get("group", ""), date=t["date"], open=t.get("open", t["entry"]), close0=t["target"], gap=t["gap"], rs=t.get("rs"), entry=None, exit=None, qty=None, reason="wait", pct=None, pnl=None)


def enter(trades, snap):
    """The 9:30 prices. A stock in its lower circuit is not bought. A stock without a quote keeps waiting and is settled from the day's candles after the close."""
    for t in trades:
        q = snap.get(t["symbol"]) or {}
        p = float(q.get("ltp") or 0)
        if t["reason"] == "wait" and p > 0 and circuit.at_floor(q):
            t["reason"] = "locked"
        elif t["reason"] == "wait" and p > 0 and PER // p >= 1:
            price(t, p, p, "open")
    return trades


def follow(trades, snap):
    for t in trades:
        p = float((snap.get(t["symbol"]) or {}).get("ltp") or 0)
        if t["reason"] == "open" and p > 0:
            price(t, t["entry"], p, "open")
    return trades


def from_candles(b):
    """One-minute candles of a day -> (9:30 opening price, last price), or None. b: [[HH:MM, open, high, low, close, ...], ...]"""
    i = next((k for k, x in enumerate(b) if x[0] >= BUY), None)
    if i is None or i >= len(b) - 1 or b[-1][0] < "15:00":
        return None
    return float(b[i][1]), float(b[-1][4])


def angel_minutes():
    """A function (symbol, day) -> one-minute candles from Angel One, read-only. Logs in only when it is first used."""
    import angel_data as A
    import reclaim_data as RD
    box = {}

    def get(sym, day):
        if not box:
            box.update(api=A.login(), uni=RD.load_universe(), pc=RD.Pacer(base=0.4, top=2.0))
        for wait in (0, 2, 6):
            box["pc"].sleep(wait)
            box["pc"].wait()
            try:
                r = box["api"].getCandleData(dict(exchange="NSE", symboltoken=box["uni"][sym], interval="ONE_MINUTE", fromdate=f"{day} 09:15", todate=f"{day} 15:30"))
            except KeyError:
                return []
            except Exception as e:
                print("dip candles:", A.scrub(e))
                box["pc"].slow()
                continue
            if r and r.get("status"):
                return [[str(x[0])[11:16]] + [float(v) for v in x[1:6]] for x in (r.get("data") or []) if str(x[0])[:10] == day]
            box["pc"].slow()
        return []
    return get


def morning(live, day):
    """The trades the morning check saved for that day, or None."""
    if not live or live.get("date") != day or not live.get("dip"):
        return None
    return [dict(t) for t in live["dip"]["trades"]]


def settle(trades, D, t, minutes):
    out = []
    day = str(D["c"].index[t].date())
    for x in trades:
        x = dict(x)
        q = None
        if x.get("reason") == "locked":
            continue
        try:
            q = from_candles(minutes(x["symbol"], day)) if minutes else None
        except Exception as e:
            print("dip candles failed:", type(e).__name__)
        last = D["c"][x["symbol"]].iloc[t] if x["symbol"] in D["c"].columns else None
        if q and PER // q[0] >= 1:
            out.append(dict(price(x, q[0], q[1], "close"), src="candles"))
        elif x.get("entry") and last is not None and last > 0:
            out.append(dict(price(x, x["entry"], float(last), "close"), src="quotes"))
    return out


def live_update(path, D, live, fin, now, gm=None, minutes=None):
    ix = D["c"].index
    end = len(ix) - 1 if fin else len(ix) - 2
    st = P.load(path)
    if not st or st.get("ver") != VER:
        st = dict(ver=VER, rule=RULE, started=str(ix[end].date()), last_date=str(ix[end].date()), closed=[], days=[])
    st["rule"] = RULE
    for t in range(1, end + 1):
        day = str(ix[t].date())
        if day <= st["last_date"]:
            continue
        on = dawn.switch(D, t - 1)
        saved = morning(live, day)
        want = (saved if saved is not None else [pick(x) for x in dawn.trades(D, t, gm)]) if on else []
        C = settle(want, D, t, minutes)
        st["closed"] += C
        st["days"].append(dict(date=day, m5=round(float(D["m5"].iloc[t - 1] * 100), 3), on=on, picked=len(want), trades=len(C), pnl=round(sum(c["pnl"] for c in C), 0)))
        st["last_date"] = day
        st["last"] = dict(date=day, on=on, live=False, trades=C)
    del st["days"][:-120]
    t = len(ix) - 1
    if end == t:
        st["today"] = st.get("last") if (st.get("last") or {}).get("date") == str(ix[t].date()) else dict(date=str(ix[t].date()), on=dawn.switch(D, t - 1), live=False, trades=[])
    else:
        day = str(ix[t].date())
        T = morning(live, day) or []
        follow(T, {x["symbol"]: dict(ltp=D["c"][x["symbol"]].iloc[t]) for x in T if x["symbol"] in D["c"].columns and D["c"][x["symbol"]].iloc[t] > 0})
        st["today"] = dict(date=day, on=dawn.switch(D, t - 1), live=True, trades=T)
    st["curve"] = dawn.curve_of(st["closed"], st["started"])
    st["summary"] = dawn.summary(st["closed"], st["curve"])
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    return st
