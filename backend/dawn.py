"""Dawn Auction: a paper record of one intraday rule.

The evening before: list the leaders (RS 80 or more, above the 200-day average, 20 crore or more traded a day, price 50 or more).
Only when the average liquid stock has fallen 1.62% or more over the last 5 days, leave a buy limit in the opening auction for each,
at the last close less 0.75 times the stock's usual daily range. A stock is bought at the auction price when it opens at or under its limit,
at most 5 a day, the deepest gap first. It is sold when it reaches the last close again, otherwise at the end of the day.
Costs: 0.2% a trade. 20,000 rupees a trade. The rule was fixed on data up to 2022 before later years were opened.
  replay(D)        - every past trade, for Results Lab
  live_update(...) - the same steps on every real scan, state in docs/data/dawn.json
  from_quotes(...) - the day's trades within a minute of the open, from Angel One quotes, for the page only (docs/data/dawn_live.json).
                     The lasting record is still written by live_update after the close."""
import numpy as np
import pandas as pd

import circuit
import portfolio as P
import weekly_pf as W

VER, CUT, DEPTH, SLOTS, PER, COST = 1, -0.01621, 0.75, 5, 20000, 0.002
CAP = SLOTS * PER
RULE = dict(cut_pct=round(CUT * 100, 3), depth=DEPTH, slots=SLOTS, per=PER, capital=CAP, cost_pct=COST * 100, rs=80, min_value_cr=20, min_price=50)


def leaders_on(D, t):
    """Which stocks may be bought on the morning after day t."""
    return D["elig"].iloc[t] & ~D["jump"].iloc[t] & (D["rs"].iloc[t] >= 80) & (D["c"].iloc[t] > D["ma200"].iloc[t]) & (D["val"].iloc[t] >= 20)


def switch(D, t):
    return bool(D["m5"].iloc[t] <= CUT)


def trades(D, t, gm=None, done=True, skip=()):
    """The trades of day t. done False: the day is still running, so a trade that has not reached its target stays open.
    skip: stocks that opened in their lower circuit and were left out in the morning."""
    pc, a, o, h, l, c = D["c"].iloc[t - 1], D["atr"].iloc[t - 1], *(D[k].iloc[t] for k in ("o", "h", "l", "c"))
    gap = (o / pc - 1) / a
    ok = leaders_on(D, t - 1) & (gap <= -DEPTH) & c.notna() & ((h > l) | (not done)) & ((c / pc - 1).abs() <= 0.35)
    out = []
    for s in gap[ok].sort_values(kind="stable").index:
        if len(out) >= SLOTS:
            break
        if s in skip:
            continue
        qty = int(PER // o[s])
        if qty < 1:
            continue
        hit = bool(h[s] >= pc[s])
        x = float(pc[s] if hit else c[s])
        net = x / o[s] - 1 - COST
        out.append(dict(symbol=s, group=(gm or {}).get(s, ""), date=str(D["c"].index[t].date()), limit=round(float(pc[s] * (1 - DEPTH * a[s])), 2), entry=round(float(o[s]), 2), target=round(float(pc[s]), 2),
                        exit=round(x, 2), qty=qty, gap=round(float((o[s] / pc[s] - 1) * 100), 2), reason="target" if hit else "close" if done else "open", pct=round(float(net * 100), 2),
                        pnl=round(float(net * qty * o[s]), 2), rs=int(round(D["rs"][s].iloc[t - 1]))))
    return out


def summary(C, curve):
    m = P.metrics([dict(pnl=c["pnl"], reason=c["reason"], days=0) for c in C], curve) if C else {}
    w, x = sum(c["pct"] for c in C if c["pct"] > 0), -sum(c["pct"] for c in C if c["pct"] <= 0)
    v = np.array([e[1] for e in curve], float) if curve else np.array([CAP], float)
    return dict(trades=len(C), days=len({c["date"] for c in C}), wins=sum(c["pct"] > 0 for c in C), win_rate=round(sum(c["pct"] > 0 for c in C) / len(C) * 100, 1) if C else None, pf=round(w / x, 2) if x else None,
                avg_pct=round((w - x) / len(C), 2) if C else None, avg_win=m.get("avg_win"), avg_loss=m.get("avg_loss"), total_pnl=round(sum(c["pnl"] for c in C), 0), ret_pct=round(sum(c["pnl"] for c in C) / CAP * 100, 1),
                targets=sum(c["reason"] == "target" for c in C), max_dd=round(float((np.maximum.accumulate(v) - v).max()), 0), max_dd_pct=round(float((np.maximum.accumulate(v) - v).max() / CAP * 100), 1))


def curve_of(C, start):
    out, tot = [[start, CAP]], float(CAP)
    for d, g in pd.DataFrame(C).groupby("date").pnl if C else []:
        tot += float(g.sum())
        out.append([d, round(tot, 0)])
    return out


def replay(D, gm=None):
    ix = D["c"].index
    C, on, n = [], 0, 0
    first = max(int(np.argmax(D["rs"].notna().sum(axis=1).values >= 100)), int(ix.searchsorted(pd.Timestamp("2018-01-01"))), 1) + 1
    for t in range(first, len(ix)):
        n += 1
        if switch(D, t - 1):
            on += 1
            C += trades(D, t, gm)
    if not C:
        return None
    s0 = str(ix[first].date())
    by = []
    for y in sorted({c["date"][:4] for c in C} | {str(d.year) for d in ix[first:]}):
        q = [c for c in C if c["date"][:4] == y]
        s = summary(q, curve_of(q, y))
        by.append(dict(year=y, trades=len(q), win=s["win_rate"], pf=s["pf"], avg=s["avg_pct"], pnl=s["total_pnl"]))
    parts = []
    for nm, note, q in (("Years used to choose the rule", "flattering", [c for c in C if c["date"] < W.UNSEEN]), ("Years not seen before", "the fair test", [c for c in C if c["date"] >= W.UNSEEN])):
        if q:
            parts.append(dict(name=nm, note=note, start=q[0]["date"], end=q[-1]["date"], **summary(q, curve_of(q, q[0]["date"]))))
    return dict(ver=VER, rule=RULE, start=s0, end=str(ix[-1].date()), sessions=n, on_days=on, summary=summary(C, curve_of(C, s0)), parts=parts, by_year=by, curve=curve_of(C, s0), trades=C[::-1])


def live_update(path, D, fin, now, gm=None, live=None):
    """live: the morning's file, for the stocks it left out because they opened in their lower circuit."""
    out = lambda day: set((live or {}).get("locked") or []) if (live or {}).get("date") == day else set()
    ix = D["c"].index
    end = len(ix) - 1 if fin else len(ix) - 2
    st = P.load(path)
    if not st or st.get("ver") != VER:
        st = dict(ver=VER, rule=RULE, started=str(ix[end].date()), last_date=str(ix[end].date()), closed=[], days=[])
    for t in range(1, end + 1):
        day = str(ix[t].date())
        if day <= st["last_date"]:
            continue
        on = switch(D, t - 1)
        C = trades(D, t, gm, skip=out(day)) if on else []
        st["closed"] += C
        st["days"].append(dict(date=day, m5=round(float(D["m5"].iloc[t - 1] * 100), 3), on=on, trades=len(C), pnl=round(sum(c["pnl"] for c in C), 0)))
        st["last_date"] = day
    del st["days"][:-120]
    t = len(ix) - 1
    on = switch(D, t - 1)
    st["today"] = dict(date=str(ix[t].date()), on=on, m5=round(float(D["m5"].iloc[t - 1] * 100), 3), live=end < t, trades=trades(D, t, gm, done=end == t, skip=out(str(ix[t].date()))) if on else [])
    q = leaders_on(D, end)
    c, a = D["c"].iloc[end], D["atr"].iloc[end]
    L = [dict(symbol=s, group=(gm or {}).get(s, ""), close=round(float(c[s]), 2), limit=round(float(c[s] * (1 - DEPTH * a[s])), 2), drop=round(float(DEPTH * a[s] * 100), 1), rs=int(round(D["rs"][s].iloc[end])),
              qty=int(PER // (c[s] * (1 - DEPTH * a[s])))) for s in D["rs"].iloc[end][q].sort_values(ascending=False, kind="stable").index]
    st["next"] = dict(after=str(ix[end].date()), on=switch(D, end), m5=round(float(D["m5"].iloc[end] * 100), 3), list=[x for x in L if x["qty"] > 0])
    st["curve"] = curve_of(st["closed"], st["started"])
    st["summary"] = summary(st["closed"], st["curve"])
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    return st


def from_quotes(nxt, snap, now):
    """The trades of this morning from live quotes. nxt: the list saved the evening before. snap: {symbol: quote} with open, high, ltp and prev."""
    out = dict(date=now.date().isoformat(), generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), on=bool(nxt.get("on")), after=nxt.get("after"), listed=len(nxt.get("list") or []), quoted=0, trades=[], locked=[])
    if not out["on"]:
        return dict(out, status="off")
    got, moved = [], 0
    for x in nxt["list"]:
        q = snap.get(x["symbol"]) or {}
        o, h, ltp, prev = (float(q.get(k) or 0) for k in ("open", "high", "ltp", "prev"))
        if not (o > 0 and h > 0 and ltp > 0 and prev > 0):
            continue
        out["quoted"] += 1
        if abs(prev / x["close"] - 1) > 0.01:                       # the list is out of date, or a split, bonus or large dividend reset the price
            moved += 1
            continue
        if o <= x["limit"] and o / x["close"] > 0.65:
            if circuit.at_floor(q, o):                               # opened in its lower circuit: not bought, the next stock takes the place
                out["locked"].append(x["symbol"])
                continue
            got.append(((o / x["close"] - 1) / (1 - x["limit"] / x["close"]), x, o, h, ltp))
    if out["quoted"] < 0.6 * out["listed"]:
        return dict(out, status="no_data")
    if moved > 0.3 * out["quoted"]:
        return dict(out, status="old_list")
    out["under"] = len(got)
    for _, x, o, h, ltp in sorted(got, key=lambda g: (g[0], g[1]["symbol"])):
        qty = int(PER // o)
        if len(out["trades"]) >= SLOTS or qty < 1:
            continue
        hit = h >= x["close"]
        p = x["close"] if hit else ltp
        net = p / o - 1 - COST
        out["trades"].append(dict(symbol=x["symbol"], group=x.get("group", ""), date=out["date"], limit=x["limit"], entry=round(o, 2), target=x["close"], exit=round(p, 2), qty=qty, gap=round((o / x["close"] - 1) * 100, 2),
                                  reason="target" if hit else "open", pct=round(net * 100, 2), pnl=round(net * qty * o, 2), rs=x.get("rs")))
    return dict(out, status="live")


def expected(nxt, first, last, now):
    """While the auction still takes orders: which stocks would be bought at the prices shown so far. first, last: {symbol: quote} from before and from now.
    Only a stock whose opening price has moved since the first look counts, because the feed can still be showing yesterday's opening price."""
    got, seen = [], 0
    for x in nxt["list"]:
        a, b = first.get(x["symbol"]) or {}, last.get(x["symbol"]) or {}
        o = float(b.get("open") or 0)
        if o <= 0 or o == float(a.get("open") or 0) or not 0.65 < o / x["close"] < 1.35:
            continue
        seen += 1
        depth = (1 - o / x["close"]) / (1 - x["limit"] / x["close"])
        if depth >= 1 and PER // o >= 1 and not (circuit.num(b.get("lc")) > 0 and circuit.at_floor(b, o)):
            got.append(dict(symbol=x["symbol"], group=x.get("group", ""), expect=round(o, 2), limit=x["limit"], target=x["close"], gap=round((o / x["close"] - 1) * 100, 2), depth=round(depth, 2), qty=int(PER // x["limit"])))
    got.sort(key=lambda g: (-g["depth"], g["symbol"]))
    return dict(date=now.date().isoformat(), generated=now.strftime("%d %b %Y, %H:%M IST"), clock=now.strftime("%H:%M:%S"), ts=int(now.timestamp()), on=True, after=nxt.get("after"), status="expected",
                listed=len(nxt["list"]), moving=seen, under=len(got), picks=got[:SLOTS], next_five=got[SLOTS:2 * SLOTS])
