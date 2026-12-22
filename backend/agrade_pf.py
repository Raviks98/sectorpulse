"""Paper portfolio for the Daily A-Grade rule: 2,00,000 rupees in 20 equal places, profits reinvested.

Every evening the A-Grade setups (Daily only) fill any free place, the strongest stocks first (Leaders score, see leaders.py).
A signal seen after the close is bought at the NEXT day's open with 1/20 of what the portfolio is worth then, in whole shares.
Each position leaves at its stop, at 2R (measured from the signal day's close, as on the trade cards), or after 60 daily bars.
A signal whose close was locked at the upper circuit is left out, because it could not have been bought.
A split, bonus or demerger is never counted as a gain or loss.
Costs: 0.4% for a round trip, half taken at the buy and half at the sale. Taxes are not included.
  replay(...)      - the same rules over the whole past replay (Results Lab, Portfolio)
  live_update(...) - the same rules on every real scan, state kept in docs/data/portfolio.json
The portfolio before it (10 places of 20,000, no costs) is kept in docs/data/portfolio_v1.json."""
import json

import numpy as np
import pandas as pd

import leaders
import portfolio as P

VER, CAP, SLOTS, COST, RR, MAXB = 2, 200000, 20, 0.004, 2.0, 60


def locked(c, h, prev):
    """The day closed at its high, right at a 5, 10 or 20% price band."""
    if not (prev and prev > 0 and np.isfinite(prev) and np.isfinite(c)):
        return False
    ch = (c / prev - 1) * 100
    return bool(c >= h * 0.9995 and any(b - 0.35 <= ch <= b + 0.06 for b in (5, 10, 20)))


def buy(sig, o, day, value, cash):
    """A pending signal -> a position at the open, or None when the setup is broken, out of reach or too dear for one place."""
    if o is None or not np.isfinite(o) or o <= sig["stop"] or o >= sig["target"]:
        return None
    qty = int(min(value / SLOTS, cash / (1 + COST / 2)) // o)
    if qty < 1:
        return None
    return dict(symbol=sig["symbol"], group=sig.get("group", ""), tf="1d", signal=sig["signal"], entry_date=day, entry=float(o), qty=qty, stop=float(sig["stop"]),
                target=float(sig["target"]), max=MAXB, bars=0, last=float(o), rs=sig.get("rs"), risk=sig.get("risk"), ls=sig.get("ls"))


def reset(a, k):
    """A price jump of more than 35% in a day is a split, bonus or demerger the feed has not adjusted for, not a real move."""
    if k < 1 or not a[4][k - 1] > 0:
        return False
    return bool(abs(a[1][k] / a[4][k - 1] - 1) > 0.35 or abs(a[4][k] / a[4][k - 1] - 1) > 0.35)


def rescale(p, a, day):
    """When the feed rewrites past prices after a split or bonus, move a position or waiting signal to the new prices. Returns the factor."""
    k, old = P._at(a, np.datetime64(day)), p.get("last", p.get("close"))
    if k is None or not old:
        return 1.0
    x = float(a[4][k]) / old
    if abs(x - 1) < 0.1:
        return 1.0
    for q in ("entry", "stop", "target", "last", "close"):
        if p.get(q) is not None:
            p[q] = float(p[q] * x)
    if "qty" in p:
        p["qty"] = p["qty"] / x if abs(p["qty"] / x - round(p["qty"] / x)) > 0.02 else int(round(p["qty"] / x))
    return x


def paid(p):
    return p["qty"] * p["entry"] * (1 + COST / 2)


def close(p, price, reason, day):
    c = P._close(p, price, reason, day)
    c["pnl"] = round(float(p["qty"] * (price - p["entry"]) - COST / 2 * p["qty"] * (price + p["entry"])), 2)
    c["pct"] = round(c["pnl"] / (p["qty"] * p["entry"]) * 100, 2)
    c["ls"] = p.get("ls")
    return c


def order(c):
    """Strongest first; a stock without a score goes last."""
    return (-(c.get("ls") if c.get("ls") is not None else -1), -(c.get("rs") or 0), c["symbol"])


def replay(t, frames, gm=None, score=None):
    """t: the Results Lab trade table. A ready-made yes/no column 'ok' is used when present, otherwise the Daily A-Grade rule is applied."""
    gm = gm or {}
    if t is None or not len(t):
        return None
    d = t[t.tf == "1d"]
    d = d[d.ok] if "ok" in d else d[(d.stance != "Stand Aside") & (((d.risk >= 8) & (d.ext >= 1)) | (d.wick <= P.WICK))]
    arr = P._arrays(frames, sorted(set(d.symbol)))
    d = d[d.symbol.isin(arr)]
    if not len(d):
        return None
    sc = leaders.table(*leaders.wide(frames)) if score is None else score
    cal = np.unique(np.concatenate([a[0] for a in arr.values()]))
    cal = cal[cal >= np.datetime64(d.date.min().date())]
    pos_of = {np.datetime64(x, "D"): i for i, x in enumerate(sc.index.values)}
    col = {s: i for i, s in enumerate(sc.columns)}
    sv = sc.values
    by, n_lock = {}, 0
    for r in d.itertuples():
        day = np.datetime64(r.date.date())
        a = arr[r.symbol]
        k = P._at(a, day)
        if k is None or k < 1:
            continue
        if locked(a[4][k], a[2][k], a[4][k - 1]):
            n_lock += 1
            continue
        cl, stop = float(a[4][k]), float(r.stop)
        i, j = pos_of.get(day), col.get(r.symbol)
        ls = float(sv[i, j]) if i is not None and j is not None and np.isfinite(sv[i, j]) else None
        by.setdefault(day, []).append(dict(symbol=r.symbol, signal=str(day), stop=stop, target=cl + RR * (cl - stop), group=gm.get(r.symbol, "Unclassified"),
                                           rs=None if pd.isna(r.rs) else round(float(r.rs), 0), risk=round(float(r.risk), 1), ls=None if ls is None else round(ls, 1)))
    cash, pos, pend, closed, eq, used, skipped = float(CAP), [], [], [], [], [], 0
    for X in cal:
        value = cash + sum(p["qty"] * p["last"] for p in pos)
        for s in pend:
            a = arr[s["symbol"]]
            k = P._at(a, X)
            p = buy(s, a[1][k], str(X), value, cash) if k is not None and not reset(a, k) else None
            if p:
                cash -= paid(p)
                pos.append(p)
            else:
                skipped += 1
        keep = []
        for p in pos:
            a = arr[p["symbol"]]
            k = P._at(a, X)
            res = None if k is None else (p["last"], "data") if reset(a, k) else P.step(p, a[1][k], a[2][k], a[3][k], a[4][k], entry_day=(p["entry_date"] == str(X)))
            if res:
                c = close(p, res[0], res[1], str(X))
                cash += p["qty"] * res[0] * (1 - COST / 2)
                closed.append(c)
            else:
                if k is not None:
                    p["last"] = float(a[4][k])
                keep.append(p)
        pos = keep
        eq.append((str(X), round(cash + sum(p["qty"] * p["last"] for p in pos), 0)))
        used.append(len(pos))
        held, pick = {p["symbol"] for p in pos}, []
        for c in sorted(by.get(X, []), key=order):
            if c["symbol"] not in held:
                held.add(c["symbol"])
                pick.append(c)
        pend = pick[:max(0, SLOTS - len(pos))]
    if not closed:
        return None
    m = P.metrics(closed, eq)
    v = np.array([e[1] for e in eq], float)
    fall = 1 - v / np.maximum.accumulate(v)                     # reinvested, so the worst fall is judged in percent
    m.update(max_dd_pct=round(float(fall.max() * 100), 1), max_dd=round(float((np.maximum.accumulate(v) - v)[int(fall.argmax())]), 0))
    yrs = max((pd.Timestamp(eq[-1][0]) - pd.Timestamp(closed[0]["entry_date"])).days / 365.25, 0.1)
    m.update(start=min(c["entry_date"] for c in closed), end=eq[-1][0], years=round(yrs, 1), final_equity=eq[-1][1], total_pnl=round(eq[-1][1] - CAP, 0),
             ret_pct=round((eq[-1][1] / CAP - 1) * 100, 1), per_year_pct=round(((eq[-1][1] / CAP) ** (1 / yrs) - 1) * 100, 1), open_at_end=len(pos),
             slots_used=round(float(np.mean(used)), 1), skipped=skipped, locked=n_lock, signals=int(sum(len(x) for x in by.values())))
    ends, by_year, before = {}, [], float(CAP)
    for day, e in eq:
        ends[day[:4]] = e
    for y, e in sorted(ends.items()):
        c = [q["pnl"] for q in closed if q["exit_date"][:4] == y]
        by_year.append(dict(year=y, trades=len(c), win=round(sum(1 for q in c if q > 0) / len(c) * 100, 1) if c else 0.0, pnl=round(e - before, 0), ret=round((e / before - 1) * 100, 1)))
        before = e
    st = max(1, len(eq) // 600)
    curve = [list(e) for e in eq[::st]]
    if curve[-1][0] != eq[-1][0]:
        curve.append(list(eq[-1]))
    closed.sort(key=lambda c: c["exit_date"], reverse=True)
    return dict(ver=VER, slots=SLOTS, cost_pct=COST * 100, summary=m, by_year=by_year, curve=curve, trades=closed,
                open=[{k: p[k] for k in ("symbol", "tf", "entry_date", "entry", "qty", "stop", "target", "last", "group")} for p in pos])


# ---------------------------------------------------------------- live portfolio

def cash_of(st):
    return CAP + sum(c["pnl"] for c in st["closed"]) - sum(paid(p) for p in st["positions"])


def value_of(st):
    return cash_of(st) + sum(p["qty"] * p["last"] for p in st["positions"])


def summarise(st):
    m = P.metrics(st["closed"], [(e["d"], e["eq"]) for e in st["equity"]])
    now, real = value_of(st), m["realized"]
    m.update(invested=round(sum(p["qty"] * p["entry"] for p in st["positions"]), 0), cash=round(cash_of(st), 0), unrealized=round(now - CAP - real, 0), total_pnl=round(now - CAP, 0),
             ret_pct=round((now / CAP - 1) * 100, 2), open_n=len(st["positions"]), pending_n=len(st["pending"]), free=max(0, SLOTS - len(st["positions"]) - len(st["pending"])), equity_now=round(now, 0))
    return m


def start(path, day):
    """The saved state, or a new one. A portfolio kept under older rules is set aside once, untouched, and a new record begins."""
    st = P.load(path)
    if st and st.get("ver") == VER:
        return st
    new = dict(ver=VER, capital=CAP, slots=SLOTS, per=CAP // SLOTS, cost_pct=COST * 100, started=day, last_date=None, positions=[], pending=[], closed=[], equity=[], log=[])
    if st:
        old = path.with_name(path.stem + "_v1.json")
        if not old.exists():
            old.write_text(json.dumps(st, separators=(",", ":"), ensure_ascii=False))
        P._log(new, day, "signal", "New rules from today: 20 places, 0.4% costs, profits reinvested, strongest stocks first. The earlier record is kept in portfolio_v1.json.")
    return new


def live_update(path, setups, frames, stance, fin, now, scores=None):
    """Move the paper portfolio forward by the finished days since the last scan. fin: today's bar is final."""
    arr = P._arrays(frames, list(frames))
    last = max(a[0][-1] for a in arr.values())
    st = start(path, str(last))
    ref = max(arr.values(), key=lambda a: len(a[0]))[0]
    if fin:
        seen = np.datetime64(st["last_date"]) if st["last_date"] else None
        for p in st["positions"] + st["pending"]:
            if p["symbol"] in arr and rescale(p, arr[p["symbol"]], st["last_date"] if "qty" in p else p["signal"]) != 1.0:
                P._log(st, str(last), "skip", f"{p['symbol']}: prices were adjusted for a split or bonus, so the shares, stop and target were moved with them")
        for X in ([d for d in ref if seen < d <= last] if seen is not None else [last]):
            day, value, wait = str(X), value_of(st), []
            for s in st["pending"]:
                a = arr.get(s["symbol"])
                k = P._at(a, X) if a is not None else None
                if k is None:
                    if str(X) <= s["signal"] or (X - np.datetime64(s["signal"])).astype(int) < 7:
                        wait.append(s)
                    continue
                p = buy(s, a[1][k], day, value, cash_of(st)) if not reset(a, k) else None
                if p:
                    st["positions"].append(p)
                    P._log(st, day, "buy", f"Bought {p['symbol']} at open, {p['qty']} shares at ₹{p['entry']:,.2f}")
                else:
                    P._log(st, day, "skip", f"Skipped {s['symbol']}: " + ("the open was at or below the stop" if a[1][k] <= s["stop"] else "its price was reset by a split or demerger" if reset(a, k) else "it opened at or above the target" if a[1][k] >= s["target"] else "one share costs more than one place"))
            st["pending"], keep = wait, []
            for p in st["positions"]:
                a = arr.get(p["symbol"])
                k = P._at(a, X) if a is not None else None
                res = None if k is None else (p["last"], "data") if reset(a, k) else P.step(p, a[1][k], a[2][k], a[3][k], a[4][k], entry_day=(p["entry_date"] == day))
                if res:
                    c = close(p, res[0], res[1], day)
                    st["closed"].append(c)
                    why = {"stop": "stopped out", "target": "hit the 2R target", "time": "time exit", "data": "price reset by a split or demerger, closed at the last good price,"}[res[1]]
                    P._log(st, day, "sell", f"{c['symbol']} {why} at ₹{c['exit']:,.2f}, {'+' if c['pnl'] >= 0 else '-'}₹{abs(c['pnl']):,.0f} after costs")
                else:
                    if k is not None:
                        p["last"] = float(a[4][k])
                    keep.append(p)
            st["positions"], st["last_date"] = keep, day
        held, cand = {p["symbol"] for p in st["positions"]} | {p["symbol"] for p in st["pending"]}, []
        for r in setups.get("1d", {}).get("triggers", []):
            ext = (r["close"] / r["trigger"] - 1) * 100 if r.get("trigger") else None
            if r["symbol"] in held or not P.agrade_daily(stance, r.get("risk"), ext, r.get("wick")):
                continue
            a = arr.get(r["symbol"])
            if a is not None and len(a[0]) > 1 and a[0][-1] == last and locked(a[4][-1], a[2][-1], a[4][-2]):
                P._log(st, str(last), "skip", f"Skipped {r['symbol']}: it closed locked at the upper circuit")
                held.add(r["symbol"])
                continue
            cand.append(dict(symbol=r["symbol"], tf="1d", signal=str(last), stop=float(r["stop"]), target=float(r["close"] + RR * (r["close"] - r["stop"])), group=r.get("group", ""),
                             rs=r.get("rs"), risk=r.get("risk"), close=r.get("close"), pressure=r.get("pressure") or 0, ls=(scores or {}).get(r["symbol"])))
        free = SLOTS - len(st["positions"]) - len(st["pending"])
        for c in sorted(cand, key=order):
            if free <= 0:
                break
            if c["symbol"] in held:
                continue
            held.add(c["symbol"])
            free -= 1
            st["pending"].append(c)
            P._log(st, str(last), "signal", f"A-Grade setup: {c['symbol']} (Daily{'' if c['ls'] is None else ', Leaders score %.0f' % c['ls']}), buy at tomorrow's open")
    # between the open and the evening scan: show where a waiting signal opened, and count it as bought on screen
    st["today"], value = [], value_of(st)
    for s in st["pending"]:
        for k in ("live_open", "live", "live_day"):
            s.pop(k, None)
        a = arr.get(s["symbol"])
        if a is not None and a[0][-1] > np.datetime64(s["signal"]):
            s["live_open"], s["live"], s["live_day"] = float(a[1][-1]), float(a[4][-1]), str(a[0][-1])
            q = buy(s, s["live_open"], s["live_day"], value, cash_of(st))
            if q:
                q["last"], q["prov"] = s["live"], True
                st["today"].append(q)
    for p in st["positions"]:
        a = arr.get(p["symbol"])
        if a is not None:
            p["last"] = float(a[4][-1])
    if fin:
        if st["equity"] and st["equity"][-1]["d"] == str(last):
            st["equity"].pop()
        st["equity"].append(dict(d=str(last), eq=round(float(value_of(st)), 0)))
        del st["equity"][:-800]
    st["per"] = round(value_of(st) / SLOTS)
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    st["summary"] = summarise(st)
    return st
