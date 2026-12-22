"""Weekly Leaders: a paper record of one swing rule, 2,00,000 rupees in 20 equal places, profits reinvested.

After the last close of each week the liquid stocks are ranked by the Leaders score (leaders.py). The 20 strongest that are above their
50-day and 200-day averages, and did not close locked at the upper circuit, fill the free places at the next open.
A stock is sold at the next open once it leaves the top fifth by score. There is no stop and no target.
Market check: while the average liquid stock is below its own 100-day average nothing is bought and everything is sold.
Costs: 0.4% a round trip, half at the buy and half at the sale. Taxes are not included. The rule was fixed on 2018-2022 before later years were opened.
  replay(D)        - every past trade, for Results Lab
  live_update(...) - the same steps on every real scan, state in docs/data/weekly_leaders.json"""
import copy

import numpy as np
import pandas as pd

import agrade_pf as A
import portfolio as P

VER, CAP, SLOTS, COST, TOP = 1, 200000, 20, 0.004, 80.0
UNSEEN = "2023-01-01"                      # the rule was written before results from this day on were looked at


def blank(day):
    return dict(ver=VER, capital=CAP, slots=SLOTS, cost_pct=COST * 100, started=day, last_date=None, positions=[], closed=[], equity=[], log=[], cash=float(CAP))


def picks(D, t, n=SLOTS):
    """The strongest stocks on day t, best first."""
    sc, c = D["score"].iloc[t], D["c"].iloc[t]
    ok = D["elig"].iloc[t] & ~D["jump"].iloc[t] & (D["h"].iloc[t] > D["l"].iloc[t]) & ~D["locked"].iloc[t] & (c > D["ma50"].iloc[t]) & (c > D["ma200"].iloc[t]) & (sc >= TOP)
    return list(sc[ok].sort_values(ascending=False, kind="stable").index[:n])


def leave(st, p, price, why, day):
    pnl = p["qty"] * (price - p["entry"]) - COST / 2 * p["qty"] * (price + p["entry"])
    st["cash"] += p["qty"] * price * (1 - COST / 2)
    st["closed"].append(dict(symbol=p["symbol"], group=p.get("group", ""), entry_date=p["entry_date"], entry=round(p["entry"], 2), qty=p["qty"], exit_date=day, exit=round(float(price), 2), reason=why,
                             pnl=round(float(pnl), 2), pct=round(float(pnl / (p["qty"] * p["entry"]) * 100), 2), days=int((pd.Timestamp(day) - pd.Timestamp(p["entry_date"])).days), ls=p.get("ls")))


def step(st, D, t, gm=None, log=False, size=1.0):
    """Move the record through trading day t: sell and buy at the open, then mark at the close. size: share of the normal place size for new buys, 0 buys nothing."""
    ix, S = D["c"].index, D["c"].columns
    day, on = str(ix[t].date()), bool(D["on"].iloc[t - 1])
    col = D["_col"]
    o, h, l, c, pc, sc = (D["_" + k][t] for k in ("o", "h", "l", "c", "pc", "score"))
    keep = []
    for p in st["positions"]:
        j = col.get(p["symbol"])
        if j is None:
            keep.append(p)
            continue
        traded = np.isfinite(o[j]) and np.isfinite(c[j]) and h[j] >= l[j]
        if traded and (abs(c[j] / p["last"] - 1) > 0.35 or abs(o[j] / p["last"] - 1) > 0.35):
            leave(st, p, p["last"], "data", day)
        elif (p.get("go") or not on) and traded and h[j] > l[j]:
            leave(st, p, o[j], "rank" if on else "market", day)
        else:
            keep.append(p)
            continue
        if log:
            q = st["closed"][-1]
            P._log(st, day, "sell", f"Sold {q['symbol']} at ₹{q['exit']:,.2f}, {'+' if q['pnl'] >= 0 else '-'}₹{abs(q['pnl']):,.0f} after costs: " +
                   dict(rank="it left the top fifth", market="the market check turned off", data="price reset by a split or demerger")[q["reason"]])
    st["positions"] = keep
    if on and size > 0 and ix[t].isocalendar()[:2] != ix[t - 1].isocalendar()[:2]:                         # first session of a new week
        value = st["cash"] + sum(p["qty"] * p["last"] for p in keep)
        held = {p["symbol"] for p in keep}
        for s in picks(D, t - 1):
            if len(st["positions"]) >= SLOTS:
                break
            j = col[s]
            if s in held or not np.isfinite(o[j]) or not h[j] > l[j] or not np.isfinite(c[j]) or abs(o[j] / pc[j] - 1) > 0.35 or abs(c[j] / pc[j] - 1) > 0.35:
                continue
            want = value * size / SLOTS
            money = min(want, st["cash"] / (1 + COST / 2))
            if money < want / 2:
                break
            qty = int(money // o[j])
            if qty < 1:
                continue
            st["cash"] -= qty * o[j] * (1 + COST / 2)
            st["positions"].append(dict(symbol=s, group=(gm or {}).get(s, ""), entry_date=day, entry=float(o[j]), qty=qty, last=float(o[j]), ls=round(float(D["_score"][t - 1][j]), 1)))
            if log:
                P._log(st, day, "buy", f"Bought {s} at open, {qty} shares at ₹{o[j]:,.2f}")
    for p in st["positions"]:
        j = col.get(p["symbol"])
        if j is not None and np.isfinite(c[j]):
            p["last"] = float(c[j])
            p["now"] = None if not np.isfinite(sc[j]) else round(float(sc[j]), 1)
            p["go"] = bool(p.get("go")) or not sc[j] >= TOP
    st["last_date"] = day
    st["equity"].append(dict(d=day, eq=round(st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"]), 0)))


def fast(D):
    if "_o" not in D:
        for k in ("o", "h", "l", "c", "score"):
            D["_" + k] = D[k].values
        D["_pc"] = D["c"].shift(1).values
        D["_col"] = {s: i for i, s in enumerate(D["c"].columns)}
    return D


def summarise(st):
    m = P.metrics(st["closed"], [(e["d"], e["eq"]) for e in st["equity"]])
    now = st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"])
    real = sum(c["pnl"] for c in st["closed"])
    m.update(equity_now=round(now, 0), cash=round(st["cash"], 0), invested=round(sum(p["qty"] * p["entry"] for p in st["positions"]), 0), realized=round(real, 0), unrealized=round(now - CAP - real, 0),
             total_pnl=round(now - CAP, 0), ret_pct=round((now / CAP - 1) * 100, 2), open_n=len(st["positions"]))
    return m


def part(closed, eq, name, note):
    """Results of a stretch of the replay, measured on its own."""
    if len(eq) < 2 or not closed:
        return None
    v = np.array([e["eq"] for e in eq], float)
    yrs = max((pd.Timestamp(eq[-1]["d"]) - pd.Timestamp(eq[0]["d"])).days / 365.25, 0.1)
    w, x = sum(c["pnl"] for c in closed if c["pnl"] > 0), -sum(c["pnl"] for c in closed if c["pnl"] <= 0)
    return dict(name=name, note=note, start=eq[0]["d"], end=eq[-1]["d"], trades=len(closed), win_rate=round(sum(c["pnl"] > 0 for c in closed) / len(closed) * 100, 1), pf=round(w / x, 2) if x else None,
                per_year_pct=round(((v[-1] / v[0]) ** (1 / yrs) - 1) * 100, 1), max_dd_pct=round(float((1 - v / np.maximum.accumulate(v)).max() * 100), 1))


def years(closed, eq, cap=CAP):
    out, before, ends = [], float(cap), {}
    for e in eq:
        ends[e["d"][:4]] = e["eq"]
    for y, e in sorted(ends.items()):
        c = [q["pnl"] for q in closed if q["exit_date"][:4] == y]
        out.append(dict(year=y, trades=len(c), win=round(sum(q > 0 for q in c) / len(c) * 100, 1) if c else 0.0, pnl=round(e - before, 0), ret=round((e / before - 1) * 100, 1)))
        before = e
    return out


def thin(eq):
    k = max(1, len(eq) // 600)
    out = [[e["d"], e["eq"]] for e in eq[::k]]
    return out if out[-1][0] == eq[-1]["d"] else out + [[eq[-1]["d"], eq[-1]["eq"]]]


def replay(D, gm=None):
    fast(D)
    ix = D["c"].index
    first = max(int(np.argmax(D["score"].notna().sum(axis=1).values >= 100)), int(ix.searchsorted(pd.Timestamp("2018-01-01"))), 1) + 1          # the first day the score exists for enough stocks
    st = blank(str(ix[first].date()))
    for t in range(first, len(ix)):
        step(st, D, t, gm)
    if not st["closed"]:
        return None
    C, E = st["closed"], st["equity"]
    m = summarise(st)
    m.update(part(C, E, "All", ""), final_equity=E[-1]["eq"], ret_pct=round((E[-1]["eq"] / CAP - 1) * 100, 1), avg_days=round(float(np.mean([c["days"] for c in C])), 0),
             invested_pct=round(float(D["on"].iloc[first:].mean() * 100), 0))
    old, new = [c for c in C if c["exit_date"] < UNSEEN], [c for c in C if c["exit_date"] >= UNSEEN]
    parts = [part(old, [e for e in E if e["d"] < UNSEEN], "Years used to choose the rule", "flattering"), part(new, [e for e in E if e["d"] >= UNSEEN], "Years not seen before", "the fair test")]
    return dict(ver=VER, slots=SLOTS, cost_pct=COST * 100, summary=m, parts=[p for p in parts if p], by_year=years(C, E), curve=thin(E),
                trades=sorted(C, key=lambda c: c["exit_date"], reverse=True), open=[{k: p.get(k) for k in ("symbol", "group", "entry_date", "entry", "qty", "last")} for p in st["positions"]])


def view(D, t, st, gm):
    """The top 20 as of day t, with what would happen to each."""
    held, on, out = {p["symbol"] for p in st["positions"]}, bool(D["on"].iloc[t]), []
    c, hi = D["c"], D["c"].iloc[max(0, t - 249):t + 1].max()
    for i, s in enumerate(picks(D, t)):
        out.append(dict(rank=i + 1, symbol=s, group=(gm or {}).get(s, ""), score=round(float(D["score"][s].iloc[t]), 1), close=round(float(c[s].iloc[t]), 2), held=s in held,
                        r6=round(float((c[s].iloc[t] / c[s].iloc[t - 126] - 1) * 100), 1) if t >= 126 and np.isfinite(c[s].iloc[t - 126]) else None, high=round(float((c[s].iloc[t] / hi[s] - 1) * 100), 1)))
    return dict(date=str(c.index[t].date()), on=on, vs_avg=round(float(D["gapavg"].iloc[t]), 2), week_done=bool(c.index[t].weekday() == 4), stocks=int(D["score"].iloc[t].notna().sum()), list=out)


def live_update(path, D, frames, fin, now, gm=None):
    """D: panel.build of the scan's bars. fin: the last row of D is a finished day."""
    fast(D)
    ix = D["c"].index
    end = len(ix) - 1 if fin else len(ix) - 2                                                  # the last finished day
    st = P.load(path)
    if not st or st.get("ver") != VER:
        st = blank(str(ix[end].date()))
        st["last_date"] = str(ix[end].date())
        st["equity"] = [dict(d=st["last_date"], eq=float(CAP))]
        P._log(st, st["last_date"], "signal", "Paper record started. The first buys come at the first open of a new week in which the market check is on.")
    arr = P._arrays({p["symbol"]: frames[p["symbol"]] for p in st["positions"] if p["symbol"] in frames}, [p["symbol"] for p in st["positions"] if p["symbol"] in frames]) if st["positions"] else {}
    for p in st["positions"]:
        if p["symbol"] in arr and A.rescale(p, arr[p["symbol"]], st["last_date"]) != 1.0:
            P._log(st, st["last_date"], "skip", f"{p['symbol']}: prices were adjusted for a split or bonus, so the shares were moved with them")
    for t in range(1, end + 1):
        if str(ix[t].date()) > st["last_date"]:
            step(st, D, t, gm, log=True)
    del st["equity"][:-800]
    cur = st
    if end < len(ix) - 1:                                                                      # market hours: show today without writing it into the record
        cur = copy.deepcopy(st)
        step(cur, D, len(ix) - 1, gm)
    today = str(ix[-1].date())
    st["market"] = view(D, end, st, gm)
    st["now"] = dict(date=today, live=cur is not st, positions=cur["positions"], bought=[p["symbol"] for p in cur["positions"] if p["entry_date"] == today],
                     sold=[c for c in cur["closed"] if c["exit_date"] == today], summary=summarise(cur))
    st["summary"] = summarise(st)
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    return st
