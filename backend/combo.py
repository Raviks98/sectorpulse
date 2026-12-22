"""Weekly + Dip: one paper account of 2,00,000 rupees with two jobs.

Weekly Leaders (weekly_pf.py) is the main engine, 20 places. The 9:30 Leader Dip (dip.py) uses only the cash that Weekly Leaders leaves idle that morning:
the idle cash is shared equally between the day's stocks, never more than 20% of the account in one stock and never borrowed.
Costs: 0.4% a round trip for Weekly Leaders, 0.2% for the same-day trades. Taxes are not included. Profits are reinvested.
Brakes: after a close under 1,70,000 new trades are half size until the account is back above it. After a close under 1,50,000 everything is sold at the next open and
the account stops for good.
  replay(D, dips)  - every past trade, for Results Lab. dips: the trades of docs/data/dip_replay.json (real one-minute prices)
  live_update(...) - the same steps on every full scan, state in docs/data/combo.json. dp is the state dip.live_update has just returned."""
import copy
import json

import numpy as np
import pandas as pd

import agrade_pf as A
import dip
import portfolio as P
import weekly_pf as W

VER, CAP, SHARE, HALF, STOP = 1, W.CAP, 0.20, 170000, 150000
RULE = dict(capital=CAP, slots=W.SLOTS, share_pct=SHARE * 100, half=HALF, stop=STOP, cost_weekly=W.COST * 100, cost_dip=dip.COST * 100)


def worth(st):
    return st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"])


def brake(st):
    """1 normal size, 0.5 under the first limit, 0 once the second limit has been touched."""
    if not st.get("brakes", True):
        return 1.0
    v = st["equity"][-1]["eq"] if st["equity"] else CAP
    if v < STOP:
        st["halt"] = True
    return 0.0 if st.get("halt") else 0.5 if v < HALF else 1.0


def room(idle, value, size, n):
    """Rupees for each of n same-day stocks."""
    return min(value * SHARE * size, max(idle, 0) / n / (1 + dip.COST)) if n else 0.0


def sized(x, money):
    """A Leader Dip trade in this account's size, or None when the money does not buy one share."""
    qty = int(money // x["entry"])
    if qty < 1:
        return None
    net = x["exit"] / x["entry"] - 1 - dip.COST
    return dict(symbol=x["symbol"], group=x.get("group", ""), entry_date=x["date"], entry=x["entry"], qty=qty, exit_date=x["date"], exit=x["exit"], reason="dip", kind="dp",
                pnl=round(net * qty * x["entry"], 2), pct=round(net * 100, 2), days=0)


def day_step(st, D, t, dips, gm=None, log=False):
    """One trading day: the weekly part at the open, then the same-day trades on what is left. Returns the same-day trades."""
    before, size, n0 = (st["equity"][-1]["eq"] if st["equity"] else CAP), brake(st), len(st["closed"])
    if size == 0:
        for p in st["positions"]:
            p["go"] = True
    W.step(st, D, t, gm, size=size)
    day = st["last_date"]
    for c in st["closed"][n0:]:
        c["kind"] = "wl"
        if size == 0 and c["reason"] in ("rank", "market"):
            c["reason"] = "limit"
    # money for the day is known before 9:30: last night's value and the cash left after the open
    money = room(st["cash"], before, size, len(dips))
    st["idle"], st["cap"], st["size"] = round(st["cash"], 0), round(before * SHARE * size, 0), size
    T = [x for x in (sized(d, money) for d in dips if d.get("entry") and d.get("exit")) if x]
    st["cash"] += sum(x["pnl"] for x in T)
    st["closed"] += T
    st["equity"][-1]["eq"] = round(worth(st), 0)
    if log:
        why = dict(rank="it left the top fifth", market="the market check turned off", data="price reset by a split or demerger", limit="the account limit was reached", dip="Leader Dip, same day")
        for c in st["closed"][n0:]:
            P._log(st, day, "sell", f"Sold {c['symbol']} at ₹{c['exit']:,.2f}, {'+' if c['pnl'] >= 0 else '-'}₹{abs(c['pnl']):,.0f} after costs: {why[c['reason']]}")
        for p in st["positions"]:
            if p["entry_date"] == day:
                P._log(st, day, "buy", f"Bought {p['symbol']} at open, {p['qty']} shares at ₹{p['entry']:,.2f}")
    return T


def blank(day, brakes=True):
    return dict(W.blank(day), ver=VER, brakes=brakes, halt=False)


def by_day(trades):
    out = {}
    for x in trades:
        out.setdefault(x["date"], []).append(x)
    return out


def past_dips(folder):
    """The tested trades, then the ones the live record has added since."""
    old = json.loads((folder / "dip_replay.json").read_text())
    f = folder / "dip.json"
    new = [c for c in (json.loads(f.read_text()).get("closed", []) if f.exists() else []) if c["date"] > old["end"]]
    return old["trades"] + new


def run_past(D, B, gm, brakes):
    ix = D["c"].index
    first = max(int(np.argmax(D["score"].notna().sum(axis=1).values >= 100)), int(ix.searchsorted(pd.Timestamp("2018-01-01"))), 1) + 1
    st = blank(str(ix[first].date()), brakes)
    size, inv = [], []
    for t in range(first, len(ix)):
        day_step(st, D, t, B.get(str(ix[t].date()), []), gm)
        size.append(st["size"])
        inv.append(1 - st["cash"] / max(worth(st), 1))
    return st, size, inv


def by_kind(C, k):
    c = [x for x in C if x["kind"] == k]
    w, l = sum(x["pnl"] for x in c if x["pnl"] > 0), -sum(x["pnl"] for x in c if x["pnl"] <= 0)
    return dict(trades=len(c), win_rate=round(sum(x["pnl"] > 0 for x in c) / len(c) * 100, 1) if c else None, pf=round(w / l, 2) if l else None, pnl=round(w - l, 0),
                avg_pct=round(float(np.mean([x["pct"] for x in c])), 2) if c else None)


def replay(D, dips, gm=None):
    W.fast(D)
    B = by_day(dips)
    st, size, inv = run_past(D, B, gm, True)
    if not st["closed"]:
        return None
    C, E = st["closed"], st["equity"]
    m = W.summarise(st)
    m.update(W.part(C, E, "All", ""), final_equity=E[-1]["eq"], ret_pct=round((E[-1]["eq"] / CAP - 1) * 100, 1), invested_pct=round(float(np.mean(inv)) * 100, 0),
             half_days=int(sum(s == 0.5 for s in size)), halted=bool(st.get("halt")))
    v = pd.Series([e["eq"] for e in E], pd.to_datetime([e["d"] for e in E]))
    mo = v.resample("ME").last()
    mo = (mo / mo.shift(1, fill_value=CAP) - 1) * 100
    top = v.cummax()
    under, wait = (v < top).values, 0
    k = 0
    for u in under:
        k = k + 1 if u else 0
        wait = max(wait, k)
    m.update(months=len(mo), months_up=int((mo > 0).sum()), best_month=round(float(mo.max()), 1), worst_month=round(float(mo.min()), 1), longest_wait_months=round(wait / 21, 0))
    old = [c for c in C if c["exit_date"] < W.UNSEEN]
    new = [c for c in C if c["exit_date"] >= W.UNSEEN]
    parts = [W.part(old, [e for e in E if e["d"] < W.UNSEEN], "Up to 2022", "years used to choose the Weekly Leaders rule"),
             W.part(new, [e for e in E if e["d"] >= W.UNSEEN], "2023 onwards", "new to Weekly Leaders, but not to the Leader Dip timing")]
    compare = []
    for name, d, b in (("Weekly + Dip, with the limits", B, True), ("Weekly + Dip, without the limits", B, False), ("Weekly Leaders alone", {}, False)):
        s = st if d and b else run_past(D, d, gm, b)[0]
        x = W.part(s["closed"], s["equity"], name, "")
        if x:
            compare.append(dict(x, final=s["equity"][-1]["eq"]))
    edge = float(np.mean([x["exit"] / x["entry"] - 1 - dip.COST for x in dips])) if dips else 0.0
    half = [dict(x, exit=x["exit"] - x["entry"] * edge / 2) for x in dips]
    s = run_past(D, by_day(half), gm, True)[0]
    compare.append(dict(W.part(s["closed"], s["equity"], "If the Dip trades earn only half as much", ""), final=s["equity"][-1]["eq"]))
    yr = W.years(C, E)
    for y in yr:
        y["wl"], y["dp"] = (round(sum(c["pnl"] for c in C if c["kind"] == q and c["exit_date"][:4] == y["year"]), 0) for q in ("wl", "dp"))
        y["end"] = [e["eq"] for e in E if e["d"][:4] == y["year"]][-1]
    return dict(ver=VER, rule=RULE, summary=m, kinds=dict(wl=by_kind(C, "wl"), dp=by_kind(C, "dp")), parts=[p for p in parts if p], compare=compare, by_year=yr, curve=W.thin(E),
                trades=sorted(C, key=lambda c: c["exit_date"], reverse=True))


def plan(st, D, end):
    """What the same-day trades may use at the next session, worked out the evening before."""
    v, s = worth(st), copy.deepcopy(st)
    size, on = brake(s), bool(D["on"].iloc[end])
    out = [p for p in st["positions"] if p.get("go") or not on or size == 0]
    idle = st["cash"] + sum(p["qty"] * p["last"] for p in out) * (1 - W.COST / 2)
    buys = []
    if on and size > 0 and D["c"].index[end].weekday() == 4:
        held = {p["symbol"] for p in st["positions"]}
        buys = [x for x in W.picks(D, end) if x not in held][:max(0, W.SLOTS - len(st["positions"]) + len(out))]
        idle -= len(buys) * min(v * size / W.SLOTS, idle / max(len(buys), 1))
    return dict(value=round(v, 0), idle=round(max(idle, 0), 0), cap=round(v * SHARE * size, 0), size=size, buys=[dict(symbol=x, money=round(v * size / W.SLOTS, 0)) for x in buys])


def live_update(path, D, frames, fin, now, gm=None, dp=None):
    W.fast(D)
    ix = D["c"].index
    end = len(ix) - 1 if fin else len(ix) - 2
    st = P.load(path)
    if not st or st.get("ver") != VER:
        st = blank(str(ix[end].date()))
        st["last_date"] = st["started"]
        st["equity"] = [dict(d=st["started"], eq=float(CAP))]
        P._log(st, st["started"], "signal", "Paper account started with ₹2,00,000.")
    held = [p["symbol"] for p in st["positions"] if p["symbol"] in frames]
    arr = P._arrays({s: frames[s] for s in held}, held) if held else {}
    for p in st["positions"]:
        if p["symbol"] in arr and A.rescale(p, arr[p["symbol"]], st["last_date"]) != 1.0:
            P._log(st, st["last_date"], "skip", f"{p['symbol']}: prices were adjusted for a split or bonus, so the shares were moved with them")
    B, upto = by_day((dp or {}).get("closed", [])), (dp or {}).get("last_date") or ""
    for t in range(1, end + 1):
        day = str(ix[t].date())
        if day > st["last_date"]:
            if day > upto:                                         # the same-day trades of that day are not settled yet: wait for them
                break
            day_step(st, D, t, B.get(day, []), gm, log=True)
    del st["equity"][:-800]
    today, live = str(ix[-1].date()), end < len(ix) - 1
    cur, T = st, [c for c in st["closed"] if c["kind"] == "dp" and c["exit_date"] == today]
    pl = plan(st, D, end)
    if live and st["last_date"] == str(ix[end].date()):            # market hours: show today without writing it into the record
        cur = copy.deepcopy(st)
        day_step(cur, D, len(ix) - 1, [], gm)
        pl.update(idle=cur["idle"], cap=cur["cap"], size=cur["size"], buys=[])
    base = W.summarise(cur)
    st["now"] = dict(date=today if cur is not st else st["last_date"], live=cur is not st, on=bool(D["on"].iloc[end]), positions=cur["positions"],
                     bought=[p["symbol"] for p in cur["positions"] if p["entry_date"] == today], sold=[c for c in cur["closed"] if c["exit_date"] == today and c["kind"] == "wl"],
                     dips=T, plan=pl, summary=base)
    st["rule"], st["summary"] = RULE, W.summarise(st)
    st["kinds"] = dict(wl=by_kind(st["closed"], "wl"), dp=by_kind(st["closed"], "dp"))
    st["halt"] = bool(st["halt"] or (st["brakes"] and st["equity"][-1]["eq"] < STOP))
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    return st
