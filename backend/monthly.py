"""Monthly Momentum: the strongest steadily rising stocks, checked once a month and held for months. Paper only, educational use only.

On the last session of a month:
  the list is the 500 stocks with the highest middle traded value of the last 126 sessions (listed for a year or more, funds left out),
  each gets two marks: its rise from 126 to 5 sessions ago over its usual daily move, and its rise from 250 to 21 sessions ago over its usual daily move,
  the two marks are ranked and the ranks are added.
A held stock is sold when it is no longer among the first 60. Free places go to the best stocks that are not held. All at the next open.
The account starts with 1,40,000 rupees, its part of the plan (config/plan.json). Ten equal places, whole shares, 0.4% costs a round trip and the fixed 15.34 rupees for each delivery sale. No stop. Taxes are not included.
A stock whose single share costs more than a place, or that is locked at the upper circuit, is skipped and the next one is taken.

  evening(...)                       called by riders.py after its own work, with the same official NSE files
  python backend/monthly.py replay   every past trade for Results Lab, from NSE's daily files since 2010, stocks that later died included"""
import concurrent.futures as cf
import datetime as dt
import io
import json
import re
import sys
import time
import zipfile

import numpy as np
import pandas as pd

import market_day
import riders as R

OUT, IST = R.OUT, R.IST
VER, CAP, SLOTS, BUFFER, LIST, COST, FEE = 2, 140000, 10, 60, 500, .004, 15.34
START = "2026-12-31"                                                # a new record makes its first choice at the close of this session
RULE = dict(capital=CAP, slots=SLOTS, cost_pct=COST * 100, fee=FEE)
FUND = re.compile(r"BEES|ETF|LIQUID|NIFTY|SENSEX|GILT|GSEC|^GOLD(1|CASE|BETA|AXIS|ADD|360)?$|SILVER|HDFCGOLD|TATAGOLD|SBIGOLD|CASE$")


def bhav(d):
    """One session of the plain daily file, which goes back further than the delivery file and carries the ISIN. None on a holiday."""
    old = d < dt.date(2024, 7, 8)
    b = R.grab(R.A + (f"content/historical/EQUITIES/{d:%Y}/{d:%b}".upper().replace("CONTENT/HISTORICAL", "content/historical") + f"/cm{d:%d%b%Y}".replace(f"{d:%b}", f"{d:%b}".upper()) + "bhav.csv.zip"
                      if old else f"content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"))
    if b is None or b[:2] != b"PK":
        return None
    z = zipfile.ZipFile(io.BytesIO(b))
    x = pd.read_csv(z.open(z.namelist()[0]), skipinitialspace=True)
    x.columns = [c.strip() for c in x.columns]
    N = dict(sym="SYMBOL", ser="SERIES", o="OPEN", h="HIGH", l="LOW", c="CLOSE", qty="TOTTRDQTY", val="TOTTRDVAL", isin="ISIN") if old else \
        dict(sym="TckrSymb", ser="SctySrs", o="OpnPric", h="HghPric", l="LwPric", c="ClsPric", qty="TtlTradgVol", val="TtlTrfVal", isin="ISIN")
    y = pd.DataFrame({k: (x[v] if v in x else "") for k, v in N.items()})
    for k in ("sym", "ser", "isin"):
        y[k] = y[k].astype(str).str.strip()
    y = y[y.ser.isin(R.KEEP)].copy()
    for k in ("o", "h", "l", "c", "qty", "val"):
        y[k] = pd.to_numeric(y[k], errors="coerce")
    y["val"] /= 1e7
    y["dq"], y["d"] = np.nan, pd.Timestamp(d)
    return y


def month_end(ix, t):
    """Is session t the last one of its month? For the newest session the holiday list answers."""
    if t + 1 < len(ix):
        return ix[t + 1].month != ix[t].month
    n = ix[t] + pd.Timedelta(days=1)
    while not market_day.is_open(n):
        n += pd.Timedelta(days=1)
    return n.month != ix[t].month


def ranking(W, t, funds):
    """Column numbers, best first, as they stand at the close of session t."""
    if t < 252:
        return []
    c, r, val = W["cf"].values[t - 252:t + 1], W["r"].values[t - 249:t + 1], np.nan_to_num(W["val"].values[t - 125:t + 1])
    last, cols = 252, W["c"].columns
    ok = (W["c"].values[t] > 0) & (c[0] > 0) & W["eq"].values[t] & ~np.array([s in funds or bool(FUND.search(s)) for s in cols])
    m = np.where(ok, np.median(val, axis=0), 0)
    U = np.argsort(-m, kind="stable")[:LIST]
    U = U[m[U] > .3]
    with np.errstate(all="ignore"):
        a = (c[last - 5, U] / c[last - 126, U] - 1) / np.nanstd(r[-126:, U], axis=0)
        b = (c[last - 21, U] / c[last - 250, U] - 1) / np.nanstd(r[-250:, U], axis=0)
    g = np.isfinite(a) & np.isfinite(b)
    U, a, b = U[g], a[g], b[g]
    s = a.argsort().argsort() + b.argsort().argsort()
    return list(U[np.argsort(-s, kind="stable")])


def blank(day):
    return dict(ver=VER, started=day, last_date=day, cash=float(CAP), positions=[], pending=[], closed=[], equity=[dict(d=day, eq=float(CAP))], picked=None)


def decide(st, W, t, funds, slots=SLOTS, buffer=BUFFER):
    cols, K = W["c"].columns, ranking(W, t, funds)
    if not K:
        return
    pos = {cols[j]: n for n, j in enumerate(K)}
    for p in st["positions"]:
        p["go"] = pos.get(p["symbol"], 9999) >= buffer
    held = {p["symbol"] for p in st["positions"] if not p["go"]}
    free = slots - len(held)
    out = {p["symbol"] for p in st["positions"] if p["go"]}
    L = [cols[j] for j in K[:buffer] if cols[j] not in held and cols[j] not in out]
    st["pending"] = [dict(symbol=s, signal=str(W["c"].index[t].date()), close=round(float(W["raw"].at[W["c"].index[t], s]), 2)) for s in L[:free + 12]] if free > 0 else []
    st["free"], st["picked"] = free, str(W["c"].index[t].date())


def step(st, W, t, funds, slots=SLOTS, buffer=BUFFER, cost=COST):
    """One session: sell and buy at the open what was decided at the last month end, value at the close, decide again on a month end."""
    ix, cols = W["c"].index, W["c"].columns
    day, C, val0 = str(ix[t].date()), cost / 2, R.worth(st)
    at = lambda k, s: float(W[k].at[ix[t], s]) if s in cols else float("nan")
    keep = []
    for p in st["positions"]:
        s, o, r = p["symbol"], at("o", p["symbol"]), at("r", p["symbol"])
        p["gone"] = 0 if o > 0 else p.get("gone", 0) + 1
        if p["gone"] >= 15:
            px, why = p["last"] * .8, "gone"
        elif p.get("go") and o > 0 and not (at("h", s) == at("l", s) and r < -.018):
            px, why = o, "rank"
        else:
            keep.append(p)
            continue
        got, paid = p["qty"] * px * (1 - C), p["qty"] * p["entry"] * (1 + C)
        st["cash"] += got
        st["closed"].append(dict(symbol=s, signal=p["signal"], entry_date=p["entry_date"], entry=p["entry"], qty=p["qty"], exit_date=day, exit=round(px, 2), reason=why, pnl=round(got - paid - FEE, 2),
                                 pct=round((got / paid - 1) * 100, 2), days=p["days"] + 1))
    st["positions"] = keep
    for q in st["pending"]:
        s = q["symbol"]
        o, money = at("o", s), min(val0 / slots, st["cash"] / (1 + C))
        if len(st["positions"]) >= slots or money < val0 / slots / 2:
            break
        raw = float(W["rawo"].at[ix[t], s]) if o > 0 else 0
        if not o > 0 or money < raw or (at("h", s) == at("l", s) and at("r", s) > .018) or any(p["symbol"] == s for p in st["positions"]):
            continue
        k = int(money // raw)
        st["cash"] -= k * raw * (1 + C) + FEE
        st["positions"].append(dict(symbol=s, signal=q["signal"], entry_date=day, entry=round(o, 4), qty=k * raw / o, last=o, days=-1, go=False, basis=str(ix[-1].date())))
    st["pending"] = []
    for p in st["positions"]:
        c = at("cf", p["symbol"])
        p["days"] += 1
        if c > 0:
            p["last"] = round(c, 2)
    if month_end(ix, t):
        decide(st, W, t, funds, slots, buffer)
    st["last_date"] = day
    st["equity"].append(dict(d=day, eq=round(R.worth(st), 0)))


# ---------------------------------------------------------------- live
def fund_names(today):
    for k in range(6):
        x = bhav(today - dt.timedelta(days=k))
        if x is not None:
            return set(x.sym[x["isin"].str.startswith("INF")])
    return set()


def advance(st, W, funds, now):
    ix = W["c"].index
    if not st or st.get("ver") != VER:
        a = pd.Timestamp(START)
        t0 = int(ix.searchsorted(a)) if ix[0] <= a <= ix[-1] else len(ix) - 1
        st = dict(blank(str(ix[t0].date())), first=True)               # first: nothing was chosen yet
        if month_end(ix, t0):
            decide(st, W, t0, funds)
    else:
        R.rescale(st, W)
    if pd.Timestamp(st["last_date"]) < ix[0]:
        raise RuntimeError("the saved record is older than the downloaded files")
    for t in range(ix.searchsorted(pd.Timestamp(st["last_date"]), side="right"), len(ix)):
        step(st, W, t, funds)
    st["equity"] = st["equity"][-1500:]
    v = R.worth(st)
    S = dict(R.stats(st["closed"]), **{k: x for k, x in R.curve(st["equity"], CAP).items() if k in ("ret_pct", "max_dd_pct")})
    S.update(value=round(v, 0), cash=round(st["cash"], 0), total=round(v - CAP, 0), realized=round(sum(c["pnl"] for c in st["closed"]), 0), unrealized=round(sum(p["qty"] * (p["last"] - p["entry"]) for p in st["positions"]), 0))
    n = ix[-1] + pd.Timedelta(days=1)                                 # the next check: the last session of this month, or of the next one when this one is done
    if month_end(ix, len(ix) - 1):
        n = n + pd.offsets.MonthBegin(0) if n.day != 1 else n
    e = n + pd.offsets.MonthEnd(0)
    while not market_day.is_open(e):
        e -= pd.Timedelta(days=1)
    st.update(summary=S, rule=RULE, place=round(v / SLOTS, 0), next_check=str(e.date()), updated=now.strftime("%d %b %Y, %H:%M IST"))
    return st


def evening(W, now, out=OUT):
    path = out / "monthly.json"
    st = advance(R.load(path), W, fund_names(W["c"].index[-1].date()), now)
    path.write_text(json.dumps(st, separators=(",", ":"), default=float))
    print("monthly momentum:", st["last_date"], "value", st["summary"]["value"], "held", len(st["positions"]), "to buy", [p["symbol"] for p in st["pending"][:st.get("free", 0)]], "next check", st["next_check"])


# ---------------------------------------------------------------- replay
def run(W, funds, since, slots=SLOTS, buffer=BUFFER, cost=COST):
    ix = W["c"].index
    t0 = int(ix.searchsorted(pd.Timestamp(since)))
    st, inv = blank(str(ix[t0 - 1].date())), []
    decide(st, W, t0 - 1, funds, slots, buffer)
    for t in range(t0, len(ix)):
        step(st, W, t, funds, slots, buffer, cost)
        inv.append(1 - st["cash"] / R.worth(st))
    return st, inv


def brief(st):
    return dict({k: v for k, v in R.stats(st["closed"]).items() if k in ("trades", "win_rate", "pf_pct", "avg_pct")}, **{k: v for k, v in R.curve(st["equity"]).items() if k in ("per_year_pct", "max_dd_pct")})


def replay(now=None, first=dt.date(2009, 12, 1), since="2011-01-03", split="2019-01-01"):
    now = now or dt.datetime.now(IST)
    last = now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1)
    days = [d.date() for d in pd.bdate_range(first, last)]

    def one(d):
        for n in range(6):                                            # the site refuses for a while when it is asked too fast
            time.sleep(.35 + 25 * n)
            try:
                return bhav(d)
            except RuntimeError as e:
                err = e
        raise err
    with cf.ThreadPoolExecutor(3) as ex:
        got = [x for x in ex.map(one, days) if x is not None]
    x = pd.concat(got, ignore_index=True)
    funds = set(x.sym[x["isin"].str.startswith("INF")])
    print("files", x.d.nunique(), "of", len(days), "weekdays, stocks", x.sym.nunique(), "funds", len(funds), flush=True)
    acts, a = [], days[0]
    while a <= last:
        acts += R.api("corporates-corporateActions?index=equities", "corporate-filings-actions", a, min(a + dt.timedelta(days=29), last))
        a += dt.timedelta(days=30)
        time.sleep(.3)
    ren = R.renames((R.grab(R.A + "content/equities/symbolchange.csv") or b"").decode("latin1"))
    print("corporate actions", len(acts), "renames", len(ren), flush=True)
    W = R.table(x.drop(columns="isin"), acts, ren)
    funds |= {ren.get(s, s) for s in funds}
    st, inv = run(W, funds, since)
    C, E = st["closed"], st["equity"]
    v = pd.Series([e["eq"] for e in E], pd.to_datetime([e["d"] for e in E]))
    mo = v.resample("ME").last()
    mo = ((mo / mo.shift(1, fill_value=CAP) - 1) * 100)[lambda s: s.index >= pd.Timestamp(since)]
    top, wait, hi = v.cummax(), 0, v.index[0]
    for d, p, q in zip(v.index, v, top):
        hi = d if p >= q else hi
        wait = max(wait, (d - hi).days)
    S = dict(R.stats(C), **R.curve(E), final=E[-1]["eq"], months=len(mo), months_up=int((mo > 0).sum()), best_month=round(float(mo.max()), 1), worst_month=round(float(mo.min()), 1), longest_wait_months=round(wait / 30.4, 1),
             invested_pct=round(float(np.mean(inv)) * 100), best=max(c["pct"] for c in C), worst=min(c["pct"] for c in C))
    ye, y0, years, ix = v.groupby(v.index.year).last(), CAP, [], W["c"].index
    for y in ye.index[ye.index >= int(since[:4])]:
        c = [q for q in C if q["entry_date"][:4] == str(y)]
        years.append(dict(year=str(y), ret=round((ye[y] / y0 - 1) * 100, 1), end=float(ye[y]), avg_stock=round(float(((1 + W["mkt"][ix.year == y]).prod() - 1) * 100), 1), **{k: R.stats(c)[k] for k in ("trades", "win_rate", "pf_pct", "avg_pct")}))
        y0 = ye[y]
    parts = []
    for name, f in (("2011 to 2018", lambda d: d < split), ("2019 onwards", lambda d: d >= split)):
        parts.append(dict(name=name, note="", **R.stats([q for q in C if f(q["entry_date"])]), **R.curve([q for q in E if f(q["d"])])))
    checks = [dict(name=n, **brief(run(W, funds, since, **k)[0])) for n, k in (("This account: 10 stocks", {}), ("Double costs", dict(cost=.008)), ("10 stocks, sold as soon as they leave the first 10", dict(buffer=10)),
                                                                               ("20 stocks", dict(slots=20)), ("30 stocks", dict(slots=30)))]
    res = dict(ver=VER, rule=RULE, summary=S, by_year=years, parts=parts, checks=checks, dead=int(sum(1 for c in C if c["reason"] == "gone")), sessions=len(ix), stocks=int(len(W["c"].columns)), generated=now.strftime("%d %b %Y, %H:%M IST"),
               curve=[[e["d"], e["eq"]] for e in E[::8]] + ([[E[-1]["d"], E[-1]["eq"]]] if (len(E) - 1) % 8 else []),
               trades=[{k: (round(z, 2) if isinstance(z, float) else z) for k, z in c.items()} for c in sorted(C, key=lambda c: c["exit_date"], reverse=True)],
               open=[dict(symbol=p["symbol"], entry_date=p["entry_date"], entry=round(p["entry"], 2), last=p["last"], pct=round((p["last"] / p["entry"] - 1) * 100, 1), go=p["go"]) for p in st["positions"]])
    (OUT / "monthly_replay.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print(json.dumps(dict(summary=S, parts=parts, checks=checks, years=[(y["year"], y["ret"], y["avg_stock"]) for y in years]), indent=1, default=float))
    if not R.load(OUT / "monthly.json"):                              # the live record starts empty at the last session
        (OUT / "monthly.json").write_text(json.dumps(advance(None, W, funds, now), separators=(",", ":"), default=float))
    return res


if __name__ == "__main__":
    if sys.argv[1:] == ["replay"]:
        replay()
    else:
        print("use: python backend/monthly.py replay (the evening step runs from riders.py)")
