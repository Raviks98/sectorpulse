"""Exit Lab: the same three strategies replayed with different ways of booking profit. Changes no rule and no record.

Every variant keeps the normal exit (50-day average, or rank) and only adds an earlier one. Decided at the close, done at the next open.
  python backend/exit_lab.py     downloads NSE files from December 2009 and writes docs/data/exit_lab.json"""
import concurrent.futures as cf
import datetime as dt
import json
import time

import numpy as np
import pandas as pd

import calm
import monthly as M
import riders as R

OUT = R.OUT
# name, kind, gain that switches it on, fall from the highest close
VARIANTS = [("current", None, 0, 0)] + \
    [(f"trail {int(f * 100)}% after +{int(g * 100)}%", "trail", g, f) for g, f in ((0, .15), (0, .20), (0, .25), (.3, .15), (.3, .20), (.5, .20), (.5, .30))] + \
    [(f"under 20-day average after +{int(g * 100)}%", "ma20", g, 0) for g in (.3, .5)] + \
    [(f"target +{int(g * 100)}%", "target", g, 0) for g in (.3, .5, 1.0)] + \
    [(f"sell half at +{int(g * 100)}%", "half", g, 0) for g in (.25, .4, .6)]


def patient(f, *a):
    for n in range(6):                                                # the site refuses for a while when it is asked too fast
        time.sleep(.35 + 25 * n)
        try:
            return f(*a)
        except RuntimeError as e:
            err = e
    raise err


def mto(d):
    """Delivered shares of one session from the MTO file, or None."""
    b = R.grab(R.A + f"archives/equities/mto/MTO_{d:%d%m%Y}.DAT")
    if not b:
        return None
    rows = [p for p in (ln.split(",") for ln in b.decode("latin1").splitlines()) if len(p) >= 7 and p[0] == "20" and p[3].strip() in R.KEEP]
    return pd.DataFrame(dict(d=pd.Timestamp(d), sym=[p[2].strip() for p in rows], ser=[p[3].strip() for p in rows], dq=[float(p[5]) for p in rows])) if rows else None


def delivery(d):
    """The full daily file first (the live job uses it), else the MTO file. None when neither can be had."""
    time.sleep(.35)
    for get in (R.day_file, mto):
        try:
            v = get(d)
        except Exception as e:
            print("delivery", d, get.__name__, e, flush=True)
            continue
        if v is not None:
            return v[["d", "sym", "ser", "dq"]]
    return None


def since_delivery(have, days):
    """First date Riders can start from: every year from there on has delivery for 9 sessions in 10. None if the latest year lacks it."""
    start = None
    for y in sorted({d.year for d in days}, reverse=True):
        got, all_ = sum(d.year == y for d in have), sum(d.year == y for d in days)
        print("delivery", y, got, "of", all_, "sessions", flush=True)
        if got < .9 * all_:
            break
        start = y
    if start is None:
        return None
    first = [d for d in days if d.year >= start]
    return str(max(dt.date(2018, 1, 1), first[min(40, len(first) - 1)]))


def download(last):
    days = [d.date() for d in pd.bdate_range(dt.date(2009, 12, 1), last)]
    with cf.ThreadPoolExecutor(3) as ex:
        got = [v for v in ex.map(delivery, [d for d in days if d.year >= 2017]) if v is not None]
        dv = pd.concat(got, ignore_index=True) if got else pd.DataFrame(columns=["d", "sym", "ser", "dq"])
        print("delivery files:", dv.d.nunique(), flush=True)
        x = pd.concat([v for v in ex.map(lambda d: patient(M.bhav, d), days) if v is not None], ignore_index=True)
        print("price files:", x.d.nunique(), flush=True)
    traded = [d.date() for d in sorted(x.d.unique()) if pd.Timestamp(d).year >= 2017]
    since = since_delivery({pd.Timestamp(d).date() for d in dv.d.unique()}, traded)
    dv["d"] = pd.to_datetime(dv.d)
    x = x.drop(columns="dq").merge(dv.drop_duplicates(["d", "sym", "ser"]), on=["d", "sym", "ser"], how="left")
    x["dq"] = x.dq.astype(float)
    acts, a = [], days[0]
    while a <= last:
        acts += patient(R.api, "corporates-corporateActions?index=equities", "corporate-filings-actions", a, min(a + dt.timedelta(days=29), last))
        a += dt.timedelta(days=30)
    meet, a = [], dt.date(2017, 10, 1)
    while a <= last:
        meet += patient(R.api, "corporate-board-meetings?index=equities", "corporate-filings-board-meetings", a, min(a + dt.timedelta(days=6), last))
        a += dt.timedelta(days=7)
    print("corporate actions", len(acts), "meetings", len(meet), flush=True)
    ren = R.renames((R.grab(R.A + "content/equities/symbolchange.csv") or b"").decode("latin1"))
    funds = set(x.sym[x["isin"].str.startswith("INF")])
    W = R.table(x.drop(columns="isin"), acts, ren)
    return W, funds | {ren.get(s, s) for s in funds}, meet, ren, since


def halve(st, W, t):
    """Sell half of the marked holdings at this session's open."""
    day = str(W["c"].index[t].date())
    for p in st["positions"]:
        if not p.get("half_due"):
            continue
        o = float(W["o"].at[W["c"].index[t], p["symbol"]])
        if not o > 0:
            continue
        q = p["qty"] / 2
        got, paid = q * o * (1 - R.COST / 2), q * p["entry"] * (1 + R.COST / 2)
        st["cash"] += got
        st["closed"].append(dict(symbol=p["symbol"], entry_date=p["entry_date"], entry=p["entry"], qty=q, exit_date=day, exit=o, reason="half", pnl=got - paid - R.FEE, pct=(got / paid - 1) * 100, days=p["days"] + 1))
        p.update(qty=p["qty"] - q, half_due=False, halved=True)


def watch(st, W, t, kind, gain, fall, ma20):
    """After the close: note the highest prices and mark what the variant sells tomorrow."""
    day = W["c"].index[t]
    for p in st["positions"]:
        s = p["symbol"]
        c, h = float(W["cf"].at[day, s]), float(W["h"].at[day, s])
        p["top"] = max(p.get("top", p["entry"]), c)
        p["high"] = max(p.get("high", p["entry"]), h if h > 0 else c)
        on = p["top"] >= p["entry"] * (1 + gain)
        if kind == "trail" and on and c <= p["top"] * (1 - fall):
            p["flag"] = True
        elif kind == "ma20" and on and c < float(ma20.at[day, s]):
            p["flag"] = True
        elif kind == "target" and c >= p["entry"] * (1 + gain):
            p["flag"] = True
        elif kind == "half" and not p.get("halved") and c >= p["entry"] * (1 + gain):
            p["half_due"] = True
        if p.get("flag"):
            p["go"] = True


def merge(closed):
    """One row per bought position, also when it was sold in two parts."""
    T = {}
    for c in closed:
        T.setdefault((c["symbol"], c["entry_date"]), []).append(c)
    out = []
    for L in T.values():
        q = sum(c["qty"] for c in L)
        out.append(dict(L[-1], qty=q, pnl=sum(c["pnl"] for c in L), pct=sum(c["pct"] * c["qty"] for c in L) / q))
    return out


def brief(C, E):
    if not E:
        return dict(trades=0, win_rate=None, avg_pct=None, pf_pct=None, avg_days=None, per_year_pct=None, max_dd_pct=None)
    s, k = R.stats(C), R.curve(E)
    return dict(trades=s["trades"], win_rate=s["win_rate"], avg_pct=s["avg_pct"], pf_pct=s["pf_pct"], avg_days=s["avg_days"], per_year_pct=k["per_year_pct"], max_dd_pct=k["max_dd_pct"])


def one(W, st, t0, step, split, v, ma20):
    name, kind, gain, fall = v
    seen, peaks = {}, []
    for t in range(t0, len(W["c"])):
        halve(st, W, t)
        step(st, t)
        held = {(p["symbol"], p["entry_date"]): p for p in st["positions"]}
        for key, p in seen.items():
            if key not in held:
                peaks.append((key, p.get("high", p["entry"]) / p["entry"] * 100 - 100))
        seen = held
        watch(st, W, t, kind, gain, fall, ma20)
    C, E = merge(st["closed"]), st["equity"]
    pct = {(c["symbol"], c["entry_date"]): c["pct"] for c in C}
    both = [(p, pct[k]) for k, p in peaks if k in pct]
    res = dict(name=name, all=brief(C, E), early=brief([c for c in C if c["entry_date"] < split], [e for e in E if e["d"] < split]),
               late=brief([c for c in C if c["entry_date"] >= split], [e for e in E if e["d"] >= split]))
    res["avg_peak_pct"] = round(float(np.mean([p for p, _ in both])), 1)
    res["avg_booked_pct"] = round(float(np.mean([b for _, b in both])), 1)
    return res


def lab(W, funds, meet, ren, riders_since="2018-01-01"):
    ix, ma20 = W["c"].index, W["cf"].rolling(20, min_periods=15).mean()
    sig = R.signals(R.events(W, R.meetings(meet, ren, W)))
    res = {}
    for key, since, split in (("riders", riders_since, "2023-01-01"), ("monthly", "2011-01-03", "2019-01-01"), ("calm", "2011-01-03", "2019-01-01")):
        if since is None:
            print("riders skipped: no delivery data", flush=True)
            continue
        t0 = int(ix.searchsorted(pd.Timestamp(since)))
        res[key] = []
        for v in VARIANTS:
            if key == "riders":
                st, step = R.blank(str(ix[t0 - 1].date())), lambda s, t: R.step(s, W, t, sig)
            else:
                B = M if key == "monthly" else calm.B
                st = B.blank(str(ix[t0 - 1].date()))
                B.decide(st, W, t0 - 1, funds)
                step = lambda s, t, B=B: B.step(s, W, t, funds)
            r = one(W, st, t0, step, split, v, ma20)
            res[key].append(r)
            a = r["all"]
            print(f"{key:8s} {v[0]:32s} trades {a['trades']:4d} win {a['win_rate']} avg {a['avg_pct']} per year {a['per_year_pct']} fall {a['max_dd_pct']} | early {r['early']['per_year_pct']} late {r['late']['per_year_pct']}", flush=True)
    return res


def main():
    now = dt.datetime.now(R.IST)
    W, funds, meet, ren, since = download(now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1))
    res = dict(generated=now.strftime("%d %b %Y, %H:%M IST"), riders_since=since, results=lab(W, funds, meet, ren, since))
    (OUT / "exit_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))


if __name__ == "__main__":
    main()
