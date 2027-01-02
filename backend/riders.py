"""Results Riders: strong stocks that the market really rewarded for their quarterly results, held while the rise lasts. Paper only, educational use only.

A company holds its results meeting on session m (the next session when the meeting is on a holiday). At the close of m+1 the stock is a signal when
  it gained at least 4% over the two sessions more than the average liquid stock,
  the delivered value of the two sessions was at least twice its 20-day normal,
  it closed within 3% of its 250-day high,
  and before the results it was in series EQ at 30 rupees or more with 10 crore or more traded a day.
Bought at the next open, 1/20 of the account each in whole shares, most unusual delivery first. Sold at the open after a close under its 50-day average.
Costs: 0.4% a round trip and the fixed 15.34 rupees for each delivery sale. Taxes are not included.

Data: the official end of day files of NSE (every traded stock, with delivery), its board meeting calendar and corporate actions.
  python backend/riders.py      evening job: gets the new files, moves the record forward, writes docs/data/riders.json and sends the Telegram alerts
  mark(frames, now)             called by the scans in market hours: today's prices for what is held or waiting, docs/data/riders_live.json
  replay(W, X)                  every past trade for Results Lab (run once on the full history, docs/data/riders_replay.json)"""
import concurrent.futures as cf
import csv
import datetime as dt
import io
import json
import pathlib
import re
import sys
import threading
import time

import numpy as np
import pandas as pd
import requests

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
VER, CAP, SLOTS, COST, FEE = 1, 200000, 20, 0.004, 15.34
JUMP, DELIV, NEAR, MIN_CR = 4.0, 2.0, 0.97, 10.0
RULE = dict(capital=CAP, slots=SLOTS, cost_pct=COST * 100, fee=FEE, jump=JUMP, deliv=DELIV, near_pct=round((1 - NEAR) * 100), min_cr=MIN_CR)
SESSIONS = 330                    # sessions downloaded for the live run: the 250-day high needs 250
A = "https://nsearchives.nseindia.com/"
N = "https://www.nseindia.com/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
KEEP = ("EQ", "BE", "BZ", "SM", "ST")
loc = threading.local()


# ---------------------------------------------------------------- downloads
def grab(url, **k):
    """The bytes, or None when the file is not there. Raises after four failed tries."""
    if not hasattr(loc, "s"):
        loc.s = requests.Session()
        loc.s.headers.update(UA)
    err = None
    for n in range(4):
        try:
            r = loc.s.get(url, timeout=30, **k)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                return r.content
            err = r.status_code
        except Exception as e:
            err = type(e).__name__
        time.sleep(1.5 * (n + 1))
    raise RuntimeError(f"{err} for {url[-50:]}")


def day_file(d):
    """One session from the full bhavcopy, or None on a holiday. A file that carries another date (it happens on holidays) counts as none."""
    b = grab(A + f"products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
    if b is None or b.lstrip()[:1] == b"<":
        return None
    x = pd.read_csv(io.BytesIO(b), skipinitialspace=True)
    x.columns = [c.strip() for c in x.columns]
    if "SERIES" not in x or not len(x) or pd.to_datetime(str(x.DATE1.iloc[0]).strip(), format="%d-%b-%Y").date() != d:
        return None
    x = x[x.SERIES.astype(str).str.strip().isin(KEEP)]
    n = lambda c: pd.to_numeric(x[c], errors="coerce")
    return pd.DataFrame(dict(d=pd.Timestamp(d), sym=x.SYMBOL.astype(str).str.strip(), ser=x.SERIES.astype(str).str.strip(), o=n("OPEN_PRICE"), h=n("HIGH_PRICE"), l=n("LOW_PRICE"),
                             c=n("CLOSE_PRICE"), qty=n("TTL_TRD_QNTY"), val=n("TURNOVER_LACS") / 100, dq=n("DELIV_QTY")))


def api(path, ref, a, b):
    raw = grab(N + "api/" + path + f"&from_date={a:%d-%m-%Y}&to_date={b:%d-%m-%Y}", headers={"Referer": N + "companies-listing/" + ref, "Accept": "application/json"})
    j = json.loads(raw) if raw else []
    return j.get("data", []) if isinstance(j, dict) else j


def download(today, log=print):
    """Daily table, meetings, corporate actions and symbol changes for the live run."""
    days = [d.date() for d in pd.bdate_range(end=today, periods=int(SESSIONS * 1.07) + 8)]
    with cf.ThreadPoolExecutor(6) as ex:
        got = [x for x in ex.map(day_file, days) if x is not None]
    x = pd.concat(got, ignore_index=True)
    meet = []
    a = today - dt.timedelta(days=30)
    while a <= today + dt.timedelta(days=21):
        meet += api("corporate-board-meetings?index=equities", "corporate-filings-board-meetings", a, a + dt.timedelta(days=6))
        a += dt.timedelta(days=7)
    acts, a = [], days[0]
    while a <= today:
        acts += api("corporates-corporateActions?index=equities", "corporate-filings-actions", a, min(a + dt.timedelta(days=29), today))
        a += dt.timedelta(days=30)
    ch = grab(A + "content/equities/symbolchange.csv") or b""
    log("nse files:", x.d.nunique(), "sessions to", x.d.max().date(), "| meetings", len(meet), "| corporate actions", len(acts))
    if x.d.nunique() < 260 or not meet or not acts:
        raise RuntimeError("the NSE files are not complete")
    return x, meet, acts, ch.decode("latin1")


# ---------------------------------------------------------------- the clean table
def renames(text):
    m = {}
    for r in csv.reader(io.StringIO(text)):
        if len(r) >= 4 and r[1].strip() and r[1].strip() != "OLD SYMBOL":
            m[r[1].strip()] = r[2].strip()

    def last(s, n=0):
        return s if s not in m or n > 6 or m[s] == s else last(m[s], n + 1)
    return {s: last(s) for s in m}


def factor(subject):
    """Price factor of a bonus or split: 0.5 for a 1:1 bonus, 0.2 for a split from 10 to 2 rupees, 1 for everything else."""
    s, f = re.sub(r"\s+", " ", (subject or "").lower()), 1.0
    for a, b in re.findall(r"bonus[^0-9]*(\d+) ?: ?(\d+)", s):
        if int(a) and int(b):
            f *= int(b) / (int(a) + int(b))
    m = re.search(r"(?:split|sub-?division|splt).*?(?:rs|re)\.? ?(\d+(?:\.\d+)?).*?(?:to|-) ?(?:rs|re)?\.? ?(\d+(?:\.\d+)?)", s)
    if m and float(m[1]) > float(m[2]) > 0:
        f *= float(m[2]) / float(m[1])
    return f


def table(x, acts, ren):
    """Wide daily tables adjusted to the latest price basis. raw holds the prices as traded."""
    g = x.groupby("d").val.sum()                                      # the site repeats a file on some holidays
    x = x[~x.d.isin(g.index[g.diff().abs() < 1e-6]) & (x.c > 0)].copy()
    x["sym"] = x.sym.map(ren).fillna(x.sym)
    x = x.sort_values("val").drop_duplicates(["d", "sym"], keep="last")
    W = {k: x.pivot(index="d", columns="sym", values=k).astype(float) for k in ("o", "h", "l", "c", "val", "dq")}
    W["eq"] = x.assign(e=(x.ser == "EQ").astype(float)).pivot(index="d", columns="sym", values="e").fillna(0) > 0
    ix, cols = W["c"].index, W["c"].columns
    c, o = W["c"].values, W["o"].values
    pc = W["c"].ffill().shift(1).values
    pos, F, adj = {s: i for i, s in enumerate(cols)}, {}, np.ones_like(c)
    for r in acts:
        f, s = factor(r.get("subject")), ren.get(r["symbol"], r["symbol"])
        d = pd.to_datetime(r["exDate"], format="%d-%b-%Y", errors="coerce")
        if f == 1.0 or s not in pos or pd.isna(d):
            continue
        t = ix.searchsorted(d)
        if 0 < t < len(ix) and o[t, pos[s]] > 0 and 0.7 < o[t, pos[s]] / pc[t, pos[s]] / f < 1.4:
            F[(t, pos[s])] = f
    gap = o / pc
    for t, j in np.argwhere((gap < 0.65) | (gap > 1.6)):              # beyond any price band and not announced as a bonus or split: demerger or reset
        F.setdefault((t, j), gap[t, j])
    for (t, j), f in F.items():
        adj[:t, j] *= f
    W["raw"], W["rawo"] = W["c"].copy(), W["o"].copy()
    for k in ("o", "h", "l", "c"):
        W[k] = W[k] * adj
    W["adj"] = pd.DataFrame(adj, ix, cols)
    c = W["c"]
    W["cf"] = cf_ = c.ffill()
    W["r"] = cf_.pct_change(fill_method=None).where(c.notna())
    W["dv"] = (W["dq"] * W["raw"] / 1e7).fillna(0)
    W["v20"] = W["val"].fillna(0).rolling(20).median()
    W["el"] = W["eq"] & (W["v20"] >= 5) & (W["raw"] >= 30) & (c.notna().rolling(120).sum() >= 110)
    W["hi"] = cf_.rolling(250, min_periods=120).max()
    W["ma50"] = cf_.rolling(50, min_periods=30).mean()
    W["mkt"] = W["r"].clip(-.25, .25).where(W["el"].shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
    return W


def meetings(rows, ren, W, future=False):
    """(session, stock) of every results meeting in the table, or the ones after its last day as {stock: date}."""
    ix, pos, M, nxt = W["c"].index, {s: i for i, s in enumerate(W["c"].columns)}, set(), {}
    for b in rows:
        if "result" not in ((b.get("bm_purpose") or "") + " " + (b.get("bm_desc") or "")).lower():
            continue
        s, d = ren.get(b["bm_symbol"], b["bm_symbol"]), pd.to_datetime(b["bm_date"], format="%d-%b-%Y", errors="coerce")
        if s not in pos or pd.isna(d):
            continue
        if d <= ix[-1]:
            M.add((int(ix.searchsorted(d)), pos[s]))
        elif s not in nxt or d < nxt[s]:
            nxt[s] = d
    return nxt if future else M


def events(W, M):
    """What each results meeting did to its stock, measured at the close of the session after it."""
    el, cf_, mk, n = W["el"].values, W["cf"].values, W["mkt"].values, len(W["c"])
    v20, near = W["v20"].values, (W["cf"] / W["hi"]).values
    dv2, dv0 = W["dv"].rolling(2).sum().values / 2, W["dv"].rolling(20).median().values
    X = []
    for m, j in sorted(M):
        t = m + 1
        if m >= 3 and t < n and cf_[m - 1, j] > 0:
            X.append((t, m, j, (cf_[t, j] / cf_[m - 1, j] - 1 - ((1 + mk[m]) * (1 + mk[t]) - 1)) * 100, dv2[t, j] / max(dv0[m - 1, j], .05), near[t, j], v20[m - 1, j], bool(el[m - 1, j])))
    return pd.DataFrame(X, columns=["t", "m", "j", "x", "dr", "near", "v", "el"])


def signals(X):
    """{session: signals of that close, most unusual delivery first}"""
    q = X[X.el & (X.v >= MIN_CR) & (X.x >= JUMP) & (X.dr >= DELIV) & (X.near >= NEAR)].sort_values("dr", ascending=False, kind="stable")
    out = {}
    for z in q.itertuples():
        out.setdefault(z.t, []).append(z)
    return out


# ---------------------------------------------------------------- the account
def blank(day):
    return dict(ver=VER, started=day, last_date=day, cash=float(CAP), positions=[], pending=[], closed=[], equity=[dict(d=day, eq=float(CAP))], missed=[])


def worth(st):
    return st["cash"] + sum(p["qty"] * p["last"] for p in st["positions"])


def rescale(st, W):
    """Bring held shares to today's price basis when a bonus or split happened since the last run."""
    for p in st["positions"]:
        if p["symbol"] in W["adj"].columns and pd.Timestamp(p["basis"]) in W["adj"].index:
            f = float(W["adj"].at[pd.Timestamp(p["basis"]), p["symbol"]])
            if abs(f - 1) > 1e-6:
                p.update(entry=round(p["entry"] * f, 2), last=round(p["last"] * f, 2), qty=round(p["qty"] / f, 4))
            p["basis"] = str(W["adj"].index[-1].date())


def step(st, W, t, sig):
    """One session: sell and buy at the open what was decided at the last close, then value and decide at the close."""
    ix, cols = W["c"].index, W["c"].columns
    day, C = str(ix[t].date()), COST / 2
    val0 = worth(st)
    at = lambda k, s: float(W[k].at[ix[t], s]) if s in cols else float("nan")
    keep = []
    for p in st["positions"]:
        s, o, r = p["symbol"], at("o", p["symbol"]), at("r", p["symbol"])
        locked = o > 0 and at("h", s) == at("l", s)
        p["gone"] = 0 if o > 0 else p.get("gone", 0) + 1
        if p["gone"] >= 15:
            px, why = p["last"] * .8, "gone"
        elif p.get("go") and o > 0 and not (locked and r < -.018):
            px, why = o, "ma50"
        else:
            keep.append(p)
            continue
        got, paid = p["qty"] * px * (1 - C), p["qty"] * p["entry"] * (1 + C)
        st["cash"] += got
        st["closed"].append(dict(symbol=s, signal=p["signal"], entry_date=p["entry_date"], entry=p["entry"], qty=p["qty"], exit_date=day, exit=round(px, 2), reason=why, pnl=round(got - paid - FEE, 2),
                                 pct=round((got / paid - 1) * 100, 2), days=p["days"] + 1, x=p["x"], dr=p["dr"]))
    st["positions"] = keep
    for q in st["pending"]:
        s, why = q["symbol"], None
        o = at("o", s)
        raw = float(W["rawo"].at[ix[t], s]) if o > 0 else 0
        money = min(val0 / SLOTS, st["cash"] / (1 + C))
        if any(p["symbol"] == s for p in st["positions"]):
            continue
        if len(st["positions"]) >= SLOTS or money < val0 / SLOTS / 2:
            why = "no free place"
        elif not o > 0:
            why = "no trade"
        elif at("h", s) == at("l", s) and at("r", s) > .018:
            why = "locked at the upper circuit"
        elif money < raw:
            why = "one share costs more than a place"
        if why:
            st["missed"].append(dict(symbol=s, d=day, why=why))
            continue
        k = int(money // raw)
        st["cash"] -= k * raw * (1 + C) + FEE
        st["positions"].append(dict(symbol=s, signal=q["signal"], entry_date=day, entry=round(o, 4), qty=k * raw / o, last=o, days=-1, go=False, x=q["x"], dr=q["dr"], basis=str(ix[-1].date())))
    for p in st["positions"]:
        c, m = at("cf", p["symbol"]), at("ma50", p["symbol"])
        p["days"] += 1
        if c > 0:
            p["last"] = round(c, 2)
            p["ma50"] = round(m, 2) if m == m else None
            p["go"] = bool(p.get("go") or c < m)
    st["pending"] = [dict(symbol=cols[z.j], signal=day, close=round(float(W["raw"].iat[t, z.j]), 2), x=round(z.x, 1), dr=round(z.dr, 1), near=round((z.near - 1) * 100, 1)) for z in sig.get(t, [])]
    st["last_date"] = day
    st["equity"].append(dict(d=day, eq=round(worth(st), 0)))


def stats(C):
    if not C:
        return dict(trades=0, wins=0, win_rate=None, pf=None, pf_pct=None, avg_pct=None, avg_win=None, avg_loss=None, avg_days=None)
    g, l = sum(c["pnl"] for c in C if c["pnl"] > 0), -sum(c["pnl"] for c in C if c["pnl"] <= 0)
    P = [c["pct"] for c in C]
    a, b = [p for p in P if p > 0], [p for p in P if p <= 0]
    m = lambda v: round(sum(v) / len(v), 2) if v else None
    return dict(trades=len(C), wins=len(a), win_rate=round(len(a) / len(C) * 100, 1), pf=round(g / l, 2) if l else None, pf_pct=round(sum(a) / -sum(b), 2) if b and sum(b) else None, avg_pct=m(P), avg_win=m(a), avg_loss=m(b),
                avg_days=round(sum(c["days"] for c in C) / len(C)))


def curve(E, base=None):
    v = pd.Series([e["eq"] for e in E], pd.to_datetime([e["d"] for e in E]))
    base = base or v.iloc[0]
    yrs = max((v.index[-1] - v.index[0]).days / 365.25, .01)
    top = np.maximum(v.cummax(), base)
    return dict(start=str(v.index[0].date()), end=str(v.index[-1].date()), per_year_pct=round(((v.iloc[-1] / base) ** (1 / yrs) - 1) * 100, 1), ret_pct=round((v.iloc[-1] / base - 1) * 100, 1), max_dd_pct=round(float((1 - v / top).max()) * 100, 1))


def replay(W, X, since="2018-01-01", split="2023-01-01"):
    ix, sig = W["c"].index, signals(X)
    t0 = ix.searchsorted(pd.Timestamp(since))
    st, inv = blank(str(ix[t0 - 1].date())), []
    for t in range(t0, len(ix)):
        step(st, W, t, sig)
        inv.append(1 - st["cash"] / worth(st))
    C, E = st["closed"], st["equity"]
    v = pd.Series([e["eq"] for e in E], pd.to_datetime([e["d"] for e in E]))
    mo = v.resample("ME").last()
    mo = (mo / mo.shift(1, fill_value=CAP) - 1) * 100
    mo = mo[mo.index >= pd.Timestamp(since)]
    top, wait, last = v.cummax(), 0, v.index[0]
    for d, a, b in zip(v.index, v, top):
        last = d if a >= b else last
        wait = max(wait, (d - last).days)
    S = dict(stats(C), **curve(E), final=E[-1]["eq"], months=len(mo), months_up=int((mo > 0).sum()), best_month=round(float(mo.max()), 1), worst_month=round(float(mo.min()), 1), longest_wait_months=round(wait / 30.4, 1),
             invested_pct=round(float(np.mean(inv)) * 100), best=max(c["pct"] for c in C), worst=min(c["pct"] for c in C))
    ye, y0, years = v.groupby(v.index.year).last(), CAP, []
    for y in ye.index[ye.index >= int(since[:4])]:
        c = [q for q in C if q["entry_date"][:4] == str(y)]
        mk = float(((1 + W["mkt"][ix.year == y]).prod() - 1) * 100)
        years.append(dict(year=str(y), ret=round((ye[y] / y0 - 1) * 100, 1), end=float(ye[y]), avg_stock=round(mk, 1), **{k: stats(c)[k] for k in ("trades", "win_rate", "pf_pct", "avg_pct")}))
        y0 = ye[y]
    parts = []
    for name, note, f in (("Up to 2022", "years used to choose the rule", lambda d: d < split), ("2023 onwards", "opened once, after the rule was fixed", lambda d: d >= split)):
        e = [q for q in E if f(q["d"])]
        parts.append(dict(name=name, note=note, **stats([q for q in C if f(q["entry_date"])]), **curve(e)))
    return dict(ver=VER, rule=RULE, summary=S, by_year=years, parts=parts, curve=[[e["d"], e["eq"]] for e in E[::5]] + ([[E[-1]["d"], E[-1]["eq"]]] if (len(E) - 1) % 5 else []),
                trades=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()} for c in sorted(C, key=lambda c: c["exit_date"], reverse=True)],
                open=[dict(symbol=p["symbol"], entry_date=p["entry_date"], entry=round(p["entry"], 2), last=p["last"], pct=round((p["last"] / p["entry"] - 1) * 100, 1), go=p["go"]) for p in st["positions"]])


# ---------------------------------------------------------------- live
def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def advance(st, W, rows, ren, now):
    """Move the saved record over every new session and describe the next one."""
    ix = W["c"].index
    if not st or st.get("ver") != VER:
        st = blank(str(ix[-1].date()))
        X = events(W, meetings(rows, ren, W))                          # signals of the starting close count: they are bought at the next open
        st["pending"] = [dict(symbol=W["c"].columns[z.j], signal=st["started"], close=round(float(W["raw"].iat[z.t, z.j]), 2), x=round(z.x, 1), dr=round(z.dr, 1), near=round((z.near - 1) * 100, 1))
                         for z in signals(X).get(len(ix) - 1, [])]
    else:
        rescale(st, W)
        if pd.Timestamp(st["last_date"]) < ix[0]:
            raise RuntimeError("the saved record is older than the downloaded files")
        X = events(W, meetings(rows, ren, W))
        sig = signals(X)
        for t in range(ix.searchsorted(pd.Timestamp(st["last_date"]), side="right"), len(ix)):
            step(st, W, t, sig)
    st["equity"], st["missed"] = st["equity"][-900:], st["missed"][-60:]
    last, cols, t = W["raw"].iloc[-1], W["c"].columns, len(ix) - 1
    near = (W["cf"].iloc[-1] / W["hi"].iloc[-1] - 1) * 100
    ok = W["el"].iloc[-1] & (W["v20"].iloc[-1] >= MIN_CR)
    st["coming"] = sorted([dict(symbol=s, d=str(d.date()), close=round(float(last[s]), 2), near=round(float(near[s]), 1)) for s, d in meetings(rows, ren, W, True).items() if ok[s] and near[s] >= -10],
                          key=lambda r: (r["d"], -r["near"]))[:80]
    M, recent = {(m, j) for m, j in meetings(rows, ren, W) if m >= t - 6}, []
    for z in X[X.t >= t - 5].itertuples() if len(X) else []:
        if z.el and z.v >= MIN_CR:
            recent.append(dict(symbol=cols[z.j], d=str(ix[z.m].date()), x=round(z.x, 1), dr=round(z.dr, 1), near=round((z.near - 1) * 100, 1), ok=[bool(z.x >= JUMP), bool(z.dr >= DELIV), bool(z.near >= NEAR)]))
    for m, j in M:
        if m == t and W["el"].iat[m - 1, j] and W["v20"].iat[m - 1, j] >= MIN_CR:
            recent.append(dict(symbol=cols[j], d=str(ix[m].date()), x=round(float((W["cf"].iat[t, j] / W["cf"].iat[t - 1, j] - 1 - W["mkt"].iat[t]) * 100), 1), dr=None, near=round(float(near.iat[j]), 1), ok=None))
    st["recent"] = sorted(recent, key=lambda r: (r["d"], r["x"]), reverse=True)[:80]
    S = dict(stats(st["closed"]), **{k: v for k, v in curve(st["equity"], CAP).items() if k in ("ret_pct", "max_dd_pct")})
    v = worth(st)
    S.update(value=round(v, 0), cash=round(st["cash"], 0), total=round(v - CAP, 0), realized=round(sum(c["pnl"] for c in st["closed"]), 0), unrealized=round(sum(p["qty"] * (p["last"] - p["entry"]) for p in st["positions"]), 0))
    st["summary"], st["rule"], st["place"] = S, RULE, round(v / SLOTS, 0)
    st["updated"] = now.strftime("%d %b %Y, %H:%M IST")
    return st


def mark(frames, now, out=OUT):
    """Prices during the session after the last evening run. Changes nothing in the record."""
    st = load(out / "riders.json")
    if not st:
        return None
    today, rows = now.date().isoformat(), []
    if st["last_date"] >= today:
        return None
    for kind, L in (("held", st["positions"]), ("buy", st["pending"])):
        for p in L:
            d = frames.get(p["symbol"])
            if d is None or not len(d) or str(d.index[-1].date()) != today:
                continue
            o, c = float(d["open"].iloc[-1]), float(d["close"].iloc[-1])
            if o > 0 and c > 0:
                rows.append(dict(symbol=p["symbol"], kind="sell" if kind == "held" and p.get("go") else kind, open=round(o, 2), last=round(c, 2)))
    if not rows:
        return None
    free = SLOTS - len(st["positions"]) + sum(r["kind"] == "sell" for r in rows)
    for r in rows:
        if r["kind"] == "buy":
            r["qty"] = int(st["place"] // r["open"]) if free > 0 else 0
            free -= r["qty"] > 0
    res = dict(date=today, after=st["last_date"], generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()), rows=rows)
    (out / "riders_live.json").write_text(json.dumps(res, separators=(",", ":")))
    return res


def main(now=None):
    now = now or dt.datetime.now(IST)
    path = OUT / "riders.json"
    st = load(path)
    today = now.date() if now.hour >= 17 else now.date() - dt.timedelta(days=1)     # the file of a session comes out in the evening
    while today.weekday() > 4:
        today -= dt.timedelta(days=1)
    import calm
    import monthly
    mo, ca = (x if x and x.get("ver") == monthly.VER else None for x in (load(OUT / "monthly.json"), load(OUT / "calm.json")))      # a record of an older version starts again
    seen = (load(OUT / "holdings_exit.json") or {}).get("checked") or ""                  # the sell check of the Portfolio's own stocks
    if st and st.get("ver") == VER and st["last_date"] >= today.isoformat() and mo and mo["last_date"] >= st["last_date"] and ca and ca["last_date"] >= st["last_date"] and seen >= st["last_date"]:
        print("results riders: already has", st["last_date"])
        return 0
    if st and mo and day_file(today) is None and pd.bdate_range(st["last_date"], today).size <= 2:
        print("results riders: the file of", today, "is not out yet, or it was a holiday")
        return 0
    x, rows, acts, ch = download(today)
    ren = renames(ch)
    W = table(x, acts, ren)
    st = advance(st, W, rows, ren, now)
    path.write_text(json.dumps(st, separators=(",", ":"), default=float))
    print("results riders:", st["last_date"], "value", st["summary"]["value"], "held", len(st["positions"]), "to buy", [p["symbol"] for p in st["pending"]], "to sell", [p["symbol"] for p in st["positions"] if p["go"]],
          "closed", len(st["closed"]), "coming", len(st["coming"]))
    try:
        monthly.evening(W, now)
    except Exception as ex:                                           # the next evening run tries again
        print("monthly momentum skipped:", repr(ex))
    try:
        calm.evening(W, now)
    except Exception as ex:
        print("calm trend skipped:", repr(ex))
    try:
        import holdings
        holdings.exits(W, monthly.fund_names(W["c"].index[-1].date()))
    except Exception as ex:
        print("holdings sell check skipped:", repr(ex))
    return 0


if __name__ == "__main__":
    sys.exit(main())
