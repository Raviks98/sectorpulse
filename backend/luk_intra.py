"""Replay of a champion trader's three intraday setups on NSE 5-minute candles: dip bought in a strong stock, bounce sold in a broken stock,
and a stock sold after it ran up too fast. Which stocks to watch is decided with daily data up to the evening before. Rules were fixed before the
first run. Read-only: it logs in, asks for candles and never places an order. Educational use only.

  python backend/luk_intra.py fetch     daily files, watch list and 5-minute candles -> luk5/
  python backend/luk_intra.py replay    luk5/ -> docs/data/luk_intra.json"""
import datetime as dt
import json
import os
import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd

import monthly as M
import riders as R
import vcp_bt as V

BOX = pathlib.Path(__file__).resolve().parents[1] / "luk5"
FROM, WARM, SPLIT, BLOCK = dt.date(2024, 1, 1), dt.date(2022, 9, 1), "2025-07-01", 95
LIQ, COST, SWING = 20., .20, .40                                       # crore a day; percent a round trip with slippage, same day and held
CAP = dict(dip=3., bounce=3., para=5.)                                 # widest stop in percent
ema = lambda x, n: pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def avwap(p, v, look, high):
    """Average price paid since the highest (or lowest) bar of the last `look` bars, for every row."""
    n, pv, cv, out = len(p), np.r_[0, np.cumsum(p * v)], np.r_[0, np.cumsum(v)], np.full(len(p), np.nan)
    for t in range(look, n):
        w = p[t - look + 1:t + 1]
        k = t - look + 1 + int(np.argmax(w) if high else np.argmin(w))
        if t - k >= 3 and cv[t + 1] > cv[k]:
            out[t] = (pv[t + 1] - pv[k]) / (cv[t + 1] - cv[k])
    return out


def watch(d, mk):
    """Rows for tomorrow, decided tonight. d: daily bars of one stock. Levels are in adjusted prices."""
    o, h, l, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    if n < 170:
        return []
    E = {k: ema(c, k) for k in (9, 21, 45, 50, 150)}
    adr = pd.Series((h / l - 1) * 100).rolling(20).mean().to_numpy()
    r1, r3 = c / np.r_[np.full(21, np.nan), c[:-21]] - 1, c / np.r_[np.full(63, np.nan), c[:-63]] - 1
    tp = (h + l + c) / 3
    lo, hi = avwap(tp, v, 60, False), avwap(tp, v, 60, True)
    up = lambda x, t: x[t] > x[t - 1]
    over50 = pd.Series(c > E[50]).rolling(20).max().to_numpy() > 0
    v20, raw, F, out = d.v20.to_numpy(float), d.raw.to_numpy(float), d.f.to_numpy(float), []
    eq = d["eq"].to_numpy(bool) if "eq" in d else np.ones(n, bool)     # other series must be delivered: no same-day selling
    for t in range(160, n - 1):
        if d.index[t + 1].date() < FROM or not (eq[t] and v20[t] >= LIQ and raw[t] >= 50):
            continue
        b = dict(d=str(d.index[t + 1].date()), f=float(F[t + 1]), o=float(d.rawo.iloc[t + 1]), adr=float(adr[t]), pc=float(c[t] * F[t + 1]), mk=bool(mk[t]), i=t + 1)
        z = lambda x: float(x * F[t + 1])
        if adr[t] >= 4 and c[t] > E[50][t] and c[t] > E[150][t] and E[9][t] > E[21][t] > E[50][t] and np.fmax(r1[t], r3[t]) >= .30:
            L = {k: z(x[t]) for k, x in (("9", E[9]), ("21", E[21]), ("vwap", lo)) if x[t] < c[t] * 1.02 and up(x, t)}
            if L:
                out.append(dict(b, kind="dip", L=L))
        if adr[t] >= 3.5 and c[t] < E[50][t] and E[9][t] < E[21][t] and over50[t]:
            L = {k: z(x[t]) for k, x in (("9", E[9]), ("21", E[21]), ("50", E[50]), ("vwap", hi)) if x[t] > c[t] * .98 and not up(x, t)}
            if L:
                out.append(dict(b, kind="bounce", L=L))
        far = (c[t] / E[45][t] - 1) * 100 / adr[t]
        if far >= 4 and adr[t] >= 3 and (np.diff(c[t - 4:t + 1]) > 0).sum() >= 3 and d.rawo.iloc[t + 1] >= z(c[t]) * 1.01:
            out.append(dict(b, kind="para", L={}, far=float(far)))
    return out


def out_day(x, j, st, s):
    """Sold (or covered) the same day. x: bars o,h,l,c. The stop comes first. A bar without any range is a locked price: nobody on the other side. None = still locked at the close."""
    for k in range(j, len(x)):
        o, h, l, c = x[k]
        if h == l and k > j and (c <= x[:k, 2].min() if s > 0 else c >= x[:k, 1].max()):
            continue
        if (l <= st) if s > 0 else (h >= st):
            return "stop", (min(o, st) if s > 0 else max(o, st)) if k > j else st, k
        if k >= len(x) - 2 and k > j:
            return "close", o, k                                      # the 15:15 bar or the last one that trades
    return None


def tries(w, B, day_only_level=None):
    """First entry of the day for one watch row. B: bars [minute, o, h, l, c, v] of that day until 15:15. Returns dicts (one per level) or []."""
    m, x = B[:, 0], B[:, 1:5]
    s, out, sh = (1 if w["kind"] == "dip" else -1), [], np.maximum.accumulate(x[:, 1])
    sl, half = np.minimum.accumulate(x[:, 2]), min(CAP[w["kind"]], w["adr"] * (.5 if w["kind"] != "para" else 1.))
    tpv, vv = np.cumsum((x[:, 1] + x[:, 2] + x[:, 3]) / 3 * B[:, 5]), np.cumsum(B[:, 5])
    for name, lv in (w["L"].items() if w["kind"] != "para" else [("vwap", None)]):
        for k in range(1, len(x) - 3):
            if not (570 <= m[k] <= 865 if lv else 560 <= m[k] <= 655):
                continue
            q = lv if lv else tpv[k] / vv[k] if vv[k] else np.nan
            o, h, l, c = x[k]
            if s > 0:
                go = sl[k] < q and c > q and c > x[k - 1][1] and x[max(0, k - 3):k + 1, 2].min() < q and sl[k] >= q * (1 - w["adr"] / 100)
            else:
                go = c < q and c < x[k - 1][2] and (lv is None or (sh[k] > q and x[max(0, k - 3):k + 1, 1].max() > q and sh[k] <= q * (1 + w["adr"] / 100)))
            if not go:
                continue
            j, st = k + 1, sl[k] if s > 0 else sh[k]
            e = x[j][0]
            wd = s * (e - st) / e * 100
            if x[j][1] == x[j][2] or not .3 <= wd <= half:
                break                                                 # only the first signal of the day counts
            r = out_day(x, j, st, s)
            t = dict(kind=w["kind"], lv=name, d=w["d"], t=int(m[j]), e=float(e), st=float(st), w=float(wd), mk=w["mk"], far=w.get("far"), i=w["i"], f=w["f"])
            t.update(why="locked", px=None) if r is None else t.update(why=r[0], px=float(r[1]))
            others = [v for a, v in w["L"].items() if a != name]
            t["two"] = bool(lv and any(abs(v / lv - 1) <= .01 for v in others))
            out.append(t)
            break
    return out


def finish(t, d):
    """Adds the result in percent before costs: same day (g) and, for dips, held until the close is under the 9-day line (h)."""
    s = 1 if t["kind"] == "dip" else -1
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    i, f = t["i"], t["f"]
    if t["px"] is None:                                               # locked at the close: out at the next open that trades
        k = next((k for k in range(i + 1, len(c)) if h[k] != l[k]), None)
        t["px"] = float((o[k] if k else c[-1]) * f)
    t["g"] = s * (t["px"] / t["e"] - 1) * 100
    if s > 0:
        t["h"], t["n"] = t["g"], 1
        if t["why"] != "stop":
            e, st, line, px, go = t["e"] / f, t["st"] / f, d["e9"].to_numpy(), None, c[i] < d["e9"].iloc[i]
            for k in range(i + 1, len(c)):
                if h[k] == l[k] and c[k] < c[k - 1] * .982:
                    continue
                if go or l[k] <= st or k - i >= 60:
                    px = o[k] if go else min(o[k], st) if l[k] <= st else c[k]
                    break
                go = c[k] < line[k]
            t["n"], t["open"] = (k - i + 1 if i + 1 < len(c) else 1), px is None
            t["h"] = ((px if px is not None else c[-1]) / e - 1) * 100
    return t


def summ(T, key="g", cost=COST):
    if not T:
        return dict(trades=0)
    p, w = np.array([t[key] - cost for t in T]), np.array([t["w"] for t in T])
    a, b, q, day = p[p > 0], p[p <= 0], np.sort(p)[::-1], pd.Series(p).groupby([t["d"] for t in T]).mean()
    return dict(trades=len(p), days=len(day), win=round((p > 0).mean() * 100, 1), avg=round(p.mean(), 3), median=round(float(np.median(p)), 2), avg_win=round(a.mean(), 2) if len(a) else None, avg_loss=round(b.mean(), 2) if len(b) else None,
                pf=round(a.sum() / -b.sum(), 2) if b.sum() else None, avg_r=round((p / w).mean(), 3), t=round(day.mean() / day.std() * len(day) ** .5, 2) if len(day) > 2 else None, gross=round(p.mean() + cost, 3),
                without_best_1pct=round(q[max(1, len(q) // 100):].mean(), 3) if len(q) > 1 else None, worst=round(p.min(), 1), best=round(p.max(), 1), stop=round(w.mean(), 2), locked=sum(t["why"] == "locked" for t in T))


def full(T, key="g", cost=COST):
    return dict(summ(T, key, cost), first=summ([t for t in T if t["d"] < SPLIT], key, cost), second=summ([t for t in T if t["d"] >= SPLIT], key, cost), years={y: summ([t for t in T if t["d"][:4] == y], key, cost).get("avg") for y in sorted({t["d"][:4] for t in T})})


def once(T):
    """One trade per stock and day: the earliest level that gave a signal."""
    D = {}
    for t in sorted(T, key=lambda t: t["t"]):
        D.setdefault((t["s"], t["d"]), t)
    return list(D.values())


def replay(frames, W5, rows):
    T, drift, miss, scaled = [], {k: [] for k in CAP}, 0, 0
    for s, ws in rows.items():
        g = W5.get(s)
        for w in ws:
            B = g.get(w["d"]) if g else None
            if B is None or len(B) < 60:
                miss += 1
                continue
            k = w["o"] / B[0, 1]
            if not .97 < k < 1.03:                                     # the candle feed uses another price basis on that day
                B, scaled = B.copy(), scaled + 1
                B[:, 1:5] *= k
            B = B[B[:, 0] <= 920]
            sg = 1 if w["kind"] == "dip" else -1
            a = np.searchsorted(B[:, 0], 570)
            drift[w["kind"]].append(sg * (B[-1, 1] / B[a, 1] - 1) * 100)
            for t in tries(w, B):
                T.append(finish(dict(t, s=s), frames[s]))
    K = lambda k: [t for t in T if t["kind"] == k]
    dip, bo, pa = K("dip"), K("bounce"), K("para")
    out = dict(since=min((t["d"] for t in T), default=None), until=max((t["d"] for t in T), default=None), watch={k: len(v) for k, v in drift.items()}, missing=miss, rescaled=scaled, cost=COST, cost_held=SWING,
               drift={k: round(float(np.mean(v)), 3) if v else None for k, v in drift.items()}, runs={})
    A = out["runs"]
    good, bad = (lambda L: [t for t in L if t["mk"]]), (lambda L: [t for t in L if not t["mk"]])
    for n, L in (("dip, same day", once(good(dip))), ("dip, same day, any market", once(dip)), ("dip to 9-day", good([t for t in dip if t["lv"] == "9"])), ("dip to 21-day", good([t for t in dip if t["lv"] == "21"])),
                 ("dip to VWAP", good([t for t in dip if t["lv"] == "vwap"])), ("dip, two levels together", once(good([t for t in dip if t["two"]]))),
                 ("bounce, same day", once(bad(bo))), ("bounce, any market", once(bo)), ("bounce to 9-day", bad([t for t in bo if t["lv"] == "9"])), ("bounce to 21-day", bad([t for t in bo if t["lv"] == "21"])),
                 ("bounce to 50-day", bad([t for t in bo if t["lv"] == "50"])), ("bounce to VWAP", bad([t for t in bo if t["lv"] == "vwap"])), ("bounce, two levels together", once(bad([t for t in bo if t["two"]]))),
                 ("run-up 4x", pa), ("run-up 6x", [t for t in pa if t["far"] >= 6]), ("run-up 8x", [t for t in pa if t["far"] >= 8])):
        A[n] = full(L)
    for n, L in (("dip, held", once(good(dip))), ("dip, held, any market", once(dip)), ("dip to 9-day, held", good([t for t in dip if t["lv"] == "9"])), ("dip to 21-day, held", good([t for t in dip if t["lv"] == "21"])), ("dip to VWAP, held", good([t for t in dip if t["lv"] == "vwap"]))):
        A[n] = dict(full(L, "h", SWING), hold=round(float(np.mean([t["n"] for t in L])), 1) if L else None, still_open=sum(bool(t.get("open")) for t in L))
    out["trades"] = [[t["s"], t["d"], t["kind"], t["lv"], t["t"], round(t["e"], 2), round(t["st"], 2), t["why"], round(t["g"], 2), round(t["h"], 2) if "h" in t else None, int(t["mk"])] for t in sorted(T, key=lambda t: (t["d"], t["t"]))]
    return out


def daily():
    now = dt.datetime.now(R.IST)
    W, funds = V.load(WARM, now.date() - dt.timedelta(days=1))
    m = ema((1 + W["mkt"]).cumprod().to_numpy(), 9) > ema((1 + W["mkt"]).cumprod().to_numpy(), 21)
    mk, frames, rows = pd.Series(m, W["c"].index), {}, {}
    for s in W["c"].columns:
        if s in funds or M.FUND.search(s) or not (W["v20"][s] >= LIQ).any():
            continue
        d = V.frame(W, s)
        d["f"], d["rawo"] = (1 / W["adj"][s]).reindex(d.index), W["rawo"][s].reindex(d.index)
        d["eq"] = W["eq"][s].reindex(d.index).fillna(False).astype(bool)
        d["e9"] = d.close.ewm(span=9, adjust=False).mean()
        w = watch(d, mk.reindex(d.index).to_numpy())
        if w:
            frames[s], rows[s] = d, w
    return frames, rows


def ask(api, token, a, b, P, sleep=time.sleep):
    """5-minute candles of one stock. When Angel One says too fast, rest properly instead of asking again at once."""
    import angel_data as A
    import reclaim_data as D
    last = "no answer"
    for k in range(6):
        sleep(P["gap"])
        try:
            r = api.getCandleData(dict(exchange="NSE", symboltoken=token, interval="FIVE_MINUTE", fromdate=a, todate=b))
            if r and r.get("status"):
                P["good"] += 1
                if P["good"] % 40 == 0:
                    P["gap"] = max(P["least"], P["gap"] * .85)
                return [D.norm(x) for x in (r.get("data") or []) if "09:15" <= str(x[0])[11:16] <= "15:25"]
            last = A.scrub(f"{(r or {}).get('message')} {(r or {}).get('errorcode')}")
        except Exception as e:
            last = A.scrub(f"{type(e).__name__}: {e}")
        if "rate" in last.lower() or "too many" in last.lower():
            P["refused"] += 1
            P["gap"] = min(5., P["gap"] * 1.3)
            sleep(min(120, 15 * 2 ** k))
        else:
            sleep(2 + 3 * k)
    raise RuntimeError(last)


def fetch(api=None, frames=None, rows=None, toks=None, budget=17400, sleep=time.sleep):
    """Saves what it has every 200 requests, so a later run can go on from there."""
    import angel_data as A
    import reclaim_data as D
    BOX.mkdir(exist_ok=True)
    if rows is None:
        frames, rows = pickle.load(open(BOX / "daily.pkl", "rb")) if (BOX / "daily.pkl").exists() else daily()
        pickle.dump((frames, rows), open(BOX / "daily.pkl", "wb"))
    print("watch rows", {k: sum(w["kind"] == k for v in rows.values() for w in v) for k in CAP}, "stocks", len(rows), flush=True)
    toks, api, t0, none = toks or D.load_universe(True), api or A.login(), time.time(), []
    P = dict(gap=1., least=.45, good=0, refused=0)
    raw, seen = pickle.load(open(BOX / "part.pkl", "rb")) if (BOX / "part.pkl").exists() else ({}, set())
    jobs = []
    for s, ws in rows.items():
        for b in sorted({(dt.date.fromisoformat(w["d"]) - FROM).days // BLOCK for w in ws}):
            jobs.append((s, FROM + dt.timedelta(days=b * BLOCK)))
    np.random.default_rng(5).shuffle(jobs)                            # if time runs out, what is missing is a fair mix
    todo = [q for q in jobs if (q[0], str(q[1])) not in seen and q[0] in toks]
    print("requests", len(jobs), "to do", len(todo), "without a token", len([s for s in rows if s not in toks]), flush=True)

    def save():
        pickle.dump((raw, seen), open(BOX / "part.pkl", "wb"))
        pickle.dump({s: {d: np.array(sorted(x), float) for d, x in g.items()} for s, g in raw.items()}, open(BOX / "bars.pkl", "wb"))
    for n, (s, a) in enumerate(todo):
        if time.time() - t0 > budget:
            print("time is up", flush=True)
            break
        need = {w["d"] for w in rows[s]}
        try:
            C = ask(api, toks[s], f"{a} 09:15", f"{a + dt.timedelta(days=BLOCK - 1)} 15:30", P, sleep)
        except Exception as e:
            none.append(s)
            if len(none) <= 5 or len(none) % 50 == 0:
                print("no candles", s, A.scrub(e), flush=True)
            if len(none) > 40 and len(none) > n / 2:
                print("too many failures", flush=True)
                break
            continue
        seen.add((s, str(a)))
        G = raw.setdefault(s, {})
        for r in C:
            if r[0][:10] in need:
                G.setdefault(r[0][:10], []).append((int(r[0][11:13]) * 60 + int(r[0][14:16]), *r[1:]))
        if n % 50 == 0:
            print(n, "of", len(todo), round(time.time() - t0), "s, refused", P["refused"], "wait", round(P["gap"], 2), flush=True)
        if n % 200 == 199:
            save()
    save()
    print("have", len(seen), "of", len(jobs), "failed", len(none), "finished" if len(seen) >= .97 * len(jobs) - 30 else "NOT COMPLETE", flush=True)
    return pickle.load(open(BOX / "bars.pkl", "rb"))


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    else:
        fr, ro = pickle.load(open(BOX / "daily.pkl", "rb"))
        res = replay(fr, pickle.load(open(BOX / "bars.pkl", "rb")), ro)
        res["generated"] = dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST")
        (R.OUT / "luk_intra.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
        print({k: v for k, v in res.items() if k not in ("runs", "trades")})
        for k, v in res["runs"].items():
            print(k, json.dumps(v, default=float))
