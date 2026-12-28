"""Second intraday replay, with the stricter stock filters from a study manual, on NSE 5-minute candles since January 2024.
Rules were fixed before the first run. Read-only: it logs in, asks for candles and never places an order. Educational use only.

  python backend/luk2_intra.py fetch     daily files, watch list and 5-minute candles -> luk5b/
  python backend/luk2_intra.py replay    luk5b/ -> docs/data/luk2_intra.json

dip     a strong stock with a live year-high-volume gap: after a dip under its rising 9 or 21 day average, bought when price passes the high of the
        15-minute candle that made the low, stop at that candle's low
bounce  a broken former leader that opens higher, into a falling average or the average price since its top: sold when price breaks the low of the
        5-minute candle that made the day's high, stop at the day's high, up to three tries
para    a stock far above its 9 week average that opens higher on heavy volume: sold under the day's average price and the last candle's low, up to three tries
Shares sold short are always bought back the same day (15:15)."""
import datetime as dt
import json
import pathlib
import pickle
import sys

import numpy as np
import pandas as pd

import luk2_bt as B2
import luk_bt as L
import luk_intra as I
import monthly as M
import riders as R
import vcp_bt as V

BOX = pathlib.Path(__file__).resolve().parents[1] / "luk5b"
WARM = dt.date(2022, 6, 1)
CAPW = dict(dip=4., bounce=3., para=5.)


def watch(d, rs, mk):
    """Rows for tomorrow, decided tonight. Levels are in the prices of that day."""
    a = L.prep(d)
    c, v, n = a["close"], d["volume"].to_numpy(float), len(d)
    if n < 270:
        return []
    f = B2.filters(d, a, rs, np.zeros(n, bool))
    e45, h, l = L.ema(c, 45), a["high"], a["low"]
    tp = (h + l + c) / 3
    top = I.avwap(tp, v, 60, True)
    hi, lo = pd.Series(c).rolling(120).max().to_numpy(), pd.Series(c).rolling(250).min().to_numpy()
    av = pd.Series(v).rolling(20).mean().shift(1).to_numpy()
    raw, F, op, eq = a["raw"], d.f.to_numpy(float), d.rawo.to_numpy(float), d["eq"].to_numpy(bool)
    out = []
    for t in range(260, n - 1):
        if d.index[t + 1].date() < I.FROM or not (eq[t] and raw[t] >= 50 and a["v20"][t] >= 20):
            continue
        z = lambda x: float(x * F[t + 1])
        b = dict(d=str(d.index[t + 1].date()), f=float(F[t + 1]), o=float(op[t + 1]), adr=float(a["adr"][t]), pc=z(c[t]), mk=bool(mk[t]), i=t + 1, v=float(a["v20"][t]))
        if f["trend"][t] and f["rs"][t] and b["adr"] >= 3 and (f["gap"][t] or f["pinch"][t]):
            lv = {k[1:]: z(a[k][t]) for k in ("e9", "e21") if a[k][t] > a[k][t - 1] and a[k][t] >= c[t] * (1 - 1.5 * b["adr"] / 100)}
            if lv:
                out.append(dict(b, kind="dip", L=lv, gap=bool(f["gap"][t]), flat=bool(f["flat"][t]), pinch=bool(f["pinch"][t])))
        if a["v20"][t] >= 50 and hi[t] >= lo[t] * 1.6 and c[t] <= hi[t] * .85 and c[t] < a["e50"][t] and a["e9"][t] < a["e21"][t] and b["o"] >= b["pc"] * 1.003:
            lv = {k: z(x[t]) for k, x in (("9", a["e9"]), ("21", a["e21"]), ("50", a["e50"]), ("vwap", top)) if x[t] < x[t - 1] and x[t] > c[t]}
            if lv:
                out.append(dict(b, kind="bounce", L=lv, up=b["o"] / b["pc"] - 1))
        far = (c[t] / e45[t] - 1) * 100 / b["adr"]
        if far >= 6 and b["adr"] >= 2 and b["o"] >= b["pc"] * 1.01:
            out.append(dict(b, kind="para", L={}, far=float(far), vr=float(v[t] / av[t])))
    return out


def leave(x, k, e, st, s):
    """Exit for a trade opened inside bar k. The stop counts first, also in the entry bar."""
    o, h, l, c = x[k]
    if (l <= st) if s > 0 else (h >= st):
        return "stop", st, k
    if k >= len(x) - 2:
        return "close", c, k
    for j in range(k + 1, len(x)):
        o, h, l, c = x[j]
        if h == l and (c <= x[:j, 2].min() if s > 0 else c >= x[:j, 1].max()):
            continue
        if (l <= st) if s > 0 else (h >= st):
            return "stop", min(o, st) if s > 0 else max(o, st), j
        if j >= len(x) - 2:
            return "close", o, j
    return None


def dip(w, B, lv):
    m, x, out = B[:, 0], B[:, 1:5], None
    G = ((m - 555) // 15).astype(int)
    low, K = np.inf, None
    for k in range(len(x)):
        if k and G[k] != G[k - 1]:                                     # a 15-minute candle has just finished
            q = np.flatnonzero(G == G[k - 1])
            hh, ll = x[q, 1].max(), x[q, 2].min()
            if ll <= x[:k, 2].min() and ll < lv and ll >= lv * (1 - w["adr"] / 100):
                K = (hh, ll)
        o, h, l, c = x[k]
        if K and 570 <= m[k] <= 870 and h > K[0]:
            e = max(o, K[0])
            wd = (e / K[1] - 1) * 100
            if h == l or not .3 <= wd <= min(CAPW["dip"], w["adr"] * .75):
                return None                                           # only the first signal of the day counts
            return k, float(e), float(K[1]), float(wd)
        if K and l < K[1]:
            K = None
    return out


def sells(w, B, lv, tries=3):
    """bounce (lv = level) and para (lv None): up to three tries a day."""
    m, x, out, k, n = B[:, 0], B[:, 1:5], [], 1, 0
    top = np.maximum.accumulate(x[:, 1])
    pv, vv = np.cumsum((x[:, 1] + x[:, 2] + x[:, 3]) / 3 * B[:, 5]), np.cumsum(B[:, 5])
    end = 870 if lv else 720
    while k < len(x) - 3 and n < tries and m[k] <= end:
        o, h, l, c = x[k]
        hod = top[k - 1]
        if lv:
            j = int(np.argmax(x[:k, 1]))
            trig = x[j, 2] if hod > lv and hod <= lv * (1 + w["adr"] / 100) else np.nan
        else:
            trig = min(x[k - 1, 2], pv[k - 1] / vv[k - 1]) if vv[k - 1] and x[k - 1, 3] >= pv[k - 1] / vv[k - 1] * .995 else np.nan
        if not (l < trig and h > l):
            k += 1
            continue
        e = float(min(o, trig))
        st = float(hod)
        wd = (st / e - 1) * 100
        n += 1
        if not .3 <= wd <= min(CAPW[w["kind"]], w["adr"] * (.75 if lv else 1.25)):
            k += 1
            continue
        y = leave(x, k, e, st, -1)
        out.append((k, e, st, float(wd), y, n))
        if not y or y[0] != "stop":
            break
        k = y[2] + 1
    return out


def tries(w, B):
    x, out = B[:, 1:5], []
    mk = lambda k, e, st, wd, y, name, n: dict(kind=w["kind"], lv=name, d=w["d"], t=int(B[k, 0]), e=e, st=st, w=wd, mk=w["mk"], i=w["i"], f=w["f"], v=w["v"], n_try=n, why="locked" if y is None else y[0], px=None if y is None else float(y[1]),
                                               **{q: w[q] for q in ("gap", "flat", "pinch", "far", "vr", "up") if q in w})
    if w["kind"] == "dip":
        for name, lv in w["L"].items():
            r = dip(w, B, lv)
            if r:
                out.append(mk(*r, leave(x, r[0], r[1], r[2], 1), name, 1))
        return out
    for name, lv in (w["L"].items() if w["kind"] == "bounce" else [("vwap", None)]):
        out += [mk(k, e, st, wd, y, name, n) for k, e, st, wd, y, n in sells(w, B, lv)]
    return out


def once(T):
    """One line per stock, day and try: the earliest level that gave a signal."""
    D = {}
    for t in sorted(T, key=lambda t: t["t"]):
        D.setdefault((t["s"], t["d"], t["n_try"]), t)
    return list(D.values())


def replay(frames, W5, rows):
    T, drift, miss = [], {k: [] for k in CAPW}, 0
    for s, ws in rows.items():
        g, d = W5.get(s), frames[s]
        slow = d.assign(e9=d.close.ewm(span=21, adjust=False).mean())
        for w in ws:
            B = g.get(w["d"]) if g else None
            if B is None or len(B) < 60:
                miss += 1
                continue
            k = w["o"] / B[0, 1]
            if not .97 < k < 1.03:
                B = B.copy()
                B[:, 1:5] *= k
            B = B[B[:, 0] <= 920]
            sg = 1 if w["kind"] == "dip" else -1
            drift[w["kind"]].append(sg * (B[-1, 1] / B[np.searchsorted(B[:, 0], 570), 1] - 1) * 100)
            for t in tries(w, B):
                z = I.finish(dict(t, s=s), d)
                if sg > 0:
                    z["h2"] = I.finish(dict(t, s=s), slow)["h"]
                T.append(z)
    K = lambda k: [t for t in T if t["kind"] == k]
    dp, bo, pa = once(K("dip")), once(K("bounce")), once(K("para"))
    full = [t for t in dp if t["gap"] and t["flat"] and t["pinch"]]
    out = dict(since=min((t["d"] for t in T), default=None), until=max((t["d"] for t in T), default=None), watch={k: len(v) for k, v in drift.items()}, missing=miss, cost=I.COST, cost_held=I.SWING,
               drift={k: round(float(np.mean(v)), 3) if v else None for k, v in drift.items()}, runs={})
    A = out["runs"]
    sets = {"dip, all four filters": full, "dip, gap and averages": [t for t in dp if t["gap"] and t["pinch"]], "dip, gap only": [t for t in dp if t["gap"]], "dip, averages only": [t for t in dp if t["pinch"]], "dip, gap, 100 crore+": [t for t in dp if t["gap"] and t["v"] >= 100]}
    for n, S in sets.items():
        A[n + ", same day"] = I.full(S)
        A[n + ", held to 9-day line"] = I.full(S, "h", I.SWING)
        A[n + ", held to 21-day line"] = I.full(S, "h2", I.SWING)
    for n, S in (("bounce", bo), ("bounce, weak market", [t for t in bo if not t["mk"]]), ("bounce, first try", [t for t in bo if t["n_try"] == 1]), ("bounce, second and third try", [t for t in bo if t["n_try"] > 1]), ("bounce, gap 1%+", [t for t in bo if t["up"] >= .01]),
                 ("bounce, 200 crore+", [t for t in bo if t["v"] >= 200]), ("run-up 6x", pa), ("run-up 6x, heavy volume", [t for t in pa if t["vr"] >= 2]), ("run-up 8x", [t for t in pa if t["far"] >= 8]), ("run-up 10x", [t for t in pa if t["far"] >= 10])):
        A[n] = I.full(S)
    out["trades"] = [[t["s"], t["d"], t["kind"], t["lv"], t["t"], round(t["e"], 2), round(t["st"], 2), t["why"], round(t["g"], 2), round(t["h"], 2) if "h" in t else None, int(t["mk"]), t["n_try"]] for t in sorted(dp + bo + pa, key=lambda t: (t["d"], t["t"]))]
    return out


def daily():
    now = dt.datetime.now(R.IST)
    W, funds = V.load(WARM, now.date() - dt.timedelta(days=1))
    m = (1 + W["mkt"]).cumprod().to_numpy()
    mk = pd.Series(L.ema(m, 9) > L.ema(m, 21), W["c"].index)
    rk = W["cf"].pct_change(63, fill_method=None).where(W["el"]).rank(axis=1, pct=True)
    frames, rows = {}, {}
    for s in W["c"].columns:
        if s in funds or M.FUND.search(s) or not (W["v20"][s] >= 20).any():
            continue
        d = V.frame(W, s)
        d["f"], d["rawo"] = (1 / W["adj"][s]).reindex(d.index), W["rawo"][s].reindex(d.index)
        d["eq"] = W["eq"][s].reindex(d.index).fillna(False).astype(bool)
        d["e9"] = d.close.ewm(span=9, adjust=False).mean()
        w = watch(d, rk[s].reindex(d.index).to_numpy(), mk.reindex(d.index).to_numpy())
        if w:
            frames[s], rows[s] = d, w
    return frames, rows


if __name__ == "__main__":
    I.BOX, I.CAP = BOX, CAPW
    if sys.argv[1] == "fetch":
        BOX.mkdir(exist_ok=True)
        fr, ro = pickle.load(open(BOX / "daily.pkl", "rb")) if (BOX / "daily.pkl").exists() else daily()
        pickle.dump((fr, ro), open(BOX / "daily.pkl", "wb"))
        I.fetch(frames=fr, rows=ro)
    else:
        fr, ro = pickle.load(open(BOX / "daily.pkl", "rb"))
        res = replay(fr, pickle.load(open(BOX / "bars.pkl", "rb")), ro)
        res["generated"] = dt.datetime.now(R.IST).strftime("%d %b %Y, %H:%M IST")
        (R.OUT / "luk2_intra.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
        print({k: v for k, v in res.items() if k not in ("runs", "trades")})
        for k, v in res["runs"].items():
            print(k, json.dumps(v, default=float))
