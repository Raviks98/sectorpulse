"""Six new ideas on data the dashboard has never used. Written before any result was seen. Only sessions before 2023 are loaded."""
import datetime as dt, json, time
import numpy as np, pandas as pd
import src_fetch as F, src_panel as S


def board():
    f = S.P / "board.json"
    R = {}
    if not f.exists():
        o, bad = F.many(F.api("corporate-board-meetings?index=equities&from_date={a}&to_date={b}", "companies-listing/corporate-filings-board-meetings"), list(F.windows(dt.date(2017, 1, 1), dt.date(2026, 12, 22), 7)), 3, "board", R)
        rows = [{k: r.get(k) for k in ("bm_symbol", "bm_date", "bm_purpose", "bm_desc", "bm_timestamp")} for w in sorted(o) for r in (o[w] or [])]
        R["board"].update(rows=len(rows), by_year={y: sum(len(v or []) for w, v in o.items() if w[0].year == y) for y in range(2017, 2027)}, most=max(len(v or []) for v in o.values()))
        if len(bad) <= 5:
            f.write_text(json.dumps(rows))
        return rows, R
    return json.loads(f.read_text()), R


def run(D):
    t0 = time.time()
    rows, R = board()
    W = S.prepare(S.build(S.LOCK)); R["table"] = W["note"]
    ix, cols = W["c"].index, W["c"].columns
    pos, ren, n = {s: i for i, s in enumerate(cols)}, S.renames(), len(ix)
    start = ix.searchsorted(pd.Timestamp("2018-01-01"))
    R["eligible"] = {str(y): int(W["el"][ix.year == y].sum(axis=1).median()) for y in range(2018, 2023)}
    R["market_year_pct"] = {str(y): round(float(((1 + W["mkt"][ix.year == y]).prod() - 1) * 100), 1) for y in range(2018, 2023)}
    el, cf, r, mk = W["el"].values, W["cf"].values, W["r"].values, W["mkt"].values
    v20 = W["v20"]
    up = (W["cf"] > W["ma200"]).values
    near = (W["cf"] / W["hi"]).values
    T = {}
    # ---- results days: meeting day m, reaction = close m-1 to close m+1, decided at close m+1
    M = {}
    for b in rows:
        txt = ((b["bm_purpose"] or "") + " " + (b["bm_desc"] or "")).lower()
        if "result" not in txt:
            continue
        s = ren.get(b["bm_symbol"], b["bm_symbol"])
        d = pd.to_datetime(b["bm_date"], format="%d-%b-%Y", errors="coerce")
        if s in pos and pd.notna(d) and d < S.LOCK:
            M[(pos[s], ix.searchsorted(d))] = pd.to_datetime(b["bm_timestamp"], format="%d-%b-%Y %H:%M:%S", errors="coerce")
    M = {k: v for k, v in M.items() if start <= k[1] < n - 2}
    val2 = W["val"].rolling(2).sum().values
    dv2 = W["dv"].rolling(2).sum().values
    v0, dv0 = v20.shift(2).values, W["dv"].fillna(0).rolling(20).median().shift(2).values
    cl = ((W["c"] - W["l"]) / (W["h"] - W["l"]).replace(0, np.nan)).values
    X = []
    for (j, m) in M:
        t = m + 1
        if not el[m - 1, j] or not cf[m - 1, j] > 0:
            continue
        X.append((t, j, (cf[t, j] / cf[m - 1, j] - 1 - ((1 + mk[m]) * (1 + mk[t]) - 1)) * 100, val2[t, j] / 2 / max(v0[t, j], .1), dv2[t, j] / 2 / max(dv0[t, j], .05), cl[t, j], up[m - 1, j], near[t, j]))
    X = pd.DataFrame(X, columns=["t", "j", "x", "vr", "dr", "cl", "up", "near"])
    R["results_events"] = len(X)
    ev = lambda q: q[["t", "j"]].values
    for a, b in ((-99, -8), (-8, -4), (-4, 0), (0, 4), (4, 8), (8, 99)):
        T[f"1 results reaction {a}..{b}%"] = S.study(W, ev(X[(X.x > a) & (X.x <= b)]))
    g = X[X.x > 4]
    T["1 up>4, delivery 2x+"] = S.study(W, ev(g[g.dr >= 2])); T["1 up>4, delivery <2x"] = S.study(W, ev(g[g.dr < 2]))
    T["1 up>4, value 3x+, closes strong"] = S.study(W, ev(g[(g.vr >= 3) & (g.cl >= .6)]))
    T["1 up>4, delivery 2x+, at 1y high"] = S.study(W, ev(g[(g.dr >= 2) & (g.near >= .97)]))
    T["1 up>4, delivery 2x+, far from high"] = S.study(W, ev(g[(g.dr >= 2) & (g.near < .85)]))
    # the same size of move without results, to see whether the results matter
    isr = np.zeros_like(el)
    for (j, m) in M:
        isr[max(0, m - 3):m + 5, j] = True
    r2 = (W["cf"].pct_change(2, fill_method=None).values - ((1 + W["mkt"]) * (1 + W["mkt"].shift(1).fillna(0)) - 1).values[:, None]) * 100
    ctl = np.argwhere((r2 > 4) & el & ~isr & (dv2 / 2 >= 2 * np.maximum(dv0, .05)) & (np.arange(n)[:, None] >= start))
    T["1 control: up>4, delivery 2x+, no results"] = S.study(W, ctl[::3])
    # ---- 2. waiting for results: bought k sessions before a meeting that was already announced, sold at the close before it
    for k in (10, 5):
        for lab, cond in (("all", lambda j, t: True), ("near high", lambda j, t: near[t, j] >= .9), ("above 200d", lambda j, t: up[t, j])):
            q = [(m - k - 1, j) for (j, m), ts in M.items() if m - k - 1 >= start and pd.notna(ts) and ts.normalize() <= ix[m - k - 1] and el[m - k - 1, j] and cond(j, m - k - 1)]
            T[f"2 run-up {k} sessions before results, {lab}"] = S.study(W, q, (k,))
    # ---- 3. promoters buying their own shares in the market
    seen, B = set(), []
    for p in json.loads((S.P / "pit.json").read_text()):
        if (p.get("acqMode") or "") != "Market Purchase" or "promoter" not in (p.get("personCategory") or "").lower() or "equity" not in (p.get("secType") or "").lower():
            continue
        key = (p["symbol"], p["acqName"], p["acqfromDt"], p["acqtoDt"], p["secAcq"])
        if key in seen:
            continue
        seen.add(key)
        d = pd.to_datetime(p["date"], format="%d-%b-%Y %H:%M", errors="coerce")
        try:
            v = float(p["secVal"]) / 1e7
        except (TypeError, ValueError):
            continue
        s = ren.get(p["symbol"], p["symbol"])
        if pd.notna(d) and d < S.LOCK and s in pos and 0 < v < 5000:
            B.append((ix.searchsorted(d.normalize()), pos[s], v))
    B = pd.DataFrame(B, columns=["t", "j", "v"]); B = B[B.t < n]
    R["promoter_filings"] = len(B)
    A = np.zeros((n, len(cols)), "float32"); np.add.at(A, (B.t.values, B.j.values), B.v.values)
    A30 = pd.DataFrame(A).rolling(22, min_periods=1).sum().values
    def cross(cond, gap=60):
        q, last = [], {}
        for t, j in np.argwhere(cond & el):
            if t >= start and t - last.get(j, -999) >= gap:
                q.append((t, j)); last[j] = t
        return q
    new = A > 0
    for th in (.5, 2, 10):
        T[f"3 promoters bought {th}+ crore in a month"] = S.study(W, cross(new & (A30 >= th)))
    T["3 promoters bought 1+ day of trading value"] = S.study(W, cross(new & (A30 >= v20.values)))
    T["3 promoters 2+ crore, price above 200d"] = S.study(W, cross(new & (A30 >= 2) & up))
    T["3 promoters 2+ crore, 30% under the high"] = S.study(W, cross(new & (A30 >= 2) & (near < .7)))
    # ---- 4. quiet collecting: delivered value and average ticket rise while the price does nothing. Weekly.
    wk = np.flatnonzero(np.r_[ix.isocalendar().week.values[1:] != ix.isocalendar().week.values[:-1], False]); wk = wk[wk >= start]
    dvf = W["dv"].fillna(0)
    dr = (dvf.rolling(10).mean() / dvf.shift(10).rolling(100).mean())
    tick = W["val"].fillna(0).rolling(10).sum() / W["tr"].fillna(0).rolling(10).sum().replace(0, np.nan)
    tk = tick / (W["val"].fillna(0).shift(10).rolling(100).sum() / W["tr"].fillna(0).shift(10).rolling(100).sum().replace(0, np.nan))
    r10 = W["cf"].pct_change(10, fill_method=None).values * 100
    dp = (W["dq"].fillna(0).rolling(10).sum() / W["qty"].fillna(0).rolling(10).sum().replace(0, np.nan)).values
    dr, tk = dr.values, tk.values
    w = np.zeros((n, 1), bool); w[wk] = True
    flat = np.abs(r10) <= 4
    for lab, c in (("flat price, delivery 1.5x+", flat & (dr >= 1.5)), ("flat price, ticket 1.3x+", flat & (tk >= 1.3)), ("flat, delivery 1.5x+ and ticket 1.3x+", flat & (dr >= 1.5) & (tk >= 1.3)),
                   ("flat, both, above 200d and near high", flat & (dr >= 1.5) & (tk >= 1.3) & up & (near >= .85)), ("falling 5%+, both", (r10 < -5) & (dr >= 1.5) & (tk >= 1.3)),
                   ("rising 5%+, both", (r10 > 5) & (dr >= 1.5) & (tk >= 1.3)), ("rising 5%+, delivery up but ticket down", (r10 > 5) & (dr >= 1.5) & (tk < .9)), ("flat price, delivery share 65%+", flat & (dp >= .65)),
                   ("control: flat price, nothing else", flat & (dr < 1.1) & (dr > .9))):
        T["4 " + lab] = S.study(W, np.argwhere(w & el & c))
    # ---- 5. bonus and split run-up: bought k sessions before the ex-date, sold at the close before it; and after the ex-date
    ex = set()
    for q in json.loads((S.P / "ca.json").read_text()):
        if S.factor(q.get("subject") or "") < 1:
            d = pd.to_datetime(q["exDate"], format="%d-%b-%Y", errors="coerce"); s = ren.get(q["symbol"], q["symbol"])
            if s in pos and pd.notna(d) and d < S.LOCK:
                ex.add((ix.searchsorted(d), pos[s]))
    for k in (10, 5, 3):
        T[f"5 bonus or split, {k} sessions before the ex-date"] = S.study(W, [(t - k - 1, j) for t, j in ex if t - k - 1 >= start and t < n and el[t - k - 1, j]], (k,))
    T["5 bonus or split, from the ex-date"] = S.study(W, [(t, j) for t, j in ex if start <= t < n and el[t - 1, j]])
    # ---- 6. FII index futures: share of long contracts, next returns of the average stock and of Nifty
    f = pd.read_parquet(S.P / "poi.parquet"); f["d"] = pd.to_datetime(f.d); f = f[f.d < S.LOCK].drop_duplicates("d").set_index("d").reindex(ix)
    lr = (f.fil / (f.fil + f.fis)).ffill(limit=2)
    nf = pd.read_parquet(S.P / "idx.parquet"); nf = nf[nf.name == "nifty 50"].drop_duplicates("d").set_index("d").c.reindex(ix).ffill()
    lm = np.log1p(W["mkt"]).cumsum()
    six = {}
    for h in (5, 10, 20):
        fs, fn = (np.exp(lm.shift(-h - 1) - lm.shift(-1)) - 1) * 100, (nf.shift(-h - 1) / nf.shift(-1) - 1) * 100
        for a, b in ((0, .2), (.2, .35), (.35, .5), (.5, .65), (.65, 1)):
            q = (lr > a) & (lr <= b) & (np.arange(n) >= start)
            six[f"{h}d, FII long share {a}-{b}"] = dict(days=int(q.sum()), avg_stock=round(float(fs[q].mean()), 2), nifty=round(float(fn[q].mean()), 2), up=round(float((fs[q] > 0).mean() * 100), 0))
    R["fii"] = six
    R["tests"] = T
    R["minutes"] = round((time.time() - t0) / 60, 1)
    return R
