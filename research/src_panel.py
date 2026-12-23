"""Clean daily table from the official NSE files: every stock that traded, adjusted for splits and bonuses, renamed symbols joined."""
import csv, json, pathlib, re
import numpy as np, pandas as pd

P = pathlib.Path("/tmp/m5/nse")
LOCK = pd.Timestamp("2023-01-01")          # nothing on or after this day may be looked at while rules are being chosen


def renames():
    m = {}
    for r in csv.reader(open(P / "symbolchange.csv", encoding="latin1")):
        if len(r) >= 4 and r[1].strip() and r[1].strip() != "OLD SYMBOL":
            m[r[1].strip()] = r[2].strip()
    def last(s, n=0):
        return s if s not in m or n > 6 or m[s] == s else last(m[s], n + 1)
    return {s: last(s) for s in m}


def factor(sub):
    s = re.sub(r"\s+", " ", sub.lower())
    f = 1.0
    for a, b in re.findall(r"bonus[^0-9]*(\d+) ?: ?(\d+)", s):
        a, b = int(a), int(b)
        if a and b:
            f *= b / (a + b)
    m = re.search(r"(?:split|sub-?division|splt).*?(?:rs|re)\.? ?(\d+(?:\.\d+)?).*?(?:to|-) ?(?:rs|re)?\.? ?(\d+(?:\.\d+)?)", s)
    if m and float(m[1]) > float(m[2]) > 0:
        f *= float(m[2]) / float(m[1])
    return f


def build(upto=None, crash=False):
    ren = renames()
    x = pd.concat([pd.read_parquet(f) for f in sorted(P.glob("day_*.parquet")) if upto is None or int(f.stem[4:]) < upto.year], ignore_index=True)
    if upto is not None:
        x = x[x.d < upto]
    g = x.groupby("d").val.sum()                                     # the site repeats the last file on some holidays
    dup = g.index[(g.diff().abs() < 1e-6)]
    x = x[~x.d.isin(dup) & (x.c > 0)]
    x["sym"] = x.sym.map(ren).fillna(x.sym)
    x = x.sort_values("val").drop_duplicates(["d", "sym"], keep="last")
    W = {k: x.pivot(index="d", columns="sym", values=k).astype("float32" if k != "val" else "float64") for k in ("o", "h", "l", "c", "qty", "val", "tr", "dq")}
    W["eq"] = x.assign(e=(x.ser == "EQ")).pivot(index="d", columns="sym", values="e").fillna(False).astype(bool)
    ix, cols = W["c"].index, W["c"].columns
    c, o = W["c"].values.astype(float), W["o"].values.astype(float)
    pc = pd.DataFrame(c).ffill().shift(1).values
    adj, F = np.ones_like(c), {}
    pos = {s: i for i, s in enumerate(cols)}
    used = missed = 0
    for r in json.loads((P / "ca.json").read_text()):
        f = factor(r.get("subject") or "")
        s = ren.get(r["symbol"], r["symbol"])
        if f == 1.0 or s not in pos:
            continue
        d = pd.to_datetime(r["exDate"], format="%d-%b-%Y", errors="coerce")
        if pd.isna(d):
            continue
        t = ix.searchsorted(d)
        if t >= len(ix) or t == 0:
            continue
        g = o[t, pos[s]] / pc[t, pos[s]]
        if g > 0 and 0.7 < g / f < 1.4:
            F[(t, pos[s])] = f; used += 1
        else:
            missed += 1
    gap = o / pc
    odd = 0
    for t, j in np.argwhere((gap < 0.65) | (gap > 1.6)):             # an unexplained jump beyond any price band: demerger or reset, taken out
        if crash and gap[t, j] < 1:                                  # strict version: an unexplained fall is taken as a real loss
            continue
        if (t, j) not in F and t > 0:
            F[(t, j)] = gap[t, j]; odd += 1
    for (t, j), f in F.items():
        adj[:t, j] *= f
    for k in ("o", "h", "l", "c"):
        W[k] = pd.DataFrame(W[k].values * adj, ix, cols)
    W["raw"] = pd.DataFrame(c, ix, cols)
    W["dv"] = W["dq"] * W["raw"] / 1e7                               # delivered value, crore
    W["note"] = dict(sessions=len(ix), stocks=len(cols), splits_used=used, splits_not_matched=missed, odd_gaps=odd, repeated_files=len(dup), first=str(ix[0].date()), last=str(ix[-1].date()),
                     gone_by_end=int((W["c"].iloc[-60:].notna().sum() == 0).sum()))
    return W


def prepare(W):
    c = W["c"]
    cf = c.ffill()
    r = cf.pct_change(fill_method=None).where(c.notna())
    v20 = W["val"].fillna(0).rolling(20).median()
    el = W["eq"] & (v20 >= 5) & (W["raw"] >= 30) & (c.notna().rolling(120).sum() >= 110)
    el1 = el.shift(1).fillna(False).astype(bool)
    W.update(cf=cf, r=r, v20=v20, el=el, ma200=cf.rolling(200, min_periods=150).mean(), hi=cf.rolling(250, min_periods=120).max())
    W["mkt"] = r.clip(-.25, .25).where(el1).mean(axis=1).fillna(0)
    W["mo"] = (W["c"] / W["o"] - 1).clip(-.25, .25).where(el1).mean(axis=1).fillna(0)
    return W


def study(W, ev, holds=(5, 10, 20, 40, 60)):
    """ev: rows (t, j) known at the close of session t. Bought at the open of t+1, valued at the close h sessions later. Excess is over the average eligible stock in the same days."""
    n = len(W["c"])
    o, cf = W["o"].values, W["cf"].values
    lm = np.log1p(W["mkt"].values).cumsum()
    lo = np.log1p(W["mo"].values)
    ev = np.array([(t, j) for t, j in ev if t + 1 < n and o[t + 1, j] > 0], int).reshape(-1, 2)
    out = {}
    if len(ev) < 40:
        return dict(n=len(ev))
    e, j = ev[:, 0] + 1, ev[:, 1]
    mon = pd.DatetimeIndex(W["c"].index[e]).to_period("M")
    yr = W["c"].index[e].year
    for h in holds:
        ok = e + h - 1 < n
        x = e[ok] + h - 1
        a = cf[x, j[ok]] / o[e[ok], j[ok]] - 1
        b = np.exp(lm[x] - lm[e[ok]] + lo[e[ok]]) - 1
        z = pd.Series((a - b) * 100)
        m = z.groupby(np.asarray(mon[ok].astype(str))).mean()
        out[h] = dict(n=int(ok.sum()), ret=round(float(np.mean(a) * 100), 2), exc=round(float(z.mean()), 2), med=round(float(z.median()), 2), win=round(float((a > 0).mean() * 100), 1),
                      t=round(float(m.mean() / (m.std() + 1e-9) * len(m) ** .5), 1), yr={int(y): round(float(z[np.asarray(yr[ok]) == y].mean()), 1) for y in sorted(set(yr[ok]))})
    return out
