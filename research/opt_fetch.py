"""Real option prices for the index option study: every NIFTY and BANKNIFTY option near the money from NSE's daily files (open, high, low, close as traded),
and one-minute index prices from Angel One. Read only. Kept in the run cache, resumable."""
import datetime as dt, io, json, os, pathlib, sys, time
import numpy as np, pandas as pd
import src_fetch as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
P = pathlib.Path("/tmp/m5/nse")
SY = ("NIFTY", "BANKNIFTY")
N = lambda v: pd.to_numeric(v, errors="coerce")


def day(d):
    if d < dt.date(2024, 7, 8):
        m = f"{d:%b}".upper()
        b = F.grab(F.A + f"content/historical/DERIVATIVES/{d:%Y}/{m}/fo{d:%d}{m}{d:%Y}bhav.csv.zip")
        if b is None or b.lstrip()[:1] == b"<":
            return None
        x = pd.read_csv(io.BytesIO(b), low_memory=False)
        x = x[x.SYMBOL.isin(SY) & x.INSTRUMENT.isin(["FUTIDX", "OPTIDX"])]
        o = pd.DataFrame(dict(sym=x.SYMBOL, typ=x.OPTION_TYP.map(lambda t: {"CE": "C", "PE": "P"}.get(t, "F")), exp=pd.to_datetime(x.EXPIRY_DT, format="%d-%b-%Y"), k=N(x.STRIKE_PR), o=N(x.OPEN), h=N(x.HIGH), l=N(x.LOW), c=N(x.CLOSE), st=N(x.SETTLE_PR), vol=N(x.CONTRACTS), oi=N(x.OPEN_INT)))
        o["lot"] = np.nan
    else:
        b = F.grab(F.A + f"content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip")
        if b is None or b.lstrip()[:1] == b"<":
            return None
        x = pd.read_csv(io.BytesIO(b), low_memory=False)
        x = x[x.TckrSymb.isin(SY) & x.FinInstrmTp.isin(["IDF", "IDO"])]
        o = pd.DataFrame(dict(sym=x.TckrSymb, typ=x.OptnTp.map(lambda t: {"CE": "C", "PE": "P"}.get(t, "F")), exp=pd.to_datetime(x.XpryDt), k=N(x.StrkPric), o=N(x.OpnPric), h=N(x.HghPric), l=N(x.LwPric), c=N(x.ClsPric), st=N(x.SttlmPric), vol=N(x.TtlTradgVol), oi=N(x.OpnIntrst), lot=N(x.NewBrdLotQty)))
    o["d"] = pd.Timestamp(d)
    out = []
    for s, g in o.groupby("sym"):
        f = g[(g.typ == "F") & (g.c > 0)].sort_values("exp")
        if not len(f):
            continue
        u = f.c.iloc[0]
        out += [f, g[(g.typ != "F") & (g.vol > 0) & ((g.k / u - 1).abs() < .07) & (g.exp <= g.d + pd.Timedelta(days=40))]]
    return pd.concat(out) if out else None


def index_minutes(R):
    import angel_data as A, reclaim_data as RD
    api = None
    for s, tok in (("NIFTY", "99926000"), ("BANKNIFTY", "99926009")):
        f = P / f"m1_{s}.parquet"
        if f.exists():
            R[s] = "had it"; continue
        api = api or A.login()
        api = api[0] if isinstance(api, tuple) else api
        pace, rows, bad = RD.Pacer(0.45), [], []
        a = dt.date(2017, 12, 1)
        while a <= dt.date(2026, 12, 23):
            b = min(a + dt.timedelta(days=24), dt.date(2026, 12, 23))
            for w in (0, 4, 12, 30):
                time.sleep(w); pace.wait()
                try:
                    r = api.getCandleData(dict(exchange="NSE", symboltoken=tok, interval="ONE_MINUTE", fromdate=f"{a} 09:15", todate=f"{b} 15:30"))
                    if r and r.get("status"):
                        rows += [RD.norm(x)[:5] for x in (r.get("data") or [])]; pace.ok(); break
                    pace.slow()
                except Exception:
                    pace.slow()
            else:
                bad.append(str(a))
            a = b + dt.timedelta(days=1)
        x = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c"]).drop_duplicates("t"); x["t"] = pd.to_datetime(x.t); x = x.sort_values("t")
        R[s] = dict(rows=len(x), first=str(x.t.min()), last=str(x.t.max()), failed=bad, days_by_year={str(k): int(v) for k, v in x.t.dt.normalize().drop_duplicates().dt.year.value_counts().sort_index().items()}, bars_a_day=float(x.groupby(x.t.dt.normalize()).size().median()) if len(x) else 0)
        if len(bad) <= 3:
            x.to_parquet(f)


def run(D):
    R = {}
    try:
        index_minutes(R)
    except Exception as e:
        R["angel_error"] = type(e).__name__
    end = dt.date(2026, 12, 23)
    for y in range(2018, 2027):
        f = P / f"fo_{y}.parquet"
        if f.exists():
            R[f"fo_{y}"] = "had it"; continue
        if time.time() - F.T0 > 70 * 60:
            break
        o, bad = F.many(day, [d.date() for d in pd.bdate_range(f"{y}-01-01", min(end, dt.date(y, 12, 31)))], 5, f"fo_{y}", R)
        x = pd.concat([v for v in o.values() if v is not None], ignore_index=True)
        R[f"fo_{y}"].update(rows=len(x), sessions=int(x.d.nunique()), lots=x.groupby("sym").lot.agg(["min", "max"]).to_dict() if x.lot.notna().any() else None)
        if len(bad) <= 3:
            x.to_parquet(f)
    return R
