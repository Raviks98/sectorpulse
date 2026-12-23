"""Download the official NSE files once and keep them in the run cache (/tmp/m5/nse): every traded stock with delivery (delisted names included), corporate actions,
result filing times, insider (PIT) trades, bulk deals, participant open interest, index closes. Resumable: finished pieces are not fetched again."""
import concurrent.futures as cf
import datetime as dt
import io, json, pathlib, threading, time, zipfile
import pandas as pd
import requests

A = "https://nsearchives.nseindia.com/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"}
P = pathlib.Path("/tmp/m5/nse")
T0 = time.time()
LIMIT = 70 * 60
loc = threading.local()


def ses():
    if not hasattr(loc, "s"):
        loc.s = requests.Session(); loc.s.headers.update(UA)
    return loc.s


def grab(url, **k):
    """bytes, or None for not there. Raises after four failed tries."""
    err = None
    for n in range(4):
        try:
            r = ses().get(url, timeout=30, **k)
            if r.status_code == 404:
                return None
            if r.status_code == 200:
                b = r.content
                if b[:2] == b"PK":
                    z = zipfile.ZipFile(io.BytesIO(b)); b = z.read(z.namelist()[0])
                return b
            err = r.status_code
        except Exception as e:
            err = repr(e)[:80]
        time.sleep(1.5 * (n + 1))
    raise RuntimeError(f"{err} {url[-60:]}")


def day(d):
    """one session: sym, series, o,h,l,c, pc, qty, val (crore), trades, deliv qty"""
    keep = ("EQ", "BE", "BZ", "SM", "ST")
    if d >= dt.date(2020, 1, 1):
        b = grab(A + f"products/content/sec_bhavdata_full_{d:%d%m%Y}.csv")
        if b is None or b[:9].lower() == b"<!doctype":
            return None
        x = pd.read_csv(io.BytesIO(b), skipinitialspace=True)
        x.columns = [c.strip() for c in x.columns]
        x = x[x.SERIES.astype(str).str.strip().isin(keep)]
        n = lambda c: pd.to_numeric(x[c], errors="coerce")
        out = pd.DataFrame(dict(sym=x.SYMBOL.astype(str).str.strip(), ser=x.SERIES.astype(str).str.strip(), o=n("OPEN_PRICE"), h=n("HIGH_PRICE"), l=n("LOW_PRICE"), c=n("CLOSE_PRICE"), pc=n("PREV_CLOSE"),
                                qty=n("TTL_TRD_QNTY"), val=n("TURNOVER_LACS") / 100, tr=n("NO_OF_TRADES"), dq=n("DELIV_QTY")))
    else:
        b = grab(A + f"content/historical/EQUITIES/{d:%Y}/{d:%b}/cm{d:%d%b%Y}bhav.csv.zip".replace(f"/{d:%b}/cm{d:%d%b%Y}", f"/{d:%b}".upper() + f"/cm{d:%d%b%Y}".upper().replace("CM", "cm", 1)))
        if b is None or b[:9].lower() == b"<!doctype":
            return None
        x = pd.read_csv(io.BytesIO(b)); x = x[x.SERIES.isin(keep)]
        out = pd.DataFrame(dict(sym=x.SYMBOL, ser=x.SERIES, o=x.OPEN, h=x.HIGH, l=x.LOW, c=x.CLOSE, pc=x.PREVCLOSE, qty=x.TOTTRDQTY, val=x.TOTTRDVAL / 1e7, tr=x.TOTALTRADES))
        m = grab(A + f"archives/equities/mto/MTO_{d:%d%m%Y}.DAT")
        if m:
            rows = [r.split(",") for r in m.decode("latin1").splitlines() if r.startswith("20,")]
            q = pd.DataFrame([(r[2].strip(), r[3].strip(), float(r[5])) for r in rows if len(r) >= 7], columns=["sym", "ser", "dq"])
            out = out.merge(q, on=["sym", "ser"], how="left")
        else:
            out["dq"] = float("nan")
    out.insert(0, "d", pd.Timestamp(d))
    return out


def poi(d):
    b = grab(A + f"content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv")
    if not b:
        return None
    for line in b.decode("latin1").splitlines():
        p = [q.strip().strip('"') for q in line.split(",")]
        if p[0].upper() == "FII":
            return [str(d)] + [float(v or 0) for v in p[1:13]]
    return None


def idx(d):
    b = grab(A + f"content/indices/ind_close_all_{d:%d%m%Y}.csv")
    if not b or b[:1] == b"<":
        return None
    x = pd.read_csv(io.BytesIO(b)); x.columns = [c.strip() for c in x.columns]
    x = x[x["Index Name"].str.strip().isin(["Nifty 50", "Nifty 500", "Nifty Smallcap 250", "NIFTY SMALLCAP 250", "India VIX", "INDIA VIX"])]
    n = lambda v: pd.to_numeric(v, errors="coerce")
    return pd.DataFrame(dict(d=pd.Timestamp(d), name=x["Index Name"].str.strip().str.lower(), o=n(x["Open Index Value"]), c=n(x["Closing Index Value"]), pe=n(x["P/E"])))


def many(f, items, workers, tag, R):
    out, bad = {}, []
    with cf.ThreadPoolExecutor(workers) as ex:
        fu = {ex.submit(f, i): i for i in items}
        for q in cf.as_completed(fu):
            try:
                out[fu[q]] = q.result()
            except Exception as e:
                bad.append((str(fu[q]), str(e)[:120]))
    R[tag] = dict(asked=len(items), got=sum(v is not None for v in out.values()), failed=len(bad), examples=bad[:4], minutes=round((time.time() - T0) / 60, 1))
    print(tag, R[tag], flush=True)
    return out, bad


def windows(a, b, n):
    while a <= b:
        yield (a, min(a + dt.timedelta(days=n - 1), b)); a += dt.timedelta(days=n)


def api(path, ref):
    def f(w):
        b = grab("https://www.nseindia.com/api/" + path.format(a=f"{w[0]:%d-%m-%Y}", b=f"{w[1]:%d-%m-%Y}"), headers={"Referer": "https://www.nseindia.com/" + ref, "Accept": "application/json"})
        j = json.loads(b) if b else []
        return j.get("data", []) if isinstance(j, dict) else j
    return f


def run(D):
    P.mkdir(parents=True, exist_ok=True)
    R = {}
    end = dt.date(2026, 12, 22)
    for y in range(2017, 2027):
        f = P / f"day_{y}.parquet"
        if f.exists():
            R[f"day_{y}"] = "had it"; continue
        if time.time() - T0 > LIMIT:
            break
        ds = [d.date() for d in pd.bdate_range(f"{y}-01-01", min(end, dt.date(y, 12, 31)))]
        o, bad = many(day, ds, 6, f"day_{y}", R)
        x = pd.concat([v for v in o.values() if v is not None], ignore_index=True)
        R[f"day_{y}"].update(rows=len(x), stocks=int(x.sym.nunique()), sessions=int(x.d.nunique()), deliv=round(float(x.dq.notna().mean()), 3))
        if len(bad) <= 3:
            x.to_parquet(f)
    ds = [d.date() for d in pd.bdate_range("2017-01-02", end)]
    if not (P / "poi.parquet").exists():
        o, _ = many(poi, ds, 6, "poi", R)
        pd.DataFrame([v for v in o.values() if v], columns=["d", "fil", "fis", "fsl", "fss", "icl", "ipl", "ics", "ips", "scl", "spl", "scs", "sps"]).to_parquet(P / "poi.parquet")
    if not (P / "idx.parquet").exists():
        o, _ = many(idx, ds, 6, "idx", R)
        pd.concat([v for v in o.values() if v is not None], ignore_index=True).to_parquet(P / "idx.parquet")
    b = grab(A + "content/equities/symbolchange.csv")
    if b:
        (P / "symbolchange.csv").write_bytes(b); R["symbolchange"] = b[:200].decode("latin1")
    a0 = dt.date(2017, 1, 1)
    J = dict(results=("corporates-financial-results?index=equities&period=Quarterly&from_date={a}&to_date={b}", "companies-listing/corporate-filings-financial-results", 7),
             pit=("corporates-pit?index=equities&from_date={a}&to_date={b}", "companies-listing/corporate-filings-insider-trading", 7),
             ca=("corporates-corporateActions?index=equities&from_date={a}&to_date={b}", "companies-listing/corporate-filings-actions", 30),
             bulk=("historicalOR/bulk-block-short-deals?optionType=bulk_deals&from={a}&to={b}", "report-detail/display-bulk-and-block-deals", 7))
    for k, (path, ref, n) in J.items():
        f = P / f"{k}.json"
        if f.exists():
            R[k] = "had it"; continue
        if time.time() - T0 > LIMIT:
            break
        o, bad = many(api(path, ref), list(windows(a0, end, n)), 3, k, R)
        rows = [r for w in sorted(o) for r in (o[w] or [])]
        R[k].update(rows=len(rows), most_in_one_window=max((len(v or []) for v in o.values()), default=0),
                    by_year={y: sum(len(v or []) for w, v in o.items() if w[0].year == y) for y in range(2017, 2027)}, sample=rows[len(rows) // 2] if rows else None)
        if len(bad) <= 5:
            f.write_text(json.dumps(rows))
    R["files"] = {q.name: q.stat().st_size for q in sorted(P.iterdir())}
    return R
