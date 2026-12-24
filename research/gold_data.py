"""Gold and silver, 15-minute bars since 2009 from Dukascopy's public files, plus daily USDINR. Research only."""
import concurrent.futures as cf, datetime as dt, lzma, pathlib, struct, time
import numpy as np, pandas as pd, requests
DIR = pathlib.Path("/tmp/m5/gold")
URL = "https://datafeed.dukascopy.com/datafeed/{s}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"


def day(ses, s, d):
    for k in range(4):
        try:
            r = ses.get(URL.format(s=s, y=d.year, m=d.month - 1, d=d.day), timeout=20)
            if r.status_code == 404: return d, []
            if r.status_code == 200:
                if not r.content: return d, []
                raw = lzma.decompress(r.content); t0 = pd.Timestamp(d, tz="UTC")
                a = np.array([struct.unpack(">5if", raw[i:i + 24]) for i in range(0, len(raw) - 23, 24)])
                a = a[a[:, 5] > 0]
                if not len(a): return d, []
                f = pd.DataFrame(dict(o=a[:, 1], h=a[:, 4], l=a[:, 3], c=a[:, 2]) , index=t0 + pd.to_timedelta(a[:, 0], unit="s")) / 1000
                g = f.resample("15min").agg(dict(o="first", h="max", l="min", c="last")).dropna()
                return d, [g]
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return d, None


def fetch(s, end, stop):
    DIR.mkdir(parents=True, exist_ok=True); p = DIR / f"{s}.parquet"; q = DIR / f"{s}_days.txt"
    old = pd.read_parquet(p) if p.exists() else None; done = set(q.read_text().split()) if q.exists() else set()
    days = [d for d in pd.date_range("2009-01-02", end, freq="D") if d.weekday() != 5 and str(d.date()) not in done]
    ses, out, bad = requests.Session(), [], 0; ses.headers["User-Agent"] = "Mozilla/5.0"
    ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16))
    for i in range(0, len(days), 160):
        if time.time() > stop: break
        with cf.ThreadPoolExecutor(12) as ex:
            for d, g in ex.map(lambda x: day(ses, s, x), days[i:i + 160]):
                if g is None: bad += 1; continue
                done.add(str(d.date())); out += g
        if bad > 200: break
    if out:
        x = pd.concat(([old] if old is not None else []) + out).sort_index(); x = x[~x.index.duplicated()]; x.to_parquet(p); old = x
    q.write_text("\n".join(sorted(done)))
    return old, dict(left=len(days) - len(out) if False else sum(str(d.date()) not in done for d in days), failed=bad)
