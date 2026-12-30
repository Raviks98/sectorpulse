"""NSE's own end of day file (bhavcopy), used when Yahoo has not yet got the last day's prices.

add(frames, last) takes {symbol: Yahoo daily bars} and puts in every market day after the newest Yahoo day, up to `last`.
Read only, no login. Returns (frames, days added)."""
import csv
import datetime as dt
import io
import time

import pandas as pd

import market_day

URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{:%d%m%Y}.csv"
HD = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", "Accept": "text/csv,*/*", "Referer": "https://www.nseindia.com/"}
COLS = dict(open="OPEN_PRICE", high="HIGH_PRICE", low="LOW_PRICE", close="CLOSE_PRICE", volume="TTL_TRD_QNTY", prev="PREV_CLOSE")
JUMP = 0.03          # NSE's previous close this far from Yahoo's: a split or a bonus, the older prices are brought to the new scale


def parse(text, day):
    """{symbol: {open, high, low, close, volume, prev}} for the ordinary shares of that day; {} when the file is not that day's."""
    out = {}
    for row in csv.DictReader(io.StringIO(text), skipinitialspace=True):
        r = {(k or "").strip(): (v or "").strip() for k, v in row.items()}
        if r.get("SERIES") not in ("EQ", "BE", "BZ"):
            continue
        try:
            if dt.datetime.strptime(r["DATE1"], "%d-%b-%Y").date() != day:
                return {}
            out[r["SYMBOL"]] = {k: float(r[c]) for k, c in COLS.items()}
        except (KeyError, ValueError):
            continue
    return out


def download(day, tries=3):
    for k in range(tries):
        try:
            try:
                from curl_cffi import requests as web
                d = web.get(URL.format(day), headers=HD, impersonate="chrome", timeout=40)
            except ImportError:
                import requests as web
                d = web.get(URL.format(day), headers=HD, timeout=40)
            if d.status_code == 200:
                rows = parse(d.text, day)
                if len(rows) > 500:
                    return rows
            print("bhavcopy", day, "not available, answer", d.status_code, flush=True)
        except Exception as e:
            print("bhavcopy", day, "failed:", type(e).__name__, flush=True)
        if k + 1 < tries:
            time.sleep(5)
    return {}


def clean(x):
    """The same bars with plain dates as their index, one row a day."""
    ix = pd.DatetimeIndex(x.index)
    ix = (ix.tz_localize(None) if ix.tz is not None else ix).normalize()
    x = x.set_axis(ix)
    return x[~x.index.duplicated(keep="last")]


def add(frames, last, get=download):
    frames = {s: clean(x) for s, x in frames.items()}
    ends = [x.index[-1].date() for x in frames.values() if len(x)]
    if not ends:
        return frames, []
    common = max(set(ends), key=ends.count)                  # the day up to which Yahoo has most stocks
    day, before, added = common, common, []
    while day < last:
        day += dt.timedelta(days=1)
        if not market_day.is_open(day):
            continue
        rows = get(day)
        if not rows:
            if day == last:
                return frames, []
            continue                                         # an exchange holiday that is not in the list
        at, prior = pd.Timestamp(day), pd.Timestamp(before)
        for s, x in frames.items():
            r = rows.get(s)
            old = x[x.index < at]
            if not r or not len(old) or old.index[-1] != prior:    # a stock with a gap is left as it is
                continue
            have = float(old["close"].iloc[-1])
            if have > 0 and r["prev"] > 0 and abs(r["prev"] / have - 1) > JUMP:
                k = r["prev"] / have
                old = old.assign(**{c: old[c] * k for c in ("open", "high", "low", "close")}, volume=old["volume"] / k)
            new = pd.DataFrame([{c: r[c] for c in ("open", "high", "low", "close", "volume")}], index=[at])
            frames[s] = pd.concat([old, new])
        before = day
        added.append(day)
    return frames, added
