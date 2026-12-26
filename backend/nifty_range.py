"""How far NIFTY usually moves next: likely range for the next 1, 5 and 20 sessions, a calm or volatile label, and the dates that widen the range.
It says nothing about direction. The numbers were fitted on daily candles of 2009 to 24 Dec 2026. In a separate check (fitted up to August 2021,
tried on September 2021 onwards) the 80% bands held 77 to 83% of the time. Writes docs/data/nifty_range.json."""
import datetime as dt
import json
import math
import pathlib
from zoneinfo import ZoneInfo

import numpy as np

import market_day

IST = ZoneInfo("Asia/Kolkata")
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data" / "nifty_range.json"
COEF = (-0.92262, 0.06786, 0.32316, 0.44346, 1.09465)       # constant, last range, 5-day range, 20-day range (logs), last fall x 10
DAY = (0.602, 0.981, 1.697)                                   # high to low of the next session: 10%, middle, 90%
BAND = {1: (-1.063, 0.062, 1.09), 5: (-2.492, 0.327, 2.658), 20: (-4.39, 1.065, 5.92)}
USUAL_VOL = 15.5                                              # middle of the 20-day yearly volatility since 2000, %
BUDGET = {"2027-02-01"}                                       # by custom; confirm when Parliament's dates are out
NAMES = {"2027-01-26": "Republic Day", "2027-03-10": "Id-ul-Fitr", "2027-03-22": "Holi", "2027-03-26": "Good Friday", "2027-04-14": "Ambedkar Jayanti", "2027-04-15": "Ram Navami",
         "2027-04-19": "Mahavir Jayanti", "2027-05-17": "Bakri Id", "2027-06-16": "Muharram", "2027-10-29": "Diwali Laxmi Pujan"}


def back(day):
    while not market_day.is_open(day):
        day -= dt.timedelta(days=1)
    return day


def events(today, days=60):
    out = []
    for k in range(days + 1):
        d = today + dt.timedelta(days=k)
        s = d.isoformat()
        if s in BUDGET:
            out.append(dict(d=s, k="budget", t="Union Budget (expected date)", n="The day's range is usually about 2.3 times normal"))
        if s in market_day.HOLIDAYS and d.weekday() < 5:
            out.append(dict(d=s, k="holiday", t=f"Market closed, {NAMES.get(s, 'holiday')}", n="The session after a holiday is often a little wider"))
        if d.weekday() == 1:
            e, last = back(d), (d + dt.timedelta(days=7)).month != d.month
            if e >= today:
                out.append(dict(d=e.isoformat(), k="month" if last else "week", t=f"NIFTY {'monthly' if last else 'weekly'} expiry", n=""))
    return sorted(out, key=lambda x: (x["d"], x["k"]))


def build(rows, now):
    """rows: (date, open, high, low, close), oldest first. The unfinished candle of today is left out."""
    if now.time() < dt.time(15, 45):
        rows = [r for r in rows if r[0] < now.date()]
    rows = [r for r in rows if all(v and np.isfinite(v) for v in r[1:])]
    if len(rows) < 30:
        return None
    h, l, c = (np.array([r[i] for r in rows], float) for i in (2, 3, 4))
    pc = c[:-1]
    tr = np.maximum((np.maximum(h[1:], pc) - np.minimum(l[1:], pc)) / pc, .001)
    ret = c[1:] / pc - 1
    f = math.exp(COEF[0] + COEF[1] * math.log(tr[-1]) + COEF[2] * math.log(tr[-5:].mean()) + COEF[3] * math.log(tr[-20:].mean()) + COEF[4] * max(0., -ret[-1]) * 10)
    last, vol = float(c[-1]), float(ret[-20:].std(ddof=1) * math.sqrt(252) * 100)
    return dict(ver=1, date=rows[-1][0].isoformat(), close=round(last, 2), vol=round(vol, 1), usual=USUAL_VOL, state="Volatile" if vol > USUAL_VOL else "Calm",
                day=[round(f * q * 100, 2) for q in DAY], pts=[round(f * q * last) for q in DAY],
                bands=[dict(n=n, lo=round(last * (1 + f * q[0])), mid=round(last * (1 + f * q[1])), hi=round(last * (1 + f * q[2]))) for n, q in BAND.items()],
                events=events(now.date()), updated=now.strftime("%d %b %Y, %H:%M IST"))


def main(yf=None, now=None):
    now = now or dt.datetime.now(IST)
    if yf is None:
        import yfinance as yf
    x = yf.Ticker("^NSEI").history(period="6mo", interval="1d", auto_adjust=False)
    d = build([(i.date(), float(r.Open), float(r.High), float(r.Low), float(r.Close)) for i, r in x.iterrows()], now)
    if d:
        OUT.write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
        print("nifty range:", d["date"], d["state"], d["pts"])
    return d


if __name__ == "__main__":
    main()
