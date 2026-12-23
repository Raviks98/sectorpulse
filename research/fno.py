"""Night Call, live record with real option prices. Paper only: this file reads prices and never places, changes or cancels an order.

At 15:00 it checks four indices. For each signal it notes the at the money call of the nearest expiry after the next session and the price it could be bought at.
The next session it notes what the same option could be sold for at 9:15 and at 9:20. Results are for one lot after Zerodha charges.
Run by the Market loop every 5 minutes; it logs in only when there is something to do. Saves docs/data/fno_live.json.
Prices: the live quote (seller's price to buy, buyer's price to sell) when it runs on time; otherwise the option's own 1-minute candle of that minute, so a late run loses nothing.
Angel One keeps candles only for contracts that have not expired. Secrets come only from the environment. Educational use only."""
import datetime as dt
import json
import pathlib
import sys
import time

import angel_data as A

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
IST = A.IST
MOVE, TOP, DAYS = .4, .85, 14
#        key           name on the page     index token  its exchange  option exchange
INDEX = (("NIFTY", "NIFTY", "99926000", "NSE", "NFO"), ("SENSEX", "SENSEX", "99919000", "BSE", "BFO"),
         ("BANKNIFTY", "BANK NIFTY", "99926009", "NSE", "NFO"), ("MIDCPNIFTY", "MIDCAP SELECT", "99926074", "NSE", "NFO"))
# weekdays the market is closed. 2027 is the expected list, NSE had not published its own by 23 Dec 2026. Only used to choose the expiry.
HOLIDAYS = {"2026-12-25", "2027-01-26", "2027-03-10", "2027-03-22", "2027-03-26", "2027-04-14", "2027-04-15", "2027-04-19", "2027-05-17", "2027-06-16", "2027-10-29"}
D = dt.date.fromisoformat


def next_session(day):
    d = D(day) + dt.timedelta(days=1)
    while d.weekday() > 4 or d.isoformat() in HOLIDAYS:
        d += dt.timedelta(days=1)
    return d


def signal(bars, day):
    """bars: 5-minute index candles [time, open, high, low, close, volume] of the last weeks up to `day`. True, False, or None when the data is not complete."""
    S = {}
    for b in bars:
        if "09:15" <= b[0][11:16] < "15:30":
            S.setdefault(b[0][:10], []).append(b)
    past = [S[d] for d in sorted(S) if d < day and S[d][0][0][11:16] < "10:00"]              # a session that starts later is a special one, such as Muhurat
    now = [b for b in S.get(day, []) if b[0][11:16] < "15:00"]
    if len(past) < DAYS + 1 or not now or now[0][0][11:16] != "09:15" or now[-1][0][11:16] != "14:55":
        return None
    hi, lo, cl = lambda x: max(b[2] for b in x), lambda x: min(b[3] for b in x), lambda x: x[-1][4]
    tr = [max(hi(b) - lo(b), abs(hi(b) - cl(a)), abs(lo(b) - cl(a))) for a, b in zip(past[-DAYS - 1:], past[-DAYS:])]
    c, h, l = cl(now), hi(now), lo(now)
    return h > l and c - cl(past[-1]) >= MOVE * sum(tr) / DAYS and (c - l) / (h - l) >= TOP


def pick(rows, key, exch, spot, day):
    """The at the money call of the nearest expiry that lies after the next session."""
    after, C = next_session(day), []
    for r in rows:
        if r.get("name") == key and r.get("exch_seg") == exch and r.get("instrumenttype") == "OPTIDX" and str(r.get("symbol", "")).endswith("CE"):
            e = dt.datetime.strptime(r["expiry"].title(), "%d%b%Y").date()
            if e > after:
                C.append((e, abs(float(r["strike"]) / 100 - spot), float(r["strike"]) / 100, r))
    if not C:
        return None
    e, _, k, r = min(C, key=lambda x: x[:3])
    return dict(token=str(r["token"]), exch=exch, strike=k, expiry=e.isoformat(), lot=int(r["lotsize"]))


def charges(buy, sell, lot, exch):
    """Zerodha, one lot in and out: brokerage, exchange, SEBI, GST, stamp duty and STT (rates of 23 Dec 2026)."""
    b, s = buy * lot, sell * lot
    fee = 40 + (b + s) * (.0003553 if exch == "NFO" else .000325) + (b + s) * 1e-6
    return fee * 1.18 + b * .00003 + s * .0015


def candles(api, exch, token, step, frm, to, sleep=time.sleep):
    for wait in (.5, 3, 6):
        sleep(wait)
        try:
            r = api.getCandleData(dict(exchange=exch, symboltoken=token, interval=step, fromdate=frm, todate=to))
        except Exception as e:
            print("night call: candles,", type(e).__name__)
            continue
        if r and r.get("status"):
            return r.get("data") or []
    return []


def quote(api, exch, token, side, sleep=time.sleep):
    """The price one lot could really trade at now: side "sell" is the lowest seller, "buy" the highest buyer. None when there is none."""
    try:
        sleep(.5)
        f = (((api.getMarketData("FULL", {exch: [token]}) or {}).get("data") or {}).get("fetched") or [{}])[0]
        p = float((((f.get("depth") or {}).get(side) or [{}])[0]).get("price") or 0)
        return p if p > 0 else None
    except Exception as e:
        print("night call: quote,", type(e).__name__)


def at(C, day, hm, late):
    """Opening price of the first candle of the option in [hm, late)."""
    return next((float(b[1]) for b in C if b[0][:10] == day and hm <= b[0][11:16] < late), None)


def todo(st, now):
    """(check for signals now, open trades that can be finished now)"""
    day, hm = now.date().isoformat(), now.strftime("%H:%M")
    if now.weekday() > 4:
        return False, []
    return st.get("checked") != day and hm >= "15:00", [t for t in st["open"] if t["day"] < day and hm >= "09:20"]


def finish(api, t, now, sleep=time.sleep):
    """Notes the 9:15 and 9:20 prices of the first session after the buy. True when both are there."""
    day, hm = now.date().isoformat(), now.strftime("%H:%M")
    C = [b for b in candles(api, t["exch"], t["token"], "ONE_MINUTE", t["day"] + " 15:30", f"{day} {hm}", sleep) if b[0][:10] > t["day"] and "09:15" <= b[0][11:16] < "15:30"]
    days = sorted({b[0][:10] for b in C if b[0][11:16] < "10:00"})
    if not days:
        return False
    d = days[0]
    a, b = at(C, d, "09:15", "09:20"), None
    if d == day and hm < "09:22":
        b = quote(api, t["exch"], t["token"], "buy", sleep)
        t["src920"] = "quote" if b else None
    if b is None:
        b, t["src920"] = at(C, d, "09:20", "15:30"), "candle"
    if a is None or b is None:
        return False
    r = lambda p: round((p - t["buy"]) * t["lot"] - charges(t["buy"], p, t["lot"], t["exch"]), 2)
    t.update(sold=d, p915=a, p920=b, r915=r(a), r920=r(b))
    return True


def step(st, now, api, rows, sleep=time.sleep):
    """One run. api() logs in and rows() loads the contract list, both only when needed. Returns True when something changed."""
    check, due = todo(st, now)
    if not check and not due:
        return False
    day, hm, box, change = now.date().isoformat(), now.strftime("%H:%M"), api(), False
    for t in due:
        if finish(box, t, now, sleep):
            st["open"].remove(t)
            st["closed"].append(t)
            change = True
        elif (now.date() - D(t["day"])).days > 12:                                      # the contract is gone and no price came
            st["open"].remove(t)
            change = True
    if check:
        done, got = st.get("part") if (st.get("part") or {}).get("day") == day else dict(day=day, keys=[]), None
        for key, name, token, ix, exch in INDEX:
            if key in done["keys"]:
                continue
            B = candles(box, ix, token, "FIVE_MINUTE", f"{D(day) - dt.timedelta(days=45)} 09:15", f"{day} {min(hm, '15:30')}", sleep)
            s = signal(B, day)
            if s is None:
                print("night call:", key, "has no complete prices")
                if B and B[-1][0][:10] < day and hm >= "15:10":                             # no trading today
                    done["keys"].append(key)
                    change = True
                continue
            if s:
                spot = [b for b in B if b[0][:10] == day and b[0][11:16] < "15:00"][-1][4]
                got = got or rows()
                o = pick(got, key, exch, spot, day)
                if not o:
                    print("night call:", key, "contract not found")
                    continue
                p, src = (quote(box, exch, o["token"], "sell", sleep), "quote") if "15:00" <= hm < "15:04" else (None, None)
                if p is None:
                    p, src = at(candles(box, exch, o["token"], "ONE_MINUTE", day + " 15:00", f"{day} {min(hm, '15:30')}", sleep), day, "15:01", "15:30"), "candle"
                if p is None:
                    continue
                st["open"].append(dict(o, day=day, key=key, opt=f"{name} {o['strike']:g} CE, {D(o['expiry']).strftime('%d %b')}", buy=p, src=src, index=spot))
            done["keys"].append(key)
            change = True
        if len(done["keys"]) == len(INDEX):
            st["checked"] = day
            st.pop("part", None)
        else:
            st["part"] = done
    if change:
        total = lambda k: round(sum(t[k] for t in st["closed"]), 2)
        st["summary"] = dict(trades=len(st["closed"]), t915=total("r915"), t920=total("r920"), total=total("r915"))
        st["pending"] = [t["key"] for t in st["open"] if t["day"] == day]
        st["generated"] = now.strftime("%d %b %Y, %H:%M IST")
    return change


def _rows():
    import requests
    return requests.get(A.SCRIP, timeout=90).json()


def main():
    now, path = dt.datetime.now(IST), OUT / "fno_live.json"
    st = json.loads(path.read_text()) if path.exists() else dict(ver=1, started=now.date().isoformat(), open=[], closed=[], summary={})
    if not A.enabled():
        return print("night call: no Angel One access")
    if step(st, now, A.login, _rows):
        path.write_text(json.dumps(st, separators=(",", ":")))
        print("night call: saved,", len(st["open"]), "open,", len(st["closed"]), "closed")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:                                                              # nothing here may stop the Market loop
        print("night call skipped:", A.scrub(f"{type(e).__name__}: {e}"))
        sys.exit(1)
