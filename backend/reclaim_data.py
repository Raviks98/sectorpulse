"""Angel One helpers for the 9:15 reclaim scan: the stock list, paced 5-minute candles and the all-stock price snapshot.
Read-only: it logs in, looks up stock tokens, asks for candles and quotes. It never places, changes or cancels an order.
Secrets come only from the environment (GitHub Actions secrets) and are never saved or printed.
Educational use only."""
import datetime as dt
import json
import pathlib
import time

import angel_data as A

ROOT = pathlib.Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "config" / "reclaim_universe.json"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
SKIP_IN_NAME = ("ETF", "BEES")


class Pacer:
    """Waits between requests. Slows down when Angel One pushes back, speeds up slowly when it does not."""

    def __init__(self, base=0.4, top=4.0, sleep=time.sleep):
        self.base, self.top, self.pause, self.sleep = base, top, base, sleep
        self.slowed = 0

    def wait(self):
        self.sleep(self.pause)

    def slow(self):
        self.slowed += 1
        self.pause = min(self.top, self.pause * 1.6 + 0.2)

    def ok(self):
        self.pause = max(self.base, self.pause * 0.97)


def build_universe(rows):
    """NSE cash-segment stocks (series EQ) from Angel One's instrument list: {symbol: token}. Index funds and ETFs are left out."""
    out = {}
    for r in rows:
        sym = str(r.get("symbol", ""))
        if r.get("exch_seg") != "NSE" or not sym.endswith("-EQ"):
            continue
        s = sym[:-3]
        name = str(r.get("name", "")).upper()
        if any(w in s.upper() or w in name for w in SKIP_IN_NAME):
            continue
        if r.get("token"):
            out[s] = str(r["token"])
    return out


def load_universe(refresh=False, getter=None, path=None):
    path = pathlib.Path(path or UNIVERSE)
    if not refresh:
        try:
            u = json.loads(path.read_text())
            if len(u) > 500:
                return u
        except Exception:
            pass
    u = build_universe((getter or A._download)())
    if len(u) < 500:
        raise RuntimeError("the instrument list looks too short, not saving it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(u, sort_keys=True, separators=(",", ":")))
    return u


def norm(row):
    """[iso time, o, h, l, c, v] -> ('YYYY-MM-DD HH:MM', o, h, l, c, v) in IST, floats."""
    t = str(row[0])
    return (t[:10] + " " + t[11:16], float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]))


def candles5(api, token, frm, to, pacer, sleep=time.sleep, waits=(0, 3, 8, 20)):
    """Five-minute candles for one stock. An empty list means Angel One had none for that range; a failure raises.
    waits: seconds before each try. The live scan passes a short list so one refused stock cannot hold up the round."""
    last = "no answer"
    for wait in waits:
        sleep(wait)
        pacer.wait()
        try:
            r = api.getCandleData(dict(exchange="NSE", symboltoken=token, interval="FIVE_MINUTE", fromdate=frm, todate=to))
        except Exception as e:
            last = A.scrub(f"{type(e).__name__}: {e}")
            pacer.slow()
            continue
        if r and r.get("status"):
            pacer.ok()
            return [norm(x) for x in (r.get("data") or []) if "09:15" <= str(x[0])[11:16] <= "15:25"]
        last = A.scrub(f"{(r or {}).get('message')} {(r or {}).get('errorcode')}")
        pacer.slow()
    raise RuntimeError(last)


def snapshot(api, toks, pacer, sleep=time.sleep):
    """One quote for each stock in {symbol: token}: ltp, day open, high, low, previous close and the day's volume so far.
    Fifty stocks per request. A failed request leaves its stocks out; the caller checks how many came back."""
    inv = {str(t): s for s, t in toks.items()}
    items = list(inv)
    out = {}
    for k in range(0, len(items), 50):
        part = items[k:k + 50]
        for wait in (0, 3, 8):
            sleep(wait)
            pacer.wait()
            try:
                r = api.getMarketData("FULL", {"NSE": part})
            except Exception as e:
                pacer.slow()
                continue
            if r and r.get("status"):
                pacer.ok()
                for x in (r.get("data") or {}).get("fetched") or []:
                    s = inv.get(str(x.get("symbolToken")))
                    if s:
                        out[s] = dict(ltp=x.get("ltp"), open=x.get("open"), high=x.get("high"), low=x.get("low"),
                                      prev=x.get("close"), vol=x.get("tradeVolume"), t=x.get("exchFeedTime") or x.get("exchTradeTime"),
                                      tt=x.get("exchTradeTime"), lc=x.get("lowerCircuit"))
                break
            pacer.slow()
    return out


def limits(api, toks, sleep=time.sleep):
    """Today's official lower price limit and the newest price of a few stocks, asked just before a buy: {symbol: dict(lc, ltp)}. What does not come back is left out."""
    inv, out = {str(t): s for s, t in toks.items()}, {}
    items = list(inv)
    for k in range(0, len(items), 50):
        for wait in (0, 1.2, 1.5):
            sleep(wait)
            try:
                r = api.getMarketData("FULL", {"NSE": items[k:k + 50]})
            except Exception:
                continue
            if r and r.get("status"):
                for x in (r.get("data") or {}).get("fetched") or []:
                    s = inv.get(str(x.get("symbolToken")))
                    if s:
                        out[s] = dict(lc=x.get("lowerCircuit"), ltp=x.get("ltp"))
                break
    return out
