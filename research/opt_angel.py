"""Read-only check: does Angel One give index option prices? Market data only. No order function is used, nothing about the account is saved."""
import sys, pathlib, datetime as dt, time
import requests
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
import angel_data as A

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def run(D):
    R = dict(at=dt.datetime.now(IST).strftime("%d %b %Y %H:%M"), names={}, steps=[])
    try:
        t0 = time.time(); rows = requests.get(A.SCRIP, timeout=120).json(); R["steps"].append(f"list {len(rows)} in {time.time()-t0:.0f}s")
        api = A.login(); R["steps"].append("login ok")
        today = dt.datetime.now(IST).date()
        for name, exch, step in (("NIFTY", "NFO", 50), ("MIDCPNIFTY", "NFO", 25), ("BANKNIFTY", "NFO", 100), ("SENSEX", "BFO", 100)):
            o = {}
            X = [r for r in rows if r.get("name") == name and r.get("exch_seg") == exch and r.get("instrumenttype") == "OPTIDX" and str(r.get("symbol", "")).endswith("CE")]
            for r in X: r["_e"] = dt.datetime.strptime(r["expiry"].title(), "%d%b%Y").date(); r["_k"] = float(r["strike"]) / 100
            ex = sorted({r["_e"] for r in X if r["_e"] >= today}); o["expiries"] = [str(e) for e in ex[:4]]; o["lot"] = sorted({r["lotsize"] for r in X})
            if not ex: R["names"][name] = o; continue
            ix = next((r for r in rows if r.get("instrumenttype") == "AMXIDX" and r.get("name") == name), None); o["index_symbol"] = ix and (ix["symbol"], ix["exch_seg"], ix["token"])
            spot = None
            if ix:
                q = api.getMarketData("FULL", {ix["exch_seg"]: [ix["token"]]}); f = ((q or {}).get("data") or {}).get("fetched") or []
                spot = f and f[0].get("ltp"); o["spot"] = spot
            if spot:
                for e in ex[:2]:
                    c = min((r for r in X if r["_e"] == e), key=lambda r: abs(r["_k"] - spot)); time.sleep(1.2)
                    q = api.getMarketData("FULL", {exch: [c["token"]]}); f = ((q or {}).get("data") or {}).get("fetched") or [{}]; f = f[0]; dp = f.get("depth") or {}
                    z = dict(symbol=c["symbol"], strike=c["_k"], ltp=f.get("ltp"), open=f.get("open"), vol=f.get("tradeVolume"), oi=f.get("opnInterest"), t=f.get("exchFeedTime"), buy=(dp.get("buy") or [])[:1], sell=(dp.get("sell") or [])[:1])
                    for d in ("2026-12-23", "2026-12-22"):
                        time.sleep(1.2)
                        h = api.getCandleData(dict(exchange=exch, symboltoken=c["token"], interval="ONE_MINUTE", fromdate=d + " 09:15", todate=d + " 15:30"))
                        k = (h or {}).get("data") or []; z[d] = dict(n=len(k), first=k[:2], three=[b for b in k if b[0][11:16] in ("15:00", "15:01", "09:20")], msg=(h or {}).get("message"))
                    o["opt_" + str(e)] = z
            R["names"][name] = o
    except Exception as e:
        R["error"] = A.scrub(f"{type(e).__name__}: {e}")
    return R
