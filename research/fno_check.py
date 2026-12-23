"""Read-only check of the Night Call recorder on real prices: its signals over the last weeks, and one pretend trade priced end to end. Nothing is ordered."""
import sys, pathlib, datetime as dt, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import angel_data as A
import fno as F


def run(D):
    R = dict(signals={}, sessions={}, trades=[])
    try:
        api = A.login(); rows = F._rows()
        for key, name, tok, ix, exch in F.INDEX:
            B = F.candles(api, ix, tok, "FIVE_MINUTE", "2026-09-16 09:15", "2026-12-23 15:30")
            days = sorted({b[0][:10] for b in B}); r = {d: F.signal([b for b in B if b[0][:10] <= d], d) for d in days}
            R["sessions"][key] = [len(B), days[0] if days else None, days[-1] if days else None, sum(v is None for v in r.values())]
            R["signals"][key] = [d for d in days if r[d]]
            spot = [b for b in B if b[0][:16] < "2026-12-22T15:00"][-1][4]
            o = F.pick(rows, key, exch, spot, "2026-12-22")
            p = F.at(F.candles(api, exch, o["token"], "ONE_MINUTE", "2026-12-22 15:00", "2026-12-22 15:30"), "2026-12-22", "15:01", "15:30")
            t = dict(o, day="2026-12-22", buy=p); t["ok"] = p and F.finish(api, t, dt.datetime(2026, 12, 23, 16, 0, tzinfo=F.IST)); t["spot"] = spot; R["trades"].append(t)
    except Exception as e:
        R["error"] = A.scrub(f"{type(e).__name__}: {e}")
    return R
