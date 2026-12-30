"""MA Lab: Results Riders with other sell averages and triggers. Research only; changes no rule, record or dashboard file.

close: sell at the next open after a close under the average.  touch: sell the same day when the price reaches yesterday's average.
  python backend/ma_lab.py      writes research/ma_lab.json"""
import datetime as dt
import json
import pathlib

import pandas as pd

import exit_lab as L
import riders as R

OUT = pathlib.Path(__file__).resolve().parents[1] / "research"
LENGTHS = (20, 30, 40, 50, 60, 100)
L.mto = lambda d: None                                                # NSE refuses the old files and every try costs many seconds


def averages(cf):
    for n in LENGTHS:
        yield "sma", n, cf.rolling(n, min_periods=int(n * .6)).mean()
        yield "ema", n, cf.ewm(span=n, adjust=False, min_periods=int(n * .6)).mean()


def touched(st, W, t, ma):
    """Sell what traded down to yesterday's average, at that level or at the open when it opened below."""
    day = W["c"].index[t]
    keep = []
    for p in st["positions"]:
        s = p["symbol"]
        o, low, level = float(W["o"].at[day, s]), float(W["l"].at[day, s]), float(ma[s].iat[t - 1])
        if p["entry_date"] != str(day.date()) and o > 0 and low <= level and not float(W["h"].at[day, s]) == low:
            px = min(o, level)
            got, paid = p["qty"] * px * (1 - R.COST / 2), p["qty"] * p["entry"] * (1 + R.COST / 2)
            st["cash"] += got
            st["closed"].append(dict(symbol=s, entry_date=p["entry_date"], entry=p["entry"], qty=p["qty"], exit_date=str(day.date()), exit=px, reason="touch",
                                     pnl=got - paid - R.FEE, pct=(got / paid - 1) * 100, days=p["days"] + 1))
        else:
            keep.append(p)
    st["positions"] = keep
    st["equity"][-1]["eq"] = round(R.worth(st), 0)


def run(W, sig, t0, ma, trigger, cost):
    R.COST = cost
    V = dict(W, ma50=ma if trigger == "close" else ma * 0)            # with touch the close rule never fires
    st = R.blank(str(W["c"].index[t0 - 1].date()))
    for t in range(t0, len(W["c"])):
        R.step(st, V, t, sig)
        if trigger == "touch":
            touched(st, W, t, ma)
    R.COST = .004
    return st


def lab(W, meet, ren, since, split="2023-01-01"):
    ix = W["c"].index
    sig, t0 = R.signals(R.events(W, R.meetings(meet, ren, W))), int(ix.searchsorted(pd.Timestamp(since)))
    res = []
    for kind, n, ma in averages(W["cf"]):
        for trigger in ("close", "touch"):
            st = run(W, sig, t0, ma, trigger, .004)
            C, E = st["closed"], st["equity"]
            r = dict(name=f"{kind} {n} {trigger}", all=L.brief(C, E), early=L.brief([c for c in C if c["entry_date"] < split], [e for e in E if e["d"] < split]),
                     late=L.brief([c for c in C if c["entry_date"] >= split], [e for e in E if e["d"] >= split]))
            top = sorted((c["pnl"] for c in C), reverse=True)
            r["pnl"], r["pnl_without_best_10"] = round(sum(top)), round(sum(top[10:]))
            r["double_cost"] = L.brief(*(lambda s: (s["closed"], s["equity"]))(run(W, sig, t0, ma, trigger, .008)))
            res.append(r)
            a = r["all"]
            print(f"{r['name']:16s} trades {a['trades']:4d} win {a['win_rate']} pf {a['pf_pct']} per year {a['per_year_pct']} fall {a['max_dd_pct']} | early {r['early']['pf_pct']} late {r['late']['pf_pct']}", flush=True)
    return res


def main():
    now = dt.datetime.now(R.IST)
    W, _, meet, ren, since = L.download(now.date() - dt.timedelta(days=0 if now.hour >= 20 else 1))
    if since is None:
        raise RuntimeError("no delivery data")
    OUT.mkdir(exist_ok=True)
    (OUT / "ma_lab.json").write_text(json.dumps(dict(riders_since=since, results=lab(W, meet, ren, since)), default=float))


if __name__ == "__main__":
    main()
