"""Closing prices of the stocks in the plan's own holdings (config/plan.json), from NSE's daily file. Saves docs/data/holdings.json.
Run by "Results Riders evening" on its own, so a failure in the setups does not stop the Portfolio's prices. No order, no login."""
import datetime as dt
import json
import pathlib

import riders as R

ROOT = pathlib.Path(__file__).resolve().parents[1]


def held(plan):
    return sorted({h["sym"] for b in plan["b"] for h in b.get("held", [])})


def latest(syms, today, old, day_file=R.day_file):
    """The newest session up to `today` with a file. A stock missing from it keeps its last price. None when no file is found."""
    for back in range(8):
        d = today - dt.timedelta(days=back)
        x = day_file(d) if d.weekday() < 5 else None
        if x is None:
            continue
        x = x[x.sym.isin(syms) & (x.c > 0)]
        px = {s: v for s, v in (old or {}).get("px", {}).items() if s in syms}
        px.update({r.sym: round(float(r.c), 2) for r in x.itertuples()})
        return dict(date=d.isoformat(), px=px)


def rules():
    """The setups' own month-end choice, so a stock bought from their lists leaves by the same rule as in their records."""
    import calm
    import monthly
    return dict(momentum=(monthly.decide, monthly.month_end), calm=(calm.decide, monthly.month_end))


def exits(W, funds, out=None, plan=None, use=None):
    """After each month-end session since the last look: the held stocks their setup would now sell at the next open.
    Saves docs/data/holdings_exit.json. A stock stays listed until it is taken out of config/plan.json (that is, sold)."""
    out = out or R.OUT
    plan = plan or json.loads((ROOT / "config" / "plan.json").read_text())
    use = use or rules()
    held = {(h["k"], h["sym"]): h for b in plan["b"] for h in b.get("held", [])}
    path, ix = out / "holdings_exit.json", W["c"].index
    st = R.load(path) or dict(checked=None, sell=[])
    sell = {(x["k"], x["sym"]): x for x in st["sell"] if (x["k"], x["sym"]) in held}
    for t in range(len(ix)):
        day = str(ix[t].date())
        if st["checked"] and day <= st["checked"]:
            continue
        for k, (decide, month_end) in use.items():
            mine = [h for (a, _), h in held.items() if a == k and h["e"] <= day]
            if not mine or not month_end(ix, t):
                continue
            rec = dict(positions=[dict(symbol=h["sym"]) for h in mine], pending=[])
            decide(rec, W, t, funds)
            for h, p in zip(mine, rec["positions"]):
                if p.get("go") and (k, h["sym"]) not in sell:
                    c = float(W["raw"].at[ix[t], h["sym"]]) if h["sym"] in W["raw"].columns else float("nan")
                    sell[(k, h["sym"])] = dict(k=k, sym=h["sym"], date=day, close=round(c, 2) if c == c else None, entry=h["p"], qty=h["n"])
    res = dict(checked=str(ix[-1].date()), sell=list(sell.values()))
    path.write_text(json.dumps(res, separators=(",", ":")))
    print("holdings:", len(res["sell"]), "to sell, checked to", res["checked"])
    return res


def main():
    path = R.OUT / "holdings.json"
    old = R.load(path)
    res = latest(held(json.loads((ROOT / "config" / "plan.json").read_text())), dt.datetime.now(R.IST).date(), old)
    if res is None:
        raise SystemExit("holdings: no NSE file found")
    if res != old:
        path.write_text(json.dumps(res, separators=(",", ":")))
    print("holdings:", res["date"], len(res["px"]), "prices")


if __name__ == "__main__":
    main()
