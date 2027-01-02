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
