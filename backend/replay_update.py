"""Keeps the open trades of the Results Lab replays up to date: each is closed on the day its own rule says, at that day's open.

Session by session from where the replay (or the last update) stopped, never at today's price. No new trades are added and the
summary numbers of the replay stay as they were. Shares of a trade closed here are estimated: one place of the final account.
  python backend/replay_update.py      run after riders.py"""
import datetime as dt
import json

import pandas as pd

import calm
import monthly as M
import riders as R

OUT = R.OUT
SETS = (("riders", 20), ("monthly", 10), ("calm", 10))


def roll(res, W, kind, slots, funds):
    """Moves res (one replay file) over the new sessions. Returns how many trades were closed."""
    ix, cols = W["c"].index, W["c"].columns
    done = pd.Timestamp(res.get("rolled") or res["summary"]["end"])
    if not res["open"] or done >= ix[-1]:
        return 0
    if done < ix[0]:
        raise RuntimeError(f"{kind}: the replay ended before the downloaded files start")
    place, n = res["summary"]["final"] / slots, 0
    for p in res["open"]:                                             # bring the price to today's basis after a bonus or split
        d = pd.Timestamp(p.get("basis") or done)
        if p["symbol"] in cols and d in ix:
            f = float(W["adj"].at[d, p["symbol"]])
            p.update(entry=round(p["entry"] * f, 2), last=round(p["last"] * f, 2))
        p["basis"] = str(ix[-1].date())
    for t in range(ix.searchsorted(done, side="right"), len(ix)):
        day, keep = ix[t], []
        for p in res["open"]:
            s = p["symbol"]
            at = lambda k: float(W[k].at[day, s]) if s in cols else float("nan")
            o, r = at("o"), at("r")
            locked = o > 0 and at("h") == at("l") and r < -.018
            if p["go"] and o > 0 and not locked:
                qty = int(place // p["entry"]) or 1
                got, paid = qty * o * (1 - R.COST / 2), qty * p["entry"] * (1 + R.COST / 2)
                res["trades"].insert(0, dict(symbol=s, signal=p["entry_date"], entry_date=p["entry_date"], entry=p["entry"], qty=qty, exit_date=str(day.date()), exit=round(o, 2),
                                             reason="ma50" if kind == "riders" else "rank", pnl=round(got - paid - R.FEE, 2), pct=round((got / paid - 1) * 100, 2),
                                             days=int(((ix > pd.Timestamp(p["entry_date"])) & (ix <= day)).sum()), after_replay=True))
                n += 1
                continue
            c = at("cf")
            if c > 0:
                p["last"], p["pct"] = round(c, 2), round((c / p["entry"] - 1) * 100, 1)
                if kind == "riders":
                    p["go"] = bool(p["go"] or c < at("ma50"))
            keep.append(p)
        res["open"] = keep
        if kind != "riders" and M.month_end(ix, t) and (kind != "calm" or calm.market(W, t)):
            K = (M if kind == "monthly" else calm).ranking(W, t, funds)
            if K:
                pos = {cols[j]: k for k, j in enumerate(K)}
                for p in res["open"]:
                    p["go"] = pos.get(p["symbol"], 9999) >= 60
    res["rolled"] = str(ix[-1].date())
    return n


def main():
    now = dt.datetime.now(R.IST)
    today = now.date() if now.hour >= 17 else now.date() - dt.timedelta(days=1)
    files = {k: R.load(OUT / f"{k}_replay.json") for k, _ in SETS}
    if not any(v and v["open"] for v in files.values()):
        return
    x, _, acts, ch = R.download(today)
    W = R.table(x, acts, R.renames(ch))
    funds = M.fund_names(W["c"].index[-1].date())
    for kind, slots in SETS:
        res = files[kind]
        if not res:
            continue
        before = res.get("rolled")
        n = roll(res, W, kind, slots, funds)
        if res.get("rolled") != before:
            (OUT / f"{kind}_replay.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
        print(kind, "replay: up to", res.get("rolled"), "closed", n, "open", len(res["open"]), "to sell", [p["symbol"] for p in res["open"] if p["go"]])


if __name__ == "__main__":
    main()
