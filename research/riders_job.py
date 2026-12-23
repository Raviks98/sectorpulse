"""Run the dashboard's own Results Riders engine on the full history, and check that the short live window finds the same signals."""
import datetime as dt, json, pathlib
import pandas as pd
import riders as R

P = pathlib.Path("/tmp/m5/nse")


def run(D):
    x = pd.concat([pd.read_parquet(f) for f in sorted(P.glob("day_*.parquet"))], ignore_index=True)
    acts, rows = json.loads((P / "ca.json").read_text()), json.loads((P / "board.json").read_text())
    ren = R.renames((P / "symbolchange.csv").read_text(encoding="latin1"))
    W = R.table(x, acts, ren)
    X = R.events(W, R.meetings(rows, ren, W))
    rep = R.replay(W, X)
    now = dt.datetime.now(R.IST)
    rep.update(generated=now.strftime("%d %b %Y, %H:%M IST"), ts=int(now.timestamp()))
    # the live path: short table, moved forward in steps, against the long one
    ix, full = W["c"].index, R.signals(X)
    days = sorted(x.d.unique())
    def cut(end):
        k = [d for d in days if d <= end][-330:]
        return x[x.d.isin(k)]
    near = lambda end: [b for b in rows if abs((pd.to_datetime(b["bm_date"], format="%d-%b-%Y", errors="coerce") - end).days) <= 30]
    ends = [ix[i] for i in range(len(ix) - 100, len(ix), 3)] + [ix[-1]]
    st, same, diff = None, 0, []
    for e in ends:
        w = R.table(cut(e), acts, ren)
        st = R.advance(st, w, near(e), ren, now)
        t = ix.get_loc(e); a = {W["c"].columns[z.j] for z in full.get(t, [])}; b = {p["symbol"] for p in st["pending"]}
        same += len(a & b)
        if a != b: diff.append((str(e.date()), sorted(a - b), sorted(b - a)))
    t0 = ix.get_loc(ends[0])
    ref = R.blank(str(ends[0].date())); ref["pending"] = [dict(symbol=W["c"].columns[z.j], signal=ref["started"], close=0, x=z.x, dr=z.dr, near=0) for z in full.get(t0, [])]
    for t in range(t0 + 1, len(ix)):
        R.step(ref, W, t, full)
    key = lambda s: sorted((c["symbol"], c["entry_date"], c["exit_date"], c["pct"]) for c in s["closed"])
    return dict(replay=rep, live=dict(signals_same=same, different=diff, value_live=R.worth(st), value_ref=R.worth(ref), closed_live=len(st["closed"]), closed_ref=len(ref["closed"]), closed_equal=key(st) == key(ref),
                                      only_live=[c for c in key(st) if c not in key(ref)][:8], only_ref=[c for c in key(ref) if c not in key(st)][:8]), state={k: st[k] for k in ("coming", "recent", "summary", "missed", "pending", "positions")})
