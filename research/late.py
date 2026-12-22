"""Question of 22 Dec 2026: what is left of the Dawn Auction trades when they are bought after 9:15 instead of in the auction?
Same trades as the frozen rule (weak market, leaders, 5 deepest a day), same exits, 0.2% costs. Real one-minute prices from Angel One, read-only.
Entries fixed before looking: auction; 9:15 minute, average price; 9:15 minute, worst price; open of 9:16, 9:17, 9:20, 9:30; and a limit at the opening price left from 9:16 to 9:30.
A trade already at or above its target when it would be bought is skipped."""
import json, pathlib, sys, time
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(1, str(ROOT.parent / "backend"))
import frozen, probe

NAMES = ("auction", "915 average", "915 worst", "916", "917", "920", "930", "limit at open")


def minutes(api, tok, day, pc):
    import angel_data as A
    last = "none"
    for w in (0, 2, 6):
        time.sleep(w)
        pc.wait()
        try:
            r = api.getCandleData(dict(exchange="NSE", symboltoken=tok, interval="ONE_MINUTE", fromdate=f"{day} 09:15", todate=f"{day} 15:30"))
        except Exception as e:
            last = A.scrub(e)[:60]
            pc.slow()
            continue
        if r and r.get("status"):
            pc.ok()
            return [[str(x[0])[11:16]] + [float(v) for v in x[1:6]] for x in (r.get("data") or []) if str(x[0])[:10] == str(day)]
        last = A.scrub(f"{(r or {}).get('message')}")[:60]
        pc.slow()
    raise RuntimeError(last)


def entries(b, goal):
    """{name: (price, index of the first candle after buying)}"""
    t = [x[0] for x in b]
    e = {"auction": (b[0][1], 0), "915 average": (float(np.mean(b[0][1:5])), 1), "915 worst": (b[0][2], 1)}
    for n, h in (("916", "09:16"), ("917", "09:17"), ("920", "09:20"), ("930", "09:30")):
        i = next((k for k, x in enumerate(t) if x >= h), None)
        if i is not None:
            e[n] = (b[i][1], i)
    for k in range(1, len(b)):
        if t[k] > "09:30" or b[k][2] >= goal:
            break
        if b[k][3] <= b[0][1]:
            e["limit at open"] = (min(b[0][1], b[k][1]), k + 1)
            break
    return e


def run(D):
    import angel_data as A, reclaim_data as RD
    G = frozen.base(D)
    P = probe.pick(G[G["lead"] & G.weak], "neg")
    uni, api, pc = RD.load_universe(), A.login(), RD.Pacer(base=0.4, top=2.0)
    rows, err = [], {}
    for r in P.sort_values("day", ascending=False).itertuples():
        d = r.day.date()
        if r.sym not in uni:
            err["not in the stock list"] = err.get("not in the stock list", 0) + 1
            continue
        try:
            b = minutes(api, uni[r.sym], d, pc)
        except Exception as e:
            err[str(e)] = err.get(str(e), 0) + 1
            continue
        if len(b) < 200 or b[0][0] != "09:15":
            err["no or thin minute prices"] = err.get("no or thin minute prices", 0) + 1
            continue
        k = b[0][1] / r.o
        k = 1.0 if abs(k - 1) < .03 else k
        goal = r.pc * k
        q = dict(day=str(d), sym=r.sym, gap=round((r.o / r.pc - 1) * 100, 2), odiff=round((b[0][1] / k / r.o - 1) * 100, 3), first=[[x[0]] + x[1:5] for x in b[:16]], goal=round(goal, 2), last=b[-1][4], daily=round(float(r.fill) - .2, 2))
        for n, (px, i) in entries(b, goal).items():
            if px >= goal or i >= len(b):
                q[n] = "skip"
                continue
            hit = any(x[2] >= goal for x in b[i:])
            q[n] = [round(px, 2), round(((goal if hit else b[-1][4]) / px - 1) * 100 - .2, 3), round((b[-1][4] / px - 1) * 100 - .2, 3), int(hit)]
        rows.append(q)
    out = dict(picked=len(P), used=len(rows), errors=err, table={})
    for nm, f in (("to 2022", lambda d: d < "2023"), ("2023 on", lambda d: d >= "2023"), ("last year", lambda d: d >= "2025-12-18")):
        Q = [q for q in rows if f(q["day"])]
        for n in NAMES:
            for j, ex in ((1, "target or day end"), (2, "day end")):
                x = np.array([q[n][j] for q in Q if isinstance(q.get(n), list)])
                if len(x) > 4:
                    out["table"][f"{nm} | {n} | {ex}"] = dict(n=len(x), of=len(Q), skip=sum(q.get(n) == "skip" for q in Q), win=round(float((x > 0).mean() * 100), 1), avg=round(float(x.mean()), 2), med=round(float(np.median(x)), 2),
                                                               pf=round(float(x[x > 0].sum() / max(1e-9, -x[x <= 0].sum())), 2), tot=round(float(x.sum()), 1))
    out["rows"] = rows
    print(json.dumps(out["table"]), err)
    return out
