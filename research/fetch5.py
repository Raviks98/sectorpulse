"""Real 5-minute candles (Angel One, read-only prices) for the days on which a strong stock opened well below its last close.
Kept in the runner's cache, never committed. Only the period named in stage.json is fetched."""
import datetime as dt, json, os, pathlib, sys, time
import pandas as pd
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "backend"))
STORE = pathlib.Path(os.environ.get("M5", "/tmp/m5")) / "days.json"


def signals(D, floor=-0.5):
    import probe
    G, _, _ = probe.tables(D)
    G = G[(G.rs >= 80) & (G.up > 0) & (G.gap <= floor)]
    return G


def run(D):
    import angel_data as A, reclaim_data as RD
    G = signals(D)
    st = json.loads((ROOT / "stage.json").read_text())
    if st["show"] == "check":
        G = G[G.day > pd.Timestamp("2022-12-31")]
    if st["show"] == "final":
        G = G[G.day >= pd.Timestamp("2025-12-18")]
    STORE.parent.mkdir(parents=True, exist_ok=True)
    have = json.loads(STORE.read_text()) if STORE.exists() else {}
    uni = RD.load_universe()
    todo = [(r.sym, r.day) for r in G.sort_values("gap").itertuples() if f"{r.sym}|{r.day.date()}" not in have and r.sym in uni]
    print("signals", len(G), "saved", len(have), "to fetch", len(todo), "not in the stock list", sum(s not in uni for s in G.sym), flush=True)
    api, pc = A.login(), RD.Pacer(base=0.4, top=2.0)
    t0, bad, err = time.time(), 0, {}
    for n, (s, d) in enumerate(todo):
        if time.time() - t0 > 60 * float(st.get("minutes", 45)):
            break
        try:
            b = RD.candles5(api, uni[s], (d - pd.Timedelta(days=6)).strftime("%Y-%m-%d 09:15"), d.strftime("%Y-%m-%d 15:30"), pc, waits=(0, 2, 6))
            have[f"{s}|{d.date()}"] = [[x[0][5:]] + [round(v, 2) for v in x[1:5]] + [int(x[5])] for x in b if x[0][:10] == str(d.date())] + \
                [["prev"] + [round(v, 2) for v in x[1:5]] + [0] for x in [y for y in b if y[0][:10] < str(d.date())][-1:]]
        except Exception as e:
            bad += 1
            k = A.scrub(e)[:70]
            err[k] = err.get(k, 0) + 1
            if bad == 12 and n < 14:
                break
        if n % 100 == 99:
            STORE.write_text(json.dumps(have))
            print(n + 1, "asked", bad, "failed", round(time.time() - t0), "s", flush=True)
    STORE.write_text(json.dumps(have))
    full = [k for k, v in have.items() if len(v) >= 60]
    yr = {}
    for k in full:
        yr[k.split("|")[1][:4]] = yr.get(k.split("|")[1][:4], 0) + 1
    return dict(signals=len(G), saved=len(have), with_candles=len(full), by_year=yr, failed=bad, errors=err)
