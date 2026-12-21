"""Sell-side lab: a wider search for any short rule that survives costs. A test only; nothing here is on the dashboard.

Built like the buy-side lab: rules are ranked on the TRAIN days (first 60%), checked on the TEST days, and the market-week filter is one of the things tried.
New compared with the first sell-side test:
  signals  : stretched up (as before), failed breakout (went up, then gave most of it back and sits under VWAP), thin-volume gap-up, gap-up that fades under the open
             and VWAP, and a stock extended above VWAP with fresh momentum.
  times    : entry at 9:30, 9:45, 10:15, 11:15 or 12:15; cover at 12:15, 13:15 or 15:15 (at least 30 minutes after entry).
  regimes  : any day, strong week, weak week, gap-up market day, market already up today (every limit worked out on train days only).
Fair-play rules fixed before the run:
  * The last 20 days are LOCKED. They are used only once, for the rules that already pass on train and open-test days.
  * A rule SURVIVES only if: train trades >= 400, train avg >= 0.10% after costs, train day-level t >= 1.5, open-test trades >= 150, open-test avg >= 0.10%, open-test profit factor >= 1.1.
  * Luck check: the same sweep is repeated 3 times with the stocks shuffled inside each day (the link between signal and result is cut). Survivors found there are pure luck.
  * Market-level check: the equal-weight basket of the eligible stocks, shorted, for the same times and regimes (a Nifty futures style idea).
Costs 0.18% round trip. Input dhan_out5/abcd_5m.parquet. Output docs/data/short_lab.json. Educational use only. Past results do not promise future results.
"""
import datetime as dt
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import intraday_lab as L  # noqa: E402
import regime_lab as RL  # noqa: E402

EXITS = (36, 48, 72)
MIN_GAP_BARS = 6
LOCK_DAYS = 20
NULL_RUNS = 3
CRIT = dict(n_train=400, mean_train=0.10, t_train=1.5, n_test=150, mean_test=0.10, pf_test=1.1)


def hm(k):
    m = 555 + 5 * k
    return f"{m // 60}:{m % 60:02d}"


def dstats(x, di, D):
    """Trade list x (fractions after costs), day index di. Day-level t because trades of one day move together."""
    n = len(x)
    if n == 0:
        return None
    cnt = np.bincount(di, minlength=D)
    sm = np.bincount(di, weights=x, minlength=D)
    ok = cnt > 0
    dm = sm[ok] / cnt[ok]
    t = None
    if len(dm) > 2 and dm.std(ddof=1) > 0:
        t = float(dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))))
    w, l = x[x > 0].sum(), -x[x < 0].sum()
    return dict(n=int(n), days=int(ok.sum()), mean=float(x.mean() * 100), t=t, pf=float(w / l) if l > 0 else None, win=float((x > 0).mean() * 100))


def rd(s):
    if s is None:
        return None
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}


def evaluate(net, mask, sets, D):
    out = {}
    for nm, ds in sets.items():
        si, di = np.nonzero(mask & ds[None, :])
        out[nm] = dstats(net[si, di], di, D)
    return out


def passes(tr, te):
    return bool(tr and te and tr["n"] >= CRIT["n_train"] and tr["mean"] >= CRIT["mean_train"] and (tr["t"] or 0) >= CRIT["t_train"]
                and te["n"] >= CRIT["n_test"] and te["mean"] >= CRIT["mean_test"] and (te["pf"] or 0) >= CRIT["pf_test"])


def signals(F, zhi):
    z, gap, pos, vw, mom, rv = F["z"], F["gap"], F["pos"], F["vwap"], F["mom"], F["rvol"]
    out = []
    with np.errstate(invalid="ignore"):
        for a in (0.5, 1.0, 1.5):
            out.append((f"stretched up: up {a} unit or more since the open", z >= a))
        for a in (1.0, 1.5):
            for b in (0.5, 0.3):
                out.append((f"failed breakout: peak {a} unit or more, back to the lower {int(b * 100)}% of the range, under VWAP", (zhi >= a) & (pos <= b) & (vw <= 0)))
        for g in (0.01, 0.02):
            for r in (0.8, 1.2):
                out.append((f"thin gap-up: gap {g * 100:g}% or more, volume {r}x or less of usual", (gap >= g) & (rv <= r)))
        for g in (0.01, 0.02):
            out.append((f"gap-up fade: gap {g * 100:g}% or more, now under the open and VWAP", (gap >= g) & (z <= 0) & (vw <= 0)))
        for v in (0.01, 0.02):
            for m in (0.005, 0.01):
                out.append((f"extended: {v * 100:g}% or more above VWAP with a {m * 100:g}% move in the last 30 minutes", (vw >= v) & (mom >= m)))
    return out


def shuffle_within_days(net, el, rng):
    out = net.copy()
    for d in range(net.shape[1]):
        idx = np.nonzero(el[:, d])[0]
        if len(idx) > 1:
            out[idx, d] = net[rng.permutation(idx), d]
    return out


def day_sets(D, cut):
    tr = np.zeros(D, bool)
    tr[:cut] = True
    lock_from = max(cut, D - LOCK_DAYS)
    te = np.zeros(D, bool)
    te[cut:lock_from] = True
    lk = np.zeros(D, bool)
    lk[lock_from:] = True
    return tr, te, lk, lock_from


def main():
    t0 = time.time()
    f = L.DATA / "abcd_5m.parquet"
    if not f.exists():
        print("no data file", f)
        sys.exit(1)
    df = pd.read_parquet(f)
    syms, days, A = L.build(df)
    del df
    valid, avgval, prevc, dvol, cumv = L.prepare(syms, days, A)
    D = len(days)
    cut = int(D * L.TRAIN_SHARE)
    tr, te, lk, lock_from = day_sets(D, cut)
    sets_fit = {"train": tr, "test": te}
    sets_all = {"train": tr, "test": te, "locked": lk}
    o0 = A["o"][:, :, 0]
    rng = np.random.default_rng(7)
    rows, basket_rows = [], []
    null_pass = [0] * NULL_RUNS
    tested = 0
    combos = []
    for j in L.JS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F = L.features(A, valid, avgval, prevc, dvol, cumv, j)
            hi = np.nanmax(A["h"][:, :, :j], axis=2)
            zhi = (hi / o0 - 1) / dvol
            s, _ = RL.market_series(F, A, {}, days, j)
        up_w, dn_w, _, _ = RL.regime_masks(s["trend5"], tr)
        up_g = RL.regime_masks(s["gap"], tr)[0]
        up_i = RL.regime_masks(s["intraday"], tr)[0]
        regs = [("any day", np.ones(D, bool)), ("strong week", up_w), ("weak week", dn_w), ("gap-up market day", up_g), ("market already up today", up_i)]
        sigs = signals(F, zhi)
        for ex in EXITS:
            if ex < j + MIN_GAP_BARS:
                continue
            with np.errstate(invalid="ignore"):
                fwd = A["o"][:, :, ex] / A["o"][:, :, j] - 1
            el = F["elig"] & np.isfinite(fwd)
            net = -fwd - L.COST
            net = np.where(el, net, np.nan)
            for sname, sm in sigs:
                base = el & sm
                for rname, rg in regs:
                    mask = base & rg[None, :]
                    tested += 1
                    r = evaluate(net, mask, sets_fit, D)
                    if r["train"] and r["train"]["n"] >= 200:
                        rows.append(dict(j=j, ex=ex, signal=sname, regime=rname, train=r["train"], test=r["test"], ok=passes(r["train"], r["test"])))
                        combos.append((len(rows) - 1, mask, net))
            # market-level: the equal-weight basket of eligible stocks, shorted
            bk = np.nanmean(np.where(el, net, np.nan), axis=0)
            for rname, rg in regs:
                out = {}
                for nm, ds in sets_all.items():
                    sel = ds & rg & np.isfinite(bk)
                    x = bk[sel]
                    if len(x) > 2:
                        out[nm] = dict(days=int(len(x)), mean=float(x.mean() * 100), t=float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if x.std(ddof=1) > 0 else None,
                                       win=float((x > 0).mean() * 100))
                basket_rows.append(dict(j=j, ex=ex, regime=rname, **{k: out.get(k) for k in ("train", "test", "locked")}))
            # luck check: the same sweep with the stocks shuffled inside each day
            for k in range(NULL_RUNS):
                nn = shuffle_within_days(net, el, rng)
                for sname, sm in sigs:
                    base = el & sm
                    for rname, rg in regs:
                        r = evaluate(nn, base & rg[None, :], sets_fit, D)
                        if passes(r["train"], r["test"]):
                            null_pass[k] += 1
        print("entry", hm(j), "done", int(time.time() - t0), "s", flush=True)

    # locked days: looked at once, only for the rules that already pass on train and open-test days
    surv = []
    for i, mask, net in combos:
        rw = rows[i]
        if rw["ok"]:
            lkst = evaluate(net, mask, {"locked": lk}, D)["locked"]
            rw["locked"] = lkst
            surv.append(rw)
    combos.clear()

    def fmt(rw):
        return dict(entry=hm(rw["j"]), cover=hm(rw["ex"]), signal=rw["signal"], regime=rw["regime"], train=rd(rw["train"]), test=rd(rw["test"]), locked=rd(rw.get("locked")))

    top = sorted([r for r in rows if r["train"] and (r["train"]["t"] or -9) > 0], key=lambda r: -(r["train"]["t"] or 0))[:15]
    both = sum(1 for r in rows if r["train"]["mean"] > 0 and r["test"] and r["test"]["mean"] > 0)
    bsel = [b for b in basket_rows if b["train"] and b["test"] and b["train"]["mean"] > 0.1 and b["test"]["mean"] > 0.1]
    res = dict(generated=dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).strftime("%d %b %Y, %H:%M IST"),
               first=str(days[0])[:10], last=str(days[-1])[:10], train_to=str(days[cut - 1])[:10], test_from=str(days[cut])[:10], locked_from=str(days[lock_from])[:10],
               days=dict(train=int(tr.sum()), test=int(te.sum()), locked=int(lk.sum())), cost_pct=L.COST * 100, criteria=CRIT,
               tested=dict(combinations=tested, with_enough_trades=len(rows), positive_on_train_and_test=both, survivors=len(surv), luck_check_survivors_per_run=null_pass),
               survivors=[fmt(r) for r in sorted(surv, key=lambda r: -r["test"]["mean"])],
               best_on_train=[fmt(r) for r in top],
               basket=dict(note="Equal-weight basket of the eligible stocks, shorted; one value per day; 0.18% costs.", passing=[dict(entry=hm(b["j"]), cover=hm(b["ex"]), regime=b["regime"],
                           train=rd(b["train"]), test=rd(b["test"]), locked=rd(b["locked"])) for b in bsel],
                           all_count=len(basket_rows)),
               note="Rules were ranked on train days only. Many rules were tried, so a few look good by chance; the luck check shows how many. In-sample research, not a forecast.")
    (L.OUT / "short_lab.json").write_text(json.dumps(res, separators=(",", ":"), default=float))
    print("tested", tested, "enough trades", len(rows), "positive both", both, "survivors", len(surv), "luck-check survivors per run", null_pass)
    for r in surv[:20]:
        print("SURVIVOR", hm(r["j"]), hm(r["ex"]), r["regime"], "|", r["signal"], "| train", rd(r["train"]), "| test", rd(r["test"]), "| locked", rd(r.get("locked")))
    for b in bsel[:10]:
        print("BASKET", hm(b["j"]), hm(b["ex"]), b["regime"], rd(b["train"]), rd(b["test"]), rd(b["locked"]))
    print(int(time.time() - t0), "s")


if __name__ == "__main__":
    main()
