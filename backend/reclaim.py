"""9:15 High Reclaim Breakout (5-minute), the rules and the trade replay. Pure functions, no network.

Setup, in order, on one trading day:
  1. The 9:15 candle gives a reference high and a reference volume.
  2. Price then stays below that high for at least MIN_BELOW candles (closes at or under it) while volume stays quiet:
     the average volume of those candles is at most QUIET_RATIO times the 9:15 candle volume.
  3. The first close above the 9:15 high triggers, if that candle is a strong green candle (closes in the top 30% of its range,
     body at least half the range), its volume is at least VOL_MULT times the quiet-phase average and the biggest since the open,
     and it closes above a rising day VWAP.
  4. Only candles that start before 10:30 can trigger, and only the first close above the 9:15 high counts.
  5. Between the 9:15 candle and the trigger no candle may trade below the 9:15 low or above the 9:15 high (wicks count), and the
     9:15 candle must close above the previous day's close.
  6. Entry filters (added 22 Dec 2026): the entry price is at least MIN_ENTRY rupees and UP_MIN to UP_MAX percent above the previous
     day's close, and the trigger volume is under VOL_MAX times the quiet-phase average. They were picked from about 2,000 combinations
     tried on the June to December 2026 replay, so that replay flatters them. The Live record is the real test.
Trade plan: entry at the next candle open, stop at the low of the trigger candle, target RR times the stop distance, any open trade
is closed at the open of the 15:05 candle. Costs are charged as a flat percentage of the entry price.
Liquidity floor: the stock's average daily traded value over the previous sessions must be at least MIN_VALUE_CR crore rupees.
A candle is a tuple (time "YYYY-MM-DD HH:MM", open, high, low, close, volume) in IST.
Educational use only."""
import statistics

VERSION = 3   # bumped whenever the rules change, so old history is rebuilt

P = dict(
    rr=2.0,
    window_end="10:30",     # candles that START before this time can trigger
    min_below=3,
    quiet_ratio=0.6,
    vol_mult=2.0,
    need_max_vol=True,
    min_close_pos=0.7,
    min_body=0.5,
    need_vwap=True,
    vwap_up=True,
    max_dip=0.0,            # 0 = off
    hold_low=True,          # no candle before the trigger trades below the 9:15 low
    low_tol=0.0,            # percent below the 9:15 low that is still accepted
    hold_high=True,         # no candle before the trigger trades above the 9:15 high (wicks count)
    high_tol=0.0,           # percent above the 9:15 high that is still accepted
    first_up=True,          # the 9:15 candle closes above the previous day's close
    min_price=50.0,
    eod="15:05",            # first candle starting at or after this time closes any open trade at its open
    cost_pct=0.10,          # round trip, percent of the entry price
    min_entry=500.0,        # entry filters, see entry_ok(): lowest entry price
    up_min=1.5,             # entry at least this many percent above the previous close
    up_max=3.0,             # and less than this many percent above it
    vol_max=8.0,            # trigger volume must stay under this multiple of the quiet-phase average
    min_value_cr=1.0,       # average daily traded value floor, crore rupees
    liq_days=20,
    liq_min_days=5,
)

RULES = [
    "The 9:15 candle sets the reference high and volume.",
    "At least 3 later candles close at or below that high, and their average volume is at most 0.6 times the 9:15 candle volume.",
    "The first close above the 9:15 high triggers, if it is a strong green candle: closes in the top 30% of its range, body at least half of its range.",
    "Its volume is at least 2 times but under 8 times the quiet-phase average, and the biggest since the open (the 9:15 candle excluded).",
    "It closes above the day VWAP, and the VWAP is higher than 3 candles earlier.",
    "Between the 9:15 candle and the trigger, no candle trades below the 9:15 low or above the 9:15 high, wicks included.",
    "The 9:15 candle closes above the previous day's close.",
    "Only candles starting before 10:30 can trigger.",
    "At entry the share price is at least ₹500 and 1.5% to 3% above the previous day's close.",
    "Average daily traded value over the previous 20 sessions at least ₹1 crore.",
    "Entry at the next candle open, stop at the trigger candle low, target 2 times the stop distance, open trades closed at the 15:05 open.",
]


def hm(t):
    return t[11:16]


def day_signal(bars, p=None, prev_close=None):
    """The first valid trigger of one day, or None. bars: that day's candles in time order, the first one the 9:15 candle."""
    p = {**P, **(p or {})}
    if not bars or hm(bars[0][0]) != "09:15":
        return None
    _, o0, h0, l0, c0, v0 = bars[0]
    if p["first_up"] and (prev_close is None or c0 <= prev_close):
        return None
    first_hi, first_vol = h0, v0
    hi_max = h0
    q_sum, q_cnt, q_max, dip_low = 0.0, 0, 0.0, l0
    min_close = c0
    broke = False
    cum_pv = (h0 + l0 + c0) / 3 * v0
    cum_v = v0
    vw = [cum_pv / cum_v if cum_v > 0 else (h0 + l0 + c0) / 3]
    for i in range(1, len(bars)):
        t, o, h, l, c, v = bars[i]
        tp = (h + l + c) / 3
        cum_pv += tp * v
        cum_v += v
        vwap = cum_pv / cum_v if cum_v > 0 else tp
        vw.append(vwap)
        hh = hm(t)
        if not broke and q_cnt >= p["min_below"] and hh < p["window_end"] and hh < p["eod"]:
            q_avg = q_sum / q_cnt
            quiet_ok = q_avg <= first_vol * p["quiet_ratio"]
            low_ok = not p["hold_low"] or dip_low >= l0 * (1 - p["low_tol"] / 100)
            high_ok = not p["hold_high"] or hi_max <= first_hi * (1 + p["high_tol"] / 100)
            dip_ok = p["max_dip"] <= 0 or (first_hi - dip_low) / first_hi * 100 <= p["max_dip"]
            rng = h - l
            close_pos = (c - l) / rng if rng > 0 else 0.0
            body = (c - o) / rng if rng > 0 else 0.0
            strong = c > o and close_pos >= p["min_close_pos"] and body >= p["min_body"]
            spike = q_avg > 0 and v >= q_avg * p["vol_mult"] and (not p["need_max_vol"] or v > q_max)
            vwap_ok = (not p["need_vwap"] or c > vwap) and (not p["vwap_up"] or (len(vw) >= 4 and vwap > vw[-4]))
            if quiet_ok and dip_ok and low_ok and high_ok and c > first_hi and strong and spike and vwap_ok and c >= p["min_price"]:
                return dict(i=i, t=t, o=o, h=h, l=l, c=c, v=v, first_hi=first_hi, first_vol=first_vol,
                            q_avg=q_avg, vol_x=(v / q_avg if q_avg > 0 else None), vwap=vwap,
                            low0=l0, o0=o0, c0=c0, dip_low=dip_low, min_close=min_close, hi_max=hi_max)
        min_close = min(min_close, c)
        if c > first_hi:
            broke = True
        elif not broke:
            q_sum += v
            q_cnt += 1
            q_max = max(q_max, v)
        dip_low = min(dip_low, l)
        hi_max = max(hi_max, h)
    return None


def day_dead(bars, p=None, prev_close=None):
    """True when no trigger is possible any more today because a condition on the candles before the trigger already failed:
    the 9:15 close is not above yesterday's close, or a candle before the first close above the 9:15 high traded outside the 9:15 range."""
    p = {**P, **(p or {})}
    if not bars or hm(bars[0][0]) != "09:15":
        return False
    _, _, h0, l0, c0, _ = bars[0]
    if p["first_up"] and prev_close is not None and c0 <= prev_close:
        return True
    for b in bars[1:]:
        if b[4] > h0:
            return False
        if p["hold_high"] and b[2] > h0 * (1 + p["high_tol"] / 100):
            return True
        if p["hold_low"] and b[3] < l0 * (1 - p["low_tol"] / 100):
            return True
    return False


def broke_above(bars):
    """True once any candle after 9:15 has closed above the 9:15 high."""
    if not bars or hm(bars[0][0]) != "09:15":
        return False
    return any(b[4] > bars[0][2] for b in bars[1:])


def simulate(bars, sig, p=None, final=True):
    """Replay one trade from a trigger. Returns a trade dict, 'gap' when the next open is already at or under the stop, or None when no candle follows.
    With final=False a trade that has neither hit its stop nor its target yet comes back as how='open', marked at the last close."""
    p = {**P, **(p or {})}
    i = sig["i"]
    if i + 1 >= len(bars):
        return None
    entry = bars[i + 1][1]
    stop = sig["l"]
    if entry <= stop:
        return "gap"
    risk = entry - stop
    target = entry + p["rr"] * risk
    exit_px, exit_t, how = None, None, None
    for j in range(i + 1, len(bars)):
        t, o, h, l, c, v = bars[j]
        if hm(t) >= p["eod"]:
            exit_px, exit_t, how = o, t, "eod"
            break
        if j > i + 1:
            if o <= stop:
                exit_px, exit_t, how = o, t, "stop"
                break
            if o >= target:
                exit_px, exit_t, how = o, t, "target"
                break
        if l <= stop:
            exit_px, exit_t, how = stop, t, "stop"
            break
        if h >= target:
            exit_px, exit_t, how = target, t, "target"
            break
    if exit_px is None:
        exit_px, exit_t, how = bars[-1][4], bars[-1][0], ("eod" if final else "open")
    r_gross = (exit_px - entry) / risk
    cost_r = p["cost_pct"] / 100 * entry / risk
    return dict(entry=entry, stop=stop, target=target, risk_pct=risk / entry * 100, exit=exit_px, exit_t=exit_t, how=how,
                r_gross=r_gross, r=r_gross - cost_r, entry_t=bars[i + 1][0])


def entry_ok(entry, prev_close, vol_x, p=None):
    """The entry filters: price floor, distance above the previous close and a cap on the trigger volume."""
    p = {**P, **(p or {})}
    if not entry or not prev_close or vol_x is None:
        return False
    up = round((entry / prev_close - 1) * 100, 6)
    return entry >= p["min_entry"] and p["up_min"] <= up < p["up_max"] and vol_x < p["vol_max"]


def by_day(candles):
    days = {}
    for c in candles:
        days.setdefault(c[0][:10], []).append(c)
    for d in days:
        days[d].sort(key=lambda x: x[0])
    return days


def traded_value_cr(bars):
    return sum(b[4] * b[5] for b in bars) / 1e7


def liquid(past_values, p=None):
    """Average of the last liq_days daily traded values (crore) is at least the floor. Needs liq_min_days of history."""
    p = {**P, **(p or {})}
    h = past_values[-p["liq_days"]:]
    return len(h) >= p["liq_min_days"] and sum(h) / len(h) >= p["min_value_cr"]


def trades_for_stock(sym, candles, start, p=None):
    """Every trade of one stock from the start date on. Candles before the start only feed the liquidity average.
    Returns (trades, gap_skips, avg_value_cr_last_days)."""
    p = {**P, **(p or {})}
    days = by_day(candles)
    keys = sorted(days)
    vals, out, gaps = [], [], 0
    prev_close = None
    for d in keys:
        bars = days[d]
        if d >= start and liquid(vals, p):
            sig = day_signal(bars, p, prev_close)
            nxt = bars[sig["i"] + 1][1] if sig and sig["i"] + 1 < len(bars) else None
            if sig and entry_ok(nxt, prev_close, sig["vol_x"], p):
                r = simulate(bars, sig, p)
                if r == "gap":
                    gaps += 1
                elif r:
                    out.append(dict(s=sym, d=d, sig_t=hm(sig["t"]), vol_x=sig["vol_x"], **r))
        vals.append(traded_value_cr(bars))
        prev_close = bars[-1][4]
    last = vals[-p["liq_days"]:]
    return out, gaps, (sum(last) / len(last) if last else 0.0)


def pack(t):
    """A trade as a short list, for the saved trade file."""
    return [t["s"], t["d"], t["sig_t"], round(t["entry"], 2), round(t["stop"], 2), round(t["target"], 2), hm(t["exit_t"]), round(t["exit"], 2),
            t["how"], round(t["r"], 3), round(t["risk_pct"], 2), round(t["vol_x"], 2) if t.get("vol_x") is not None else None]


def unpack(a):
    return dict(s=a[0], d=a[1], sig_t=a[2], entry=a[3], stop=a[4], target=a[5], exit_t=a[6], exit=a[7], how=a[8], r=a[9], risk_pct=a[10], vol_x=a[11])


def stats(rs):
    """Summary of a list of net R results."""
    n = len(rs)
    if not n:
        return dict(n=0)
    w = [x for x in rs if x > 0]
    l = [x for x in rs if x <= 0]
    return dict(n=n, win=round(len(w) / n * 100, 1), avg=round(sum(rs) / n, 3), med=round(statistics.median(rs), 3),
                avg_win=round(sum(w) / len(w), 2) if w else None, avg_loss=round(sum(l) / len(l), 2) if l else None,
                pf=round(sum(w) / -sum(l), 2) if l and sum(l) < 0 else None, total=round(sum(rs), 1))


def summarise(trades):
    """Everything the Results Lab page shows, from unpacked trades (dicts)."""
    ts = sorted(trades, key=lambda t: (t["d"], t["sig_t"], t["s"]))
    rs = [t["r"] for t in ts]
    out = dict(all=stats(rs))
    months = {}
    for t in ts:
        months.setdefault(t["d"][:7], []).append(t["r"])
    out["months"] = [dict(m=k, **stats(v)) for k, v in sorted(months.items())]
    out["exits"] = [dict(k=k, **stats([t["r"] for t in ts if t["how"] == k])) for k in ("target", "stop", "eod") if any(t["how"] == k for t in ts)]
    buckets = [("09:35-09:59", "09:35", "10:00"), ("10:00-10:29", "10:00", "10:30")]
    out["times"] = [dict(k=n, **stats([t["r"] for t in ts if a <= t["sig_t"] < b])) for n, a, b in buckets]
    risks = [("Stop under 1%", 0, 1), ("Stop 1% to 2%", 1, 2), ("Stop 2% and wider", 2, 1e9)]
    out["risks"] = [dict(k=n, **stats([t["r"] for t in ts if a <= t["risk_pct"] < b])) for n, a, b in risks]
    cum, eq, peak, dd = 0.0, [], 0.0, 0.0
    for t in ts:
        cum += t["r"]
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
        eq.append([t["d"], round(cum, 2)])
    if len(eq) > 300:
        step = len(eq) / 300
        eq = [eq[int(i * step)] for i in range(300)] + [eq[-1]]
    out["curve"] = eq
    out["max_dd"] = round(dd, 1)
    half = len(ts) // 2
    if half >= 10:
        out["halves"] = [dict(k="First half", start=ts[0]["d"], end=ts[half - 1]["d"], **stats(rs[:half])),
                         dict(k="Second half", start=ts[half]["d"], end=ts[-1]["d"], **stats(rs[half:]))]
    out["days"] = len({t["d"] for t in ts})
    out["stocks"] = len({t["s"] for t in ts})
    return out
