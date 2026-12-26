"""Is a stock in its lower circuit? A stock that is locked there has no buyers, so what is bought cannot be sold again the same day.
The day's official lower limit comes with Angel One's full quote (lc). Without it the usual NSE limits of 5, 10 and 20% are tried:
the price must sit on one of them and at the day's low."""

NEAR = 0.005               # this close to the official limit counts as in it
BANDS, TOL = (0.05, 0.10, 0.20), 0.0015


def num(x):
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def guess(price, prev, low=None):
    p, c, l = num(price), num(prev), num(low)
    if p <= 0 or c <= 0 or (l > 0 and p > l * (1 + TOL)):
        return False
    return any(abs(p / (c * (1 - b)) - 1) <= TOL for b in BANDS)


def at_floor(q, price=None):
    """q: a quote with ltp, prev, low and, when known, lc. price: judge this price and not the newest one (the opening price of an auction)."""
    q = q or {}
    P = [num(price)] if price else [x for x in (num(q.get("ltp")), num(q.get("newest"))) if x > 0]
    lc = num(q.get("lc"))
    if lc > 0:
        return any(p <= lc * (1 + NEAR) for p in P)
    return any(guess(p, q.get("prev"), q.get("low")) for p in P)
