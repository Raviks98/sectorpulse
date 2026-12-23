"""Lists every night call trade of 2018 to 2026 for a sheet. Same frozen rule as opt_final, nothing is chosen here."""
import pandas as pd
import opt_final as F


def run(D):
    R = dict(trades={}, check={})
    for s in ("NIFTY", "BANKNIFTY"):
        a = F.nights(F.M3(s, F.A0, F.A1)); b = F.nights(F.M3(s, pd.Timestamp("2022-11-01"), F.A2), lo=F.A1)
        R["trades"][s] = a + b
        R["check"][s] = dict(old=F.rp(a, "real"), new=F.rp(b, "real"))
    return R
