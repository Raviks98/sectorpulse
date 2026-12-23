"""Read-only: the numbers behind the Night Call check on a few past days, index prices only. Nothing is ordered."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import angel_data as A
import fno as F


def run(D):
    R = {}
    try:
        api = A.login()
        for key, name, tok, ix, exch in F.INDEX:
            B = [b for b in F.candles(api, ix, tok, "FIVE_MINUTE", "2026-09-16 09:15", "2026-12-23 15:30") if "09:15" <= b[0][11:16] < "15:30"]
            S = {}
            for b in B: S.setdefault(b[0][:10], []).append(b)
            G = sorted(d for d in S if S[d][0][0][11:16] < "10:00"); o = {}
            for i, d in enumerate(G):
                if i < 15: continue
                now = [b for b in S[d] if b[0][11:16] < "15:00"]; p = [S[x] for x in G[i - 15:i]]
                hi, lo = (lambda x: max(b[2] for b in x)), (lambda x: min(b[3] for b in x))
                tr = [max(hi(y) - lo(y), abs(hi(y) - x[-1][4]), abs(lo(y) - x[-1][4])) for x, y in zip(p, p[1:])]
                c, h, l = now[-1][4], hi(now), lo(now); u = (c - p[-1][-1][4]) / (sum(tr) / 14); q = (c - l) / (h - l)
                if u > .3 and q > .7: o[d] = [round(u, 3), round(q, 3), c, h, l, p[-1][-1][4], round(sum(tr) / 14, 1), len(S[d]), now[-1][0][11:16], S[d][min(69, len(S[d]) - 1)][1]]
            R[key] = o
    except Exception as e:
        R["error"] = A.scrub(f"{type(e).__name__}: {e}")
    return R
