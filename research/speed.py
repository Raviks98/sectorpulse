"""How fast are the two live scans one after another, and side by side? Works on private copies in /tmp. Publishes nothing and sends nothing."""
import json, os, pathlib, re, subprocess, time
R = pathlib.Path(__file__).resolve().parents[1]


def start(d, arg):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANGEL", "TELEGRAM", "GH_", "GITHUB"))}
    log = open(f"/tmp/{d}_{arg or 'full'}.log", "w")
    return dict(p=subprocess.Popen(["python", "backend/run.py"] + ([arg] if arg else []), cwd=f"/tmp/{d}", env=env, stdout=log, stderr=subprocess.STDOUT), t=time.time(), log=log.name)


def finish(jobs):
    while any("sec" not in j for j in jobs.values()):
        for j in jobs.values():
            if "sec" not in j and j["p"].poll() is not None: j["sec"], j["code"] = round(time.time() - j["t"]), j["p"].returncode
        time.sleep(1)


def look(d, j, name):
    txt = pathlib.Path(j["log"]).read_text(errors="replace"); o = dict(sec=j["sec"], code=j["code"], limited=len(re.findall(r"Too Many Requests|RateLimit|429", txt)), failed_lines=len(re.findall(r"Failed download|possibly delisted|timed out", txt)), tail=txt[-500:])
    D = pathlib.Path(f"/tmp/{d}/docs/data"); o["changed"] = subprocess.run(["git", "status", "--porcelain", "docs/data"], cwd=f"/tmp/{d}", capture_output=True, text=True).stdout.split()[1::2]
    if name == "full":
        x = json.loads((D / "data.json").read_text()); o["symbols"] = x["status"]["symbols"]; o["count"] = {k: len(v) for k, v in x.items() if isinstance(v, list)}
    else:
        x = json.loads((D / "intraday.json").read_text()); o["status"] = str(x.get("status"))[:300]; o["count"] = {k: {a: len(b) for a, b in v.items() if isinstance(b, list)} for k, v in x.items() if isinstance(v, dict)}
    return o


def run(_):
    out = {}
    for d in "abc": subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "main", "https://github.com/Raviks98/sectorpulse.git", f"/tmp/{d}"], check=True)
    q = dict(quick=start("a", "intraday")); finish(q); f = dict(full=start("a", "")); finish(f); out["one after another"] = dict(quick=look("a", q["quick"], "quick"), full=look("a", f["full"], "full"))
    time.sleep(60); s = dict(quick=start("b", "intraday"), full=start("c", "")); finish(s); out["side by side"] = dict(quick=look("b", s["quick"], "quick"), full=look("c", s["full"], "full"))
    A, B = (json.loads(pathlib.Path(f"/tmp/{d}/docs/data/data.json").read_text()) for d in "ac"); diff = {}
    for k, v in A.items():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "symbol" in v[0]: a, b = {z["symbol"] for z in v}, {z.get("symbol") for z in B.get(k, [])}; diff[k] = [len(a), len(b), sorted(a ^ b)[:15]]
    out["full scan, stocks that differ"] = diff; return out
