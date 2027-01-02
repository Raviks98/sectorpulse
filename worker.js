// Password gate for the SectorPulse site.
// Username and password come from the Worker's secrets SITE_USER and SITE_PASS.
// If either is missing the site stays closed.

async function digest(text) {
  return new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
}

async function same(a, b) {
  const x = await digest(a);
  const y = await digest(b);
  let diff = 0;
  for (let i = 0; i < x.length; i++) diff |= x[i] ^ y[i];
  return diff === 0;
}

function askForLogin() {
  return new Response("Sign in required", {
    status: 401,
    headers: {
      "WWW-Authenticate": 'Basic realm="SectorPulse", charset="UTF-8"',
      "Cache-Control": "no-store",
    },
  });
}

// Scheduled starts for the data workflows. GitHub's own scheduler can start runs hours late when it is busy,
// so these Cloudflare cron triggers ask GitHub to start them on time. The token is the Worker secret GH_DISPATCH_TOKEN
// (fine-grained, this repository only, Actions: read and write). Times are UTC, weekdays only (named days, because Cloudflare numbers days from Sunday = 1).
const REPO = "Raviks98/sectorpulse";
const JOBS = {
  "35 3 * * MON-FRI": ["market-loop.yml"],   // 09:05 IST: scans every 5 minutes until the close
  "27 3 * * MON-FRI": ["reclaim-live.yml"],  // 08:57 IST: Dawn Auction pre-open prices from 9:00 and trades at 9:15, then the 9:15 Reclaim live scan
  "15 9 * * MON-FRI": ["market-loop.yml"],   // 14:45 IST: picks up when the first loop reaches its time limit
};

async function dispatch(file, env) {
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const r = await fetch(`https://api.github.com/repos/${REPO}/actions/workflows/${file}/dispatches`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GH_DISPATCH_TOKEN}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "sectorpulse-cron",
          "X-GitHub-Api-Version": "2022-11-28",
        },
        body: JSON.stringify({ ref: "main" }),
      });
      console.log("dispatch", file, "status", r.status, "attempt", attempt);
      if (r.status === 204) return true;
      if (r.status === 401 || r.status === 403 || r.status === 404) return false;
    } catch (e) {
      console.log("dispatch", file, "error", String(e));
    }
    await new Promise((res) => setTimeout(res, 3000 * attempt));
  }
  return false;
}

// Candles for the chart window: /api/candles?s=INFY&i=5m, and &to=<unix seconds> for the page before that moment.
// Fetched from Yahoo when a chart is opened and passed on as it is. Only the listed intervals and plain NSE symbols are accepted.
const DAY = 86400;
const SPAN = { "1m": 7 * DAY, "5m": 59 * DAY, "15m": 59 * DAY, "30m": 59 * DAY, "60m": 729 * DAY, "1d": 3653 * DAY };   // seconds of history in one answer
const REACH = { "1m": 29 * DAY, "5m": 59 * DAY, "15m": 59 * DAY, "30m": 59 * DAY, "60m": 729 * DAY, "1d": 40 * 366 * DAY };  // how far back Yahoo goes at all
const INDEX = { NIFTY: "^NSEI", BANKNIFTY: "^NSEBANK", SENSEX: "^BSESN", NIFTYIT: "^CNXIT", MIDCAP50: "^NSEMDCP50", SMALLCAP250: "NIFTYSMLCAP250.NS", NIFTY500: "^CRSLDX" };

function reply(status, body) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "private, no-store", "X-Robots-Tag": "noindex, nofollow" },
  });
}

async function candles(url) {
  const s = (url.searchParams.get("s") || "").toUpperCase();
  const i = url.searchParams.get("i") || "";
  if (!/^[A-Z0-9][A-Z0-9&-]{0,19}$/.test(s) || !Object.hasOwn(SPAN, i)) return reply(400, { error: "bad request" });
  const now = Math.floor(Date.now() / 1000);
  const asked = Number(url.searchParams.get("to"));
  const older = Number.isInteger(asked) && asked > 0 && asked < now;
  const to = older ? asked : now + 60;
  const days = Number(url.searchParams.get("d"));                                                      // &d=5: only the last days, for the 5-second refresh
  const span = Number.isInteger(days) && days > 0 ? Math.min(days * DAY, SPAN[i]) : SPAN[i];
  const from = Math.max(to - span, now - REACH[i]);
  if (from >= to) return reply(200, { chart: { result: null, error: null }, end: true });
  const ticker = Object.hasOwn(INDEX, s) ? INDEX[s] : s + ".NS";
  // whole minutes, so that opening the same chart again within a minute is answered from Cloudflare's cache
  const query = `/v8/finance/chart/${encodeURIComponent(ticker)}?interval=${i}&period1=${Math.floor(from / 60) * 60}&period2=${Math.ceil(to / 60) * 60}&includePrePost=false&events=split`;
  let status = 502;
  for (const host of ["query1", "query2"]) {
    try {
      const r = await fetch(`https://${host}.finance.yahoo.com${query}`, {
        headers: { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", Accept: "application/json" },
        cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": older ? 3600 : days > 0 ? 4 : 45, "400-599": 0 } },
      });
      if (r.ok) return reply(200, await r.text());
      status = r.status;
      console.log("candles", s, i, host, r.status);
      if (status === 404) break;
    } catch (e) {
      console.log("candles", s, i, host, String(e));
    }
  }
  return reply(status === 404 ? 404 : 502, { error: status === 404 ? "not found" : "source not reachable", status });
}

// What is the newest data? /api/head gives the last commit and the fingerprint of every data file, so the page can check every few seconds
// and read only the files that changed, from an address that is never minutes behind. Kept for 10 seconds so many checks cost one read.
let headAt = 0, headBody = null;
async function head(env) {
  if (headBody && Date.now() - headAt < 10000) return reply(200, headBody);
  const h = { "User-Agent": "sectorpulse-site", "X-GitHub-Api-Version": "2022-11-28" };
  if (env.GH_DISPATCH_TOKEN) h.Authorization = `Bearer ${env.GH_DISPATCH_TOKEN}`;
  try {
    const c = await fetch(`https://api.github.com/repos/${REPO}/commits/main`, { headers: { ...h, Accept: "application/vnd.github.sha" }, cache: "no-store" });
    if (!c.ok) throw new Error("commit " + c.status);
    const sha = (await c.text()).trim();
    if (!/^[0-9a-f]{40}$/.test(sha)) throw new Error("commit answer");
    if (!headBody || JSON.parse(headBody).sha !== sha) {
      const l = await fetch(`https://api.github.com/repos/${REPO}/contents/docs/data?ref=${sha}`, { headers: { ...h, Accept: "application/vnd.github+json" }, cache: "no-store" });
      if (!l.ok) throw new Error("list " + l.status);
      const files = {};
      for (const f of await l.json()) if (f.type === "file" && f.name.endsWith(".json")) files[f.name] = f.sha.slice(0, 12);
      headBody = JSON.stringify({ sha, files });
    }
    headAt = Date.now();
    return reply(200, headBody);
  } catch (e) {
    console.log("head", String(e));
    return reply(502, { error: "not reachable" });
  }
}

// Index prices for the Overview, straight from Yahoo and kept for 15 seconds. The names match docs/data/overview.json.
const LIVE = { "Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK", "Nifty IT": "^CNXIT", "Midcap 50": "^NSEMDCP50", "Smallcap 250": "NIFTYSMLCAP250.NS", "Nifty 500": "^CRSLDX", Sensex: "^BSESN" };
async function live() {
  const out = {};
  await Promise.all(Object.entries(LIVE).map(async ([name, sym]) => {
    try {
      const r = await fetch(`https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(sym)}?interval=1d&range=1d`, {
        headers: { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36", Accept: "application/json" },
        cf: { cacheEverything: true, cacheTtlByStatus: { "200-299": 15, "400-599": 0 } },
      });
      if (!r.ok) return;
      const m = (await r.json()).chart.result[0].meta;
      if (m.regularMarketPrice > 0 && m.chartPreviousClose > 0) out[name] = [m.regularMarketPrice, m.chartPreviousClose, m.regularMarketTime];
    } catch (e) {
      console.log("live", name, String(e));
    }
  }));
  return reply(200, out);
}

export default {
  async scheduled(event, env, ctx) {
    if (!env.GH_DISPATCH_TOKEN) {
      console.log("GH_DISPATCH_TOKEN is not set, nothing started");
      return;
    }
    ctx.waitUntil(Promise.all((JOBS[event.cron] || []).map((f) => dispatch(f, env))));
  },

  async fetch(request, env) {
    if (!env.SITE_USER || !env.SITE_PASS) {
      return new Response("Site is closed", { status: 503, headers: { "Cache-Control": "no-store" } });
    }
    const header = request.headers.get("Authorization") || "";
    if (!header.startsWith("Basic ")) return askForLogin();
    let decoded = "";
    try {
      decoded = atob(header.slice(6));
    } catch (e) {
      return askForLogin();
    }
    const cut = decoded.indexOf(":");
    if (cut < 0) return askForLogin();
    const userOk = await same(decoded.slice(0, cut), env.SITE_USER);
    const passOk = await same(decoded.slice(cut + 1), env.SITE_PASS);
    if (!(userOk && passOk)) return askForLogin();
    const url = new URL(request.url);
    if (url.pathname === "/api/candles") return candles(url);
    if (url.pathname === "/api/head") return head(env);
    if (url.pathname === "/api/live") return live();
    const page = await env.ASSETS.fetch(request);
    const out = new Response(page.body, page);
    out.headers.set("Cache-Control", "private, no-store");
    out.headers.set("X-Robots-Tag", "noindex, nofollow");
    return out;
  },
};
