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
    const page = await env.ASSETS.fetch(request);
    const out = new Response(page.body, page);
    out.headers.set("Cache-Control", "private, no-store");
    out.headers.set("X-Robots-Tag", "noindex, nofollow");
    return out;
  },
};
