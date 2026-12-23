"""Telegram alerts for new paper trades. It only reads the files the scans save, so no rule is changed by it. Educational use only.

  morning(out, now)  Dawn Auction (expected list before the open, then the trades), 9:30 Leader Dip and 9:15 Reclaim; called inside the morning scan
  daily(out, now)    A-Grade Setups (Daily) and Weekly Leaders; called after each full scan, finds something only once a day's bar is final
  riders(out, now)   Results Riders: the evening's buys and sells, then the opening prices the next morning; own list telegram_riders.json
  python backend/notify.py daily | riders | test

Each trade is sent once: what was sent is kept in docs/data/telegram_morning.json and telegram_daily.json (names and dates only).
Needs the secrets TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; without them nothing happens. They are never printed or saved.
A failed message is tried again at the next step, and no problem here can stop a scan."""
import datetime as dt
import html
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
EXPECT_FROM = "09:05:30"      # late enough for the auction prices to mean something, early enough to still place an order
FOOT = "\n<i>Paper trade, for education only. Not advice.</i>"


def enabled():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def send(text, sleep=time.sleep):
    """True when Telegram accepted the message. Only the kind of a failure is printed, never the address, which holds the token."""
    if not enabled():
        return False
    url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"].strip() + "/sendMessage"
    body = json.dumps(dict(chat_id=os.environ["TELEGRAM_CHAT_ID"].strip(), text=text[:4000], parse_mode="HTML", disable_web_page_preview=True)).encode()
    for k in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=8) as r:
                return r.status == 200
        except urllib.error.HTTPError as e:
            print("telegram refused the message, code", e.code)
            if e.code in (400, 401, 403, 404):
                return False
        except Exception as e:
            print("telegram not reached:", type(e).__name__)
        if k == 0:
            sleep(2)
    return False


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def once(path, items, today, post):
    """items: [(keys, text)]. Sends each text that has a new key and remembers its keys when it went through. Returns how many were sent."""
    sent, n = load(path).get("sent", {}), 0
    for keys, text in items:
        if keys and not all(k in sent for k in keys) and post(text):
            sent.update({k: today for k in keys})
            n += 1
    if n:
        old = (dt.date.fromisoformat(today) - dt.timedelta(days=40)).isoformat()
        path.write_text(json.dumps(dict(sent={k: d for k, d in sent.items() if d >= old or k.endswith(":hello")}), separators=(",", ":")))
    return n


esc = lambda s: html.escape(str(s or ""), quote=False)
rs = lambda v: f"₹{float(v):,.2f}"


def name(symbol, group=None):
    return f"<b>{esc(symbol)}</b>" + (f" ({esc(group)})" if group else "")


def unsent(path, rows, key):
    sent = load(path).get("sent", {})
    return [r for r in rows if key(r) not in sent]


def morning_items(out, now, path):
    today, items = now.date().isoformat(), []
    d = load(out / "dawn_live.json")
    if d.get("date") == today:
        if d.get("status") == "expected" and d.get("picks") and now.strftime("%H:%M:%S") >= EXPECT_FROM:
            items.append(([f"expected:{today}"], f"⏳ <b>Dawn Auction: likely buys</b> (prices at {esc(d.get('clock'))})\n" + "\n".join(
                f"• {name(p['symbol'], p.get('group'))}: expected {rs(p['expect'])} ({p['gap']:+.1f}%), limit {rs(p['limit'])}, target {rs(p['target'])}" for p in d["picks"]) +
                "\nThe auction is still open, so this can change." + FOOT))
        if d.get("status") == "live":
            new = unsent(path, d.get("trades", []), lambda t: f"dawn:{today}:{t['symbol']}")
            if new:
                items.append(([f"dawn:{today}:{t['symbol']}" for t in new], "🌅 <b>Dawn Auction: bought at the open</b>\n" + "\n".join(
                    f"• {name(t['symbol'], t.get('group'))}: entry {rs(t['entry'])} ({t['gap']:+.1f}% from the last close), target {rs(t['target'])}" for t in new) +
                    "\nExit: at the target, otherwise at the end of the day. No stop." + FOOT))
        dp = d.get("dip") or {}
        new = unsent(path, [t for t in dp.get("trades", []) if t.get("entry")], lambda t: f"dip:{today}:{t['symbol']}")
        if new:
            items.append(([f"dip:{today}:{t['symbol']}" for t in new], f"🕤 <b>9:30 Leader Dip: bought</b> at {esc(dp.get('bought') or '09:30')}\n" + "\n".join(
                f"• {name(t['symbol'], t.get('group'))}: entry {rs(t['entry'])}" for t in new) + "\nExit: at the end of the day. No target and no stop." + FOOT))
    led = load(out / "reclaim_ledger.json")
    led = [e for e in led if e.get("d") == today and e.get("st") != "gap"] if isinstance(led, list) else []
    new = unsent(path, led, lambda e: "reclaim:" + e["id"])
    if new:
        items.append((["reclaim:" + e["id"] for e in new], "🔔 <b>9:15 Reclaim: new trade</b>\n" + "\n".join(
            f"• {name(e['s'], e.get('grp'))}: entry about {rs(e['entry'])}, stop {rs(e['stop'])}" + (f", target {rs(e['target'])}" if e.get("target") else "") +
            (f", risk {e['risk_pct']:.1f}%" if e.get("risk_pct") else "") + f"\n   Trigger candle {esc(e['sig_t'])}, seen {esc(e['seen'])}" for e in new) + "\nExit: stop, target, or 15:05." + FOOT))
    return items


def morning(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    path = out / "telegram_morning.json"
    return once(path, morning_items(out, now, path), now.date().isoformat(), post) if enabled() else 0


def started(out=OUT, now=None, post=send):
    """One message a day, so that a silent morning means something is wrong."""
    now = now or dt.datetime.now(IST)
    if not enabled():
        return 0
    today, nxt = now.date().isoformat(), load(out / "dawn.json").get("next") or {}
    on = nxt.get("on") and nxt.get("after", "9") < today
    text = f"✅ <b>Morning scanner started</b> at {now.strftime('%H:%M')}\nDawn Auction and 9:30 Leader Dip: " + (
        f"on today, {len(nxt.get('list') or [])} stocks on the list" if on else "off today, the market is not weak enough") + "\n9:15 Reclaim: watching from 9:35 to 10:40"
    return once(out / "telegram_morning.json", [([f"started:{today}"], text)], today, post)


def daily_items(out, now, path):
    items, today = [], now.date()
    fresh = lambda d: bool(d) and 0 <= (today - dt.date.fromisoformat(d)).days <= 5
    ag = [s for s in load(out / "portfolio.json").get("pending", []) if fresh(s.get("signal"))]
    new = unsent(path, ag, lambda s: f"agrade:{s['signal']}:{s['symbol']}")
    if new:
        items.append(([f"agrade:{s['signal']}:{s['symbol']}" for s in new], "⭐ <b>A-Grade Setups (Daily)</b>\n" + "\n".join(
            f"• {name(s['symbol'], s.get('group'))}: " + (f"opened {rs(s['live_open'])} on {esc(s.get('live_day'))}" if s.get("live_open") else f"buy at the next open, last close {rs(s['close'])}") +
            f", stop {rs(s['stop'])}, target {rs(s['target'])}" for s in new) + "\nExit: stop, target, or after 60 trading days." + FOOT))
    w = load(out / "weekly_leaders.json")
    m, nw = w.get("market") or {}, w.get("now") or {}
    held = {p["symbol"] for p in w.get("positions", [])}
    opened = nw.get("live") and nw.get("date") != m.get("date")          # the next session has begun, so the buys themselves are known
    if m.get("on") and m.get("week_done") and fresh(m.get("date")) and not opened:
        free = w.get("slots", 20) - sum(not p.get("go") for p in w.get("positions", []))
        buy = [x for x in m.get("list", []) if x["symbol"] not in held][:max(0, free)]
        if buy:
            items.append(([f"weekly:{m['date']}"], "📅 <b>Weekly Leaders: buys for the next open</b>\n" + "\n".join(
                f"{x['rank']}. {name(x['symbol'], x.get('group'))}: last close {rs(x['close'])}, score {x['score']:.0f}" for x in buy) + "\nExit: when it leaves the top fifth. No stop and no target." + FOOT))
    got = [p for p in nw.get("positions", []) if p["symbol"] in (nw.get("bought") or []) and fresh(p.get("entry_date"))]
    sent = load(path).get("sent", {})
    if got and not any(k.startswith("weekly:") and 0 <= (dt.date.fromisoformat(got[0]["entry_date"]) - dt.date.fromisoformat(k[7:17])).days <= 6 for k in sent):
        items.append(([f"weekly:{got[0]['entry_date']}"], "📅 <b>Weekly Leaders: bought at the open</b>\n" + "\n".join(
            f"• {name(p['symbol'], p.get('group'))}: entry {rs(p['entry'])}" for p in got) + "\nExit: when it leaves the top fifth. No stop and no target." + FOOT))
    return items


def daily(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    path = out / "telegram_daily.json"
    return once(path, daily_items(out, now, path), now.date().isoformat(), post) if enabled() else 0


def riders_items(out, now, path):
    st, live, items = load(out / "riders.json"), load(out / "riders_live.json"), []
    if not st:
        return items
    today = now.date()
    fresh = lambda d: bool(d) and 0 <= (today - dt.date.fromisoformat(d)).days <= 5
    items.append((["riders:hello"], "📈 <b>Results Riders alerts are on</b>\nAfter results: one message in the evening with what to buy or sell at the next open, and one in the morning with the opening prices." + FOOT))
    day, opened = st.get("last_date"), live.get("after") == st.get("last_date")
    if fresh(day) and not opened:
        new = unsent(path, st.get("pending", []), lambda p: f"ridersbuy:{day}:{p['symbol']}")
        if new:
            items.append(([f"ridersbuy:{day}:{p['symbol']}" for p in new], "📈 <b>Results Riders: buy at the next open</b>\n" + "\n".join(
                f"• {name(p['symbol'])}: last close {rs(p['close'])}, about {int(st.get('place', 10000) // p['close'])} shares\n   {p['x']:+.1f}% on its results against the average stock, delivery {p['dr']:.1f}x normal" for p in new) +
                "\nExit: the open after a close under its 50-day average. No target." + FOOT))
        new = unsent(path, [p for p in st.get("positions", []) if p.get("go")], lambda p: f"riderssell:{day}:{p['symbol']}")
        if new:
            items.append(([f"riderssell:{day}:{p['symbol']}" for p in new], "📉 <b>Results Riders: sell at the next open</b>\n" + "\n".join(
                f"• {name(p['symbol'])}: last close {rs(p['last'])}" + (f", under its 50-day average of {rs(p['ma50'])}" if p.get("ma50") else "") + f" ({(p['last'] / p['entry'] - 1) * 100:+.1f}% since it was bought)" for p in new) + FOOT))
    if opened and live.get("date") == today.isoformat():
        d, held = live["date"], {p["symbol"]: p for p in st.get("positions", [])}
        new = unsent(path, [r for r in live.get("rows", []) if r["kind"] == "buy" and r.get("qty")], lambda r: f"ridersin:{d}:{r['symbol']}")
        if new:
            items.append(([f"ridersin:{d}:{r['symbol']}" for r in new], "📈 <b>Results Riders: bought at the open</b>\n" + "\n".join(f"• {name(r['symbol'])}: {r['qty']} shares at {rs(r['open'])}" for r in new) + FOOT))
        new = unsent(path, [r for r in live.get("rows", []) if r["kind"] == "sell" and r["symbol"] in held], lambda r: f"ridersout:{d}:{r['symbol']}")
        if new:
            items.append(([f"ridersout:{d}:{r['symbol']}" for r in new], "📉 <b>Results Riders: sold at the open</b>\n" + "\n".join(
                f"• {name(r['symbol'])}: {rs(r['open'])} ({(r['open'] / held[r['symbol']]['entry'] - 1) * 100:+.1f}% before costs)" for r in new) + FOOT))
    return items


def riders(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    path = out / "telegram_riders.json"
    return once(path, riders_items(out, now, path), now.date().isoformat(), post) if enabled() else 0


def test():
    if not enabled():
        print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing")
        return 1
    ok = send("👋 <b>SectorPulse alerts are connected</b>\nYou will get one message when a new paper trade comes up in:\n• Dawn Auction\n• 9:30 Leader Dip\n• 9:15 Reclaim\n• A-Grade Setups (after the close)\n• Weekly Leaders (after the week's last close)" + FOOT)
    print("test message", "sent" if ok else "NOT sent")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        sys.exit(test())
    try:
        print("telegram: sent", riders() if sys.argv[1:] == ["riders"] else daily())
    except Exception as e:
        print("telegram alerts skipped:", type(e).__name__)
