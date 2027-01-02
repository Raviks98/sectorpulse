"""Telegram alerts for new paper trades. It only reads the files the scans save, so no rule is changed by it. Educational use only.

  morning(out, now)  Dawn Auction (expected list before the open, then the trades), 9:30 Leader Dip, 9:15 Reclaim and Intraday Reversal; also their exits; called inside the morning scan and the follow-up
  reminder, summary  what is still open at 15:00, and the day's result after the close; called by the follow-up (reclaim_live.py follow)
  daily(out, now)    A-Grade Setups (Daily) and Weekly Leaders; called after each full scan, finds something only once a day's bar is final
  riders(out, now)   Results Riders: the evening's buys and sells, then the opening prices the next morning; own list telegram_riders.json
  python backend/notify.py daily | riders | test      (test sends one sample of each kind)

The messages show names, prices and buy or sell only: no rule is explained in them.
Each trade is sent once: what was sent is kept in docs/data/telegram_morning.json and telegram_daily.json (names and dates only).
Needs the secrets TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; without them nothing happens. They are never printed or saved.
A failed message is tried again at the next step, and no problem here can stop a scan."""
import datetime as dt
import html
import json
import os
import pathlib
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "data"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
EXPECT_FROM = "09:05:30"      # late enough for the auction prices to mean something, early enough to still place an order
FOOT = "\n<i>Paper trade, for education only. Not advice.</i>"


class Msg(str):
    """A message text that can carry the stock whose chart button is shown under it, and whether it asks to buy or to sell."""
    chart = None
    side = None


# Only the setups of the portfolio send messages. The list is config/telegram.json here; the PC version puts its own My plan in place of chosen().
KEYS = dict(expected=("dawn", None), dawn=("dawn", "BUY"), dawnlock=("dawn", None), dawnout=("dawn", "SELL"), dip=("dip", "BUY"), diplock=("dip", None), dipout=("dip", "SELL"),
            reclaim=("reclaim", "BUY"), reclaimout=("reclaim", "SELL"), rev=("reversal", "BUY"), revlock=("reversal", None), revoff=("reversal", None), revout=("reversal", "SELL"),
            agrade=("agrade", "BUY"), agradeout=("agrade", "SELL"), weekly=("weekly", "BUY"), wsell=("weekly", "SELL"), wsold=("weekly", None),
            ridersbuy=("riders", "BUY"), riderssell=("riders", "SELL"), ridersin=("riders", None), ridersout=("riders", None), riders=("riders", None), monthly=("momentum", "BUY"), calm=("calm", "BUY"),
            heldsell=(None, "SELL"), night=("fno", "BUY"), nightdue=("fno", "SELL"), nightout=("fno", None), nightno=("fno", None), nightbad=("fno", None), reminder=(None, "SELL"), squareoff=(None, "SELL"))
SETUPS = {"Dawn Auction": "dawn", "9:30 Leader Dip": "dip", "9:15 Reclaim": "reclaim", "Intraday Reversal": "reversal"}


def chosen():
    """The setups that may send messages, or None for all of them."""
    try:
        L = json.loads((OUT.parents[1] / "config" / "telegram.json").read_text())["setups"]
        return set(L) if isinstance(L, list) else None
    except Exception:
        return None


def indexes():
    """The indices whose Night Call sends messages. The PC version puts the ones ticked in My plan here."""
    return {"NIFTY"}


def size(setup):
    """(rupees for one stock, most stocks) from My plan, or None. The PC version fills this in; on GitHub the plan is not known."""
    return None


def wanted(key, sent=()):
    pick, p = chosen(), key.split(":")
    s = KEYS.get(p[0], (None, None))[0]
    if p[0] in ("nightdue", "nightout") and "night:" + ":".join(p[1:]) in sent:                 # a buy message went out, so its exit is always told, also after the plan was changed
        return True
    if s == "fno" and p[0] in ("night", "nightdue", "nightout") and pick is not None and p[-1] not in indexes():
        return False
    return pick is None or s is None or s in pick


def mine(T):
    pick = chosen()
    return [t for t in T if pick is None or SETUPS[t["setup"]] in pick]


def enabled():
    return bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and os.environ.get("TELEGRAM_CHAT_ID", "").strip())


def buttons(text):
    s = getattr(text, "chart", None)
    if not s:
        return {}
    code = urllib.parse.quote(s.replace("&", "_").replace("-", "_"), safe="")      # TradingView writes M&M as M_M and BAJAJ-AUTO as BAJAJ_AUTO
    return dict(reply_markup=dict(inline_keyboard=[[dict(text="📈 Chart", url="https://www.tradingview.com/chart/?symbol=NSE%3A" + code)]]))


def send(text, sleep=time.sleep):
    """True when Telegram accepted the message. Only the kind of a failure is printed, never the address, which holds the token."""
    if not enabled():
        return False
    url = "https://api.telegram.org/bot" + os.environ["TELEGRAM_BOT_TOKEN"].strip() + "/sendMessage"
    body = json.dumps(dict(chat_id=os.environ["TELEGRAM_CHAT_ID"].strip(), text=text[:4000], parse_mode="HTML", disable_web_page_preview=True, **buttons(text))).encode()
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
            sleep(3)
    return False


def load(path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def once(path, items, today, post):
    """items: [(keys, text)]. Sends each text that has a new key and remembers its keys when it went through. Returns how many were sent."""
    sent, n, bad = load(path).get("sent", {}), 0, 0
    for keys, text in items:
        if not keys or all(k in sent for k in keys) or not wanted(keys[0], sent):
            continue
        side, chart = KEYS.get(keys[0].split(":")[0], (None, None))[1], getattr(text, "chart", None)
        text = Msg(text)
        text.chart, text.side = chart, side
        if post(text):
            sent.update({k: today for k in keys})
            n += 1
        else:
            bad += 1
            if bad == 2:                                     # Telegram is not answering: do not hold up the scan, the rest goes at the next step
                break
    if n:
        old = (dt.date.fromisoformat(today) - dt.timedelta(days=40)).isoformat()
        path.write_text(json.dumps(dict(sent={k: d for k, d in sent.items() if d >= old or k.endswith(":hello")}), separators=(",", ":")))
    return n


esc = lambda s: html.escape(str(s or ""), quote=False)
rs = lambda v: f"₹{float(v):,.2f}"


def move(price, base):
    return f"  ({(float(price) / float(base) - 1) * 100:+.1f}%)"


def card(icon, setup, symbol, group, lines, notes=()):
    """One trade, one message: the setup, the stock, the prices on their own lines, then the notes."""
    m = Msg(f"{icon} <b>{esc(setup).upper()}</b>\n{stock(symbol, group)}\n\n" + "\n".join(x for x in lines if x) + "".join("\n\n" * (k == 0) + "\n" * (k > 0) + x for k, x in enumerate(x for x in notes if x)) + "\n" + FOOT)
    m.chart = symbol
    return m


def stock(symbol, group=None):
    return f"<b>{esc(symbol)}</b>" + (f" · {esc(group)}" if group else "")


def unsent(path, rows, key):
    sent = load(path).get("sent", {})
    return [r for r in rows if key(r) not in sent]


def reversal_today(out, today):
    """(today's reading, open trades, closed trades) of the Intraday Reversal. reversal_now.json is the copy the follow-up takes from GitHub, because the Market loop writes the exits."""
    st = load(out / "reversal_now.json") or load(out / "reversal.json")
    td = st.get("today") or {}
    return td if td.get("date") == today else {}, [t for t in st.get("open", []) if t["date"] == today], [t for t in st.get("closed", []) if t["date"] == today]


def day_trades(out, now):
    """Every intraday paper trade of today in one shape. pct and pnl are after costs; a Reclaim trade counts as 20,000 rupees like the other two.
    Dawn Auction and 9:30 Leader Dip trades end at the close, so they are done once their prices were taken at 15:36 or later."""
    today, T = now.date().isoformat(), []
    d = load(out / "dawn_live.json")
    if d.get("date") == today and d.get("status") == "live":
        ts = dt.datetime.fromtimestamp(d.get("ts") or 0, IST)
        ended = ts.date().isoformat() == today and ts.strftime("%H:%M") >= "15:36"
        for kind, setup, rows in (("dawn", "Dawn Auction", d.get("trades", [])), ("dip", "9:30 Leader Dip", (d.get("dip") or {}).get("trades", []))):
            for t in rows:
                if t.get("entry") and t.get("exit") and t.get("pct") is not None:
                    hit = t.get("reason") == "target"
                    T.append(dict(key=f"{kind}out:{today}:{t['symbol']}", setup=setup, symbol=t["symbol"], group=t.get("group"), entry=t["entry"], exit=t["exit"], pct=t["pct"], pnl=t.get("pnl") or 0,
                                  done=hit or ended, why="🎯 Target hit" if hit else "⏰ Closed at the end of the day"))
    led = load(out / "reclaim_ledger.json")
    for e in led if isinstance(led, list) else []:
        if e.get("d") == today and e.get("r") is not None and e.get("exit") and e.get("risk_pct") and e.get("st") != "gap":
            pct = e["r"] * e["risk_pct"]
            why = dict(target="🎯 Target hit", stop="🔴 Stop hit", eod="⏰ Closed").get(e["st"], "Still open")
            T.append(dict(key="reclaimout:" + e["id"], setup="9:15 Reclaim", symbol=e["s"], group=e.get("grp"), entry=e["entry"], exit=e["exit"], pct=pct, pnl=20000 * pct / 100,
                          done=bool(e.get("done")), why=why + (f" in the {esc(e.get('exit_t'))} candle" if e["st"] in ("target", "stop") else "")))
    _, live, closed = reversal_today(out, today)
    for t in live:
        p = t.get("last") or t["entry"]
        net = p / t["entry"] - 1.002
        T.append(dict(key=f"revout:{today}:{t['symbol']}", setup="Intraday Reversal", symbol=t["symbol"], group=None, entry=t["entry"], exit=p, pct=net * 100, pnl=net * t["qty"] * t["entry"], done=False, why="Still open"))
    for t in closed:
        T.append(dict(key=f"revout:{today}:{t['symbol']}", setup="Intraday Reversal", symbol=t["symbol"], group=None, entry=t["entry"], exit=t["exit"], pct=t["net_pct"] * 100, pnl=t["pnl"], done=True,
                      why="⏰ Closed" + (" at the last known price" if t.get("note") else "")))
    return T


def exit_card(setup, symbol, group, entry, price, pct, notes):
    return card("✅" if pct > 0 else "❌", setup + " · Exit", symbol, group, [f"🏁 Exit  {rs(price)}", f"🟢 Entry was  {rs(entry)}", f"📊 Result  {pct:+.1f}% after costs"], notes)


def exit_items(out, now, path):
    sent, today = load(path).get("sent", {}), now.date().isoformat()
    items = [([t["key"]], exit_card(t["setup"], t["symbol"], t["group"], t["entry"], t["exit"], t["pct"], [t["why"]])) for t in day_trades(out, now) if t["done"] and t["key"] not in sent]
    led = load(out / "reclaim_ledger.json")
    for e in led if isinstance(led, list) else []:
        if e.get("d") == today and e.get("st") == "gap" and "reclaim:" + e["id"] in sent:
            items.append((["reclaimout:" + e["id"]], card("🚫", "9:15 Reclaim · Cancelled", e["s"], e.get("grp"), ["No trade was taken"])))
    return items


money = lambda v: ("+" if v >= 0 else "-") + f"₹{abs(v):,.0f}"


FALLS = (3, 5, 8, 12)      # per cent under the entry; each step is told once a stock


def falls(out=OUT, now=None, snap=None, post=send):
    """Open Intraday Reversal trades that have dropped a lot since the entry, or are close to the price where the exchange stops sellers. A warning only: the rule itself still exits at 15:15."""
    now = now or dt.datetime.now(IST)
    if not enabled():
        return 0
    path, today, items = out / "telegram_morning.json", now.date().isoformat(), []
    pick = chosen()
    for t in reversal_today(out, today)[1] if pick is None or "reversal" in pick else []:
        q = (snap or {}).get(t["symbol"]) or {}
        p, low = float(q.get("ltp") or 0), float(q.get("lc") or 0)
        if p <= 0:
            continue
        down = (1 - p / t["entry"]) * 100
        keys = [f"fall:{today}:{t['symbol']}:{x}" for x in FALLS if down >= x]
        near = 0 < low and p <= low * 1.02
        if near:
            keys.append(f"fall:{today}:{t['symbol']}:circuit")
        items.append((keys, card("⚠️", "Reversal · Big fall" if down >= FALLS[0] else "Reversal · Near lower circuit", t["symbol"], None, [
            f"🔻 Now  {rs(p)}{move(p, t['entry'])}", f"🟢 Entry was  {rs(t['entry'])}", f"💰 Paper result  {money((p / t['entry'] - 1.002) * t['qty'] * t['entry'])}"],
            [f"⛔ Lower circuit {rs(low)} is close. If it locks there, it may not be possible to sell." if near else "", "The rule has no stop and exits at 15:15."])))
    return once(path, items, today, post)


def reminder(out=OUT, now=None, post=send):
    """15:00: what is still open. Nothing is sent when everything is closed."""
    now = now or dt.datetime.now(IST)
    left = [t for t in mine(day_trades(out, now)) if not t["done"]]
    if not enabled() or not left:
        return 0
    today = now.date().isoformat()
    text = f"⏰ <b>SQUARE-OFF REMINDER</b>\n{len(left)} trade{'s' * (len(left) != 1)} still open\n\n" + "\n\n".join(
        f"<b>{esc(t['symbol'])}</b> · {t['setup']}\nLast {rs(t['exit'])}  ({t['pct']:+.1f}% after costs)" for t in left)
    text += "\n" + FOOT
    return once(out / "telegram_morning.json", [([f"reminder:{today}"], text)], today, post)


def squareoff(out=OUT, now=None, post=send):
    """Just before 15:15: the intraday trades to sell now. Zerodha closes what is left at 15:25 and charges for it."""
    now = now or dt.datetime.now(IST)
    left = [t for t in mine(day_trades(out, now)) if not t["done"]]
    if not enabled() or not left:
        return 0
    today = now.date().isoformat()
    text = f"🔴 <b>SELL NOW · SQUARE-OFF 3:15</b>\n{len(left)} intraday trade{'s' * (len(left) != 1)} to close\n\n" + "\n".join(f"• <b>{esc(t['symbol'])}</b> · {t['setup']}  {rs(t['exit'])}" for t in left)
    return once(out / "telegram_morning.json", [([f"squareoff:{today}"], text + "\n" + FOOT)], today, post)


def summary_key(today, T):
    return f"summary:{today}:{sum(t['done'] for t in T)}"           # a trade that finished later gives an updated summary


def summary(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    T = day_trades(out, now)
    if not enabled() or not T:
        return 0
    today, key = now.date().isoformat(), summary_key(now.date().isoformat(), T)
    T = mine(T)
    if not T:                                                # nothing of the portfolio today: noted as done, not sent
        return once(out / "telegram_morning.json", [([key], "")], today, lambda m: True) * 0
    D = [t for t in T if t["done"]]
    win = sum(t["pct"] > 0 for t in D)
    text = f"📋 <b>DAY SUMMARY</b> · {now.strftime('%d %b')}\n{len(D)} trade{'s' * (len(D) != 1)}: {win} won, {len(D) - win} lost\n💰 Total  <b>{money(sum(t['pnl'] for t in D))}</b>\n"
    for s in ("Dawn Auction", "9:30 Leader Dip", "9:15 Reclaim", "Intraday Reversal"):
        q = [t for t in D if t["setup"] == s]
        if q:
            text += f"\n<b>{s}</b>  {money(sum(t['pnl'] for t in q))}\n" + "\n".join(f"{'✅' if t['pct'] > 0 else '❌'} {esc(t['symbol'])}  {t['pct']:+.1f}%" for t in q) + "\n"
    miss = [t for t in T if not t["done"]]
    if miss:
        text += "\nNo final price yet: " + ", ".join(esc(t["symbol"]) for t in miss) + "\n"
    return once(out / "telegram_morning.json", [([key], text + "\nAfter costs, about ₹20,000 a trade. The evening scan can change the last prices slightly." + FOOT)], today, post)


def morning_items(out, now, path):
    today, items = now.date().isoformat(), []
    d = load(out / "dawn_live.json")
    if d.get("date") == today:
        if d.get("status") == "expected" and d.get("picks") and now.strftime("%H:%M:%S") >= EXPECT_FROM:
            items.append(([f"expected:{today}"], f"⏳ <b>DAWN AUCTION · LIKELY BUYS</b>\nPrices at {esc(d.get('clock'))}, the auction is still open\n\n" + "\n\n".join(
                f"{stock(p['symbol'], p.get('group'))}\n🟢 Expected  {rs(p['expect'])}\n✋ Limit  {rs(p['limit'])}\n🎯 Target  {rs(p['target'])}" for p in d["picks"]) +
                "\n\nThis can still change." + FOOT))
        if d.get("status") == "live":
            for t in unsent(path, d.get("trades", []), lambda t: f"dawn:{today}:{t['symbol']}"):
                items.append(([f"dawn:{today}:{t['symbol']}"], card("🌅", "Dawn Auction", t["symbol"], t.get("group"), [
                    f"🟢 Entry  {rs(t['entry'])}", f"🎯 Target  {rs(t['target'])}{move(t['target'], t['entry'])}", "🔴 Stop  none"])))
        dp = d.get("dip") or {}
        for t in unsent(path, [t for t in dp.get("trades", []) if t.get("entry")], lambda t: f"dip:{today}:{t['symbol']}"):
            items.append(([f"dip:{today}:{t['symbol']}"], card("🕤", "9:30 Leader Dip", t["symbol"], t.get("group"), [
                f"🟢 Entry  {rs(t['entry'])}", "🎯 Target  none", "🔴 Stop  none"])))
    led = load(out / "reclaim_ledger.json")
    led = [e for e in led if e.get("d") == today and e.get("st") != "gap"] if isinstance(led, list) else []
    for e in unsent(path, led, lambda e: "reclaim:" + e["id"]):
        items.append((["reclaim:" + e["id"]], card("🔔", "9:15 Reclaim", e["s"], e.get("grp"), [
            f"🟢 Entry  {rs(e['entry'])}", f"🔴 Stop  {rs(e['stop'])}{move(e['stop'], e['entry'])}", f"🎯 Target  {rs(e['target'])}{move(e['target'], e['entry'])}" if e.get("target") else ""],
            [f"⏰ Seen at {esc(e['seen'])}"])))
    td, live, _ = reversal_today(out, today)
    for t in unsent(path, live, lambda t: f"rev:{today}:{t['symbol']}"):
        items.append(([f"rev:{today}:{t['symbol']}"], card("🔄", "Intraday Reversal", t["symbol"], None, [
            f"🟢 Entry  {rs(t['entry'])}", "🎯 Target  none", "🔴 Stop  none"], [f"🔢 {t['qty']} shares"])))
    for key, name, L in (("dawn", "Dawn Auction", d.get("locked") if d.get("date") == today and d.get("status") == "live" else []),
                         ("dip", "9:30 Leader Dip", [t["symbol"] for t in (d.get("dip") or {}).get("trades", []) if t.get("reason") == "locked"] if d.get("date") == today else []),
                         ("rev", "Intraday Reversal", td.get("locked"))):
        if L:
            items.append(([f"{key}lock:{today}"], f"🚫 <b>{name.upper()} · NOT BOUGHT</b>\nIn the lower circuit: " + ", ".join(f"<b>{esc(s)}</b>" for s in L) + FOOT))
    reg = td.get("regime") or {}
    if td.get("status") == "regime_off" and reg.get("trend5_pct") is not None:
        items.append(([f"revoff:{today}"], f"🔄 <b>INTRADAY REVERSAL</b>\nNo trades today." + FOOT))
    return items


def morning(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    path = out / "telegram_morning.json"
    if not enabled():
        return 0
    today = now.date().isoformat()
    entries = morning_items(out, now, path) if now.strftime("%H:%M") < "15:30" else []      # a buy alert after the close would only mislead
    return once(path, entries, today, post) + once(path, exit_items(out, now, path), today, post)


def started(out=OUT, now=None, post=send):
    """One message a day, so that a silent morning means something is wrong."""
    now = now or dt.datetime.now(IST)
    if not enabled():
        return 0
    if chosen() == set():                                    # nothing is meant to be sent from here
        return 0
    today, nxt = now.date().isoformat(), load(out / "dawn.json").get("next") or {}
    on = nxt.get("on") and nxt.get("after", "9") < today
    pick = chosen()
    has = lambda *s: [n for n, k in SETUPS.items() if k in s and (pick is None or k in pick)]
    text = f"✅ <b>Morning scanner started</b> at {now.strftime('%H:%M')}"
    if has("dawn", "dip"):
        text += f"\n{' and '.join(has('dawn', 'dip'))}: " + (f"on today, {len(nxt.get('list') or [])} stocks on the list" if on else "off today")
    if has("reclaim", "reversal"):
        text += f"\n{' and '.join(has('reclaim', 'reversal'))}: watching"
    return once(out / "telegram_morning.json", [([f"started:{today}"], text)], today, post)


def daily_items(out, now, path):
    items, today = [], now.date()
    fresh = lambda d: bool(d) and 0 <= (today - dt.date.fromisoformat(d)).days <= 5
    ag = [s for s in load(out / "portfolio.json").get("pending", []) if fresh(s.get("signal"))]
    for s in unsent(path, ag, lambda s: f"agrade:{s['signal']}:{s['symbol']}"):
        base = s.get("live_open") or s["close"]
        items.append(([f"agrade:{s['signal']}:{s['symbol']}"], card("⭐", "A-Grade Setup", s["symbol"], s.get("group"), [
            f"🟢 Opened  {rs(base)} on {esc(s.get('live_day'))}" if s.get("live_open") else f"🟢 Buy at the next open\n💰 Last close  {rs(base)}",
            f"🔴 Stop  {rs(s['stop'])}{move(s['stop'], base)}", f"🎯 Target  {rs(s['target'])}{move(s['target'], base)}"])))
    names = dict(target="🎯 Target hit", stop="🔴 Stop hit", time="⏰ Time ended", data="Closed at the last good price: a split or demerger reset it")
    for c in unsent(path, [c for c in load(out / "portfolio.json").get("closed", []) if fresh(c.get("exit_date"))], lambda c: f"agradeout:{c['exit_date']}:{c['symbol']}"):
        items.append(([f"agradeout:{c['exit_date']}:{c['symbol']}"], exit_card("A-Grade Setup", c["symbol"], c.get("group"), c["entry"], c["exit"], c["pct"], [f"{names.get(c.get('reason'), 'Closed')} on {esc(c['exit_date'])}"])))
    w = load(out / "weekly_leaders.json")
    m, nw = w.get("market") or {}, w.get("now") or {}
    held = {p["symbol"] for p in w.get("positions", [])}
    opened = nw.get("live") and nw.get("date") != m.get("date")          # the next session has begun, so the buys themselves are known
    if m.get("on") and m.get("week_done") and fresh(m.get("date")) and not opened:
        free = w.get("slots", 20) - sum(not p.get("go") for p in w.get("positions", []))
        buy = [x for x in m.get("list", []) if x["symbol"] not in held][:max(0, free)]
        if buy:
            items.append(([f"weekly:{m['date']}"], f"📅 <b>WEEKLY LEADERS</b>\n🟢 Buy at the next open · {len(buy)} stock{'s' * (len(buy) != 1)}\n\n" + "\n".join(
                f"{x['rank']}. {stock(x['symbol'])}  {rs(x['close'])}" for x in buy) + "\n\nPrices are the last close" + FOOT))
    if m.get("date") and fresh(m["date"]) and not opened:
        out_ = unsent(path, [p for p in w.get("positions", []) if p.get("go") or not m.get("on")], lambda p: f"wsell:{m['date']}:{p['symbol']}")
        if out_:
            items.append(([f"wsell:{m['date']}:{p['symbol']}" for p in out_], f"📅 <b>WEEKLY LEADERS</b>\n🔴 Sell at the next open · {len(out_)} stock{'s' * (len(out_) != 1)}\n\n" + "\n".join(
                f"• {stock(p['symbol'])}  {rs(p['last'])}{move(p['last'], p['entry'])}" for p in out_) + "\n\n" + "Prices are the last close." + FOOT))
    sold = unsent(path, [c for c in w.get("closed", []) if fresh(c.get("exit_date"))], lambda c: f"wsold:{c['exit_date']}:{c['symbol']}")
    if sold:
        items.append(([f"wsold:{c['exit_date']}:{c['symbol']}" for c in sold], f"📅 <b>WEEKLY LEADERS</b>\n🏁 Sold at the open · {len(sold)} stock{'s' * (len(sold) != 1)}\n\n" + "\n".join(
            f"{'✅' if c['pct'] > 0 else '❌'} {stock(c['symbol'])}  {rs(c['exit'])}  ({c['pct']:+.1f}% after costs)" for c in sold) + "\n" + FOOT))
    got = [p for p in nw.get("positions", []) if p["symbol"] in (nw.get("bought") or []) and fresh(p.get("entry_date"))]
    sent = load(path).get("sent", {})
    if got and not any(k.startswith("weekly:") and 0 <= (dt.date.fromisoformat(got[0]["entry_date"]) - dt.date.fromisoformat(k[7:17])).days <= 6 for k in sent):
        items.append(([f"weekly:{got[0]['entry_date']}"], f"📅 <b>WEEKLY LEADERS</b>\n🟢 Bought at the open · {len(got)} stock{'s' * (len(got) != 1)}\n\n" + "\n".join(
            f"• {stock(p['symbol'])}  {rs(p['entry'])}" for p in got) + "\n" + FOOT))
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
    plan = size("riders")
    if fresh(day) and not opened:
        for p in unsent(path, st.get("pending", []), lambda p: f"ridersbuy:{day}:{p['symbol']}"):
            items.append(([f"ridersbuy:{day}:{p['symbol']}"], card("📈", "Results Riders · Buy", p["symbol"], None, [
                "🟢 Buy at the next open", f"💰 Last close  {rs(p['close'])}", quantity(plan, st.get("place", 10000), p["close"])])))
        for p in unsent(path, [p for p in st.get("positions", []) if p.get("go")], lambda p: f"riderssell:{day}:{p['symbol']}"):
            items.append(([f"riderssell:{day}:{p['symbol']}"], card("📉", "Results Riders · Sell", p["symbol"], None, [
                "🔴 Sell at the next open", f"💰 Last close  {rs(p['last'])}{move(p['last'], p['entry'])} since entry", f"🟢 Entry was  {rs(p['entry'])}"])))
    if opened and live.get("date") == today.isoformat():
        d, held = live["date"], {p["symbol"]: p for p in st.get("positions", [])}
        for r in unsent(path, [r for r in live.get("rows", []) if r["kind"] == "buy" and r.get("qty")], lambda r: f"ridersin:{d}:{r['symbol']}"):
            items.append(([f"ridersin:{d}:{r['symbol']}"], card("📈", "Results Riders · Bought", r["symbol"], None, [
                f"🟢 Bought  {int(plan[0] // r['open']) if plan else r['qty']} shares at {rs(r['open'])}"])))
        for r in unsent(path, [r for r in live.get("rows", []) if r["kind"] == "sell" and r["symbol"] in held], lambda r: f"ridersout:{d}:{r['symbol']}"):
            e = held[r["symbol"]]["entry"]
            items.append(([f"ridersout:{d}:{r['symbol']}"], card("📉", "Results Riders · Sold", r["symbol"], None, [
                f"🔴 Sold  {rs(r['open'])}{move(r['open'], e)}", f"🟢 Entry was  {rs(e)}"], ["Result is before costs"])))
    return items


def quantity(plan, usual, price):
    if not plan:
        return f"🔢 Quantity  about {int(usual // price)} shares"
    n = int(plan[0] // price)
    return f"🔢 Quantity  about {n} shares (your plan: ₹{plan[0]:,.0f} a stock)" if n else f"⚠️ One share costs more than your plan's ₹{plan[0]:,.0f} a stock: skip it"


def monthly_items(out, now, path, name="monthly", title="Monthly Momentum"):
    """After a month-end check: one message with the month's changes."""
    st = load(out / f"{name}.json")
    day = st.get("last_date") if st else None
    if not day or st.get("picked") != day or not 0 <= (now.date() - dt.date.fromisoformat(day)).days <= 5:
        return []
    plan = size("momentum" if name == "monthly" else name)
    per = plan[0] if plan else st.get("place", 0)
    can = [p for p in st.get("pending", []) if per >= p["close"]]            # a stock that costs more than one place is passed over, the next one takes its turn
    buy, spare, sell = can[:st.get("free", 0)], can[st.get("free", 0):][:3], [p for p in st.get("positions", []) if p.get("go")]
    key = f"{name}:{day}"
    if key in set((load(path) or {}).get("sent", [])):
        return []
    L = ["🔴 Sell at the next open"] + [f"{p['symbol']}  {rs(p['last'])}{move(p['last'], p['entry'])}" for p in sell] if sell else []
    head = ["🟢 Buy at the next open"] + ([f"Your plan: at most {plan[1]} stocks of ₹{per:,.0f} each, from the top of this list"] if plan else [])
    L += head + [f"{p['symbol']}  " + f"about {(n := int(per // p['close']))} share{'s' * (n != 1)}, last close {rs(p['close'])}" for p in buy] if buy else []
    if buy and st.get("half"):
        L += [f"The market check is off: only {len(buy)} stocks now, to start. The other places are filled when the check turns on."]
    if buy and spare:
        L += ["If one is locked at its upper circuit, take the next: " + ", ".join(p["symbol"] for p in spare)]
    m = card("📅", f"{title} · Changes for the month", f"{len(sell)} out, {len(buy)} in", None, L or ["Weak market: nothing is bought or sold this month" if st.get("weak") else "No change this month"])
    m.chart = None                                           # the line under the title is a count, not a stock
    return [([key], m)]


def calm_items(out, now, path):
    return monthly_items(out, now, path, "calm", "Calm Trend")


def holdings_items(out, now, path):
    """The Portfolio's own stocks that their setup now sells (docs/data/holdings_exit.json): one message for each."""
    items = []
    for x in (load(out / "holdings_exit.json") or {}).get("sell", []):
        if not 0 <= (now.date() - dt.date.fromisoformat(x["date"])).days <= 10:
            continue
        key = f"heldsell:{x['k']}:{x['date']}:{x['sym']}"
        name = "Monthly Momentum" if x["k"] == "momentum" else "Calm Trend"
        close = f"💰 Last close  {rs(x['close'])}{move(x['close'], x['entry'])} since entry" if x.get("close") else None
        items.append(([key], card("📉", f"Your portfolio · Sell · {name}", x["sym"], None, [
            f"🔴 Sell {x['qty']} shares at the next open", close, f"🟢 Your entry  {rs(x['entry'])}"])))
    return items


def riders(out=OUT, now=None, post=send):
    now = now or dt.datetime.now(IST)
    path = out / "telegram_riders.json"
    return once(path, holdings_items(out, now, path) + riders_items(out, now, path) + monthly_items(out, now, path) + calm_items(out, now, path), now.date().isoformat(), post) if enabled() else 0


def samples():
    """One made-up trade of each kind, built by the same code as the real alerts."""
    now = dt.datetime(2026, 12, 25, 16, 10, tzinfo=IST)
    day = "2026-12-25"
    with tempfile.TemporaryDirectory() as tmp:
        p = pathlib.Path(tmp)
        put = lambda n, o: (p / n).write_text(json.dumps(o))
        t = dict(symbol="INFY", group="IT Services", entry=950.0, target=1000.0, gap=-5.0)
        put("dawn_live.json", dict(date=day, status="live", trades=[t], dip=dict(bought="09:30:01", trades=[dict(t, entry=945.0)])))
        put("reclaim_ledger.json", [dict(id="x", s="M&M", grp="Auto Manufacturers", d=day, st="open", entry=3000.0, stop=2960.0, target=3080.0, sig_t="09:40", seen="09:45")])
        put("portfolio.json", dict(pending=[dict(symbol="TCS", group="IT Services", signal=day, close=3000.0, stop=2750.0, target=3500.0)]))
        L = [dict(rank=i + 1, symbol=s, close=c, score=99.0) for i, (s, c) in enumerate((("LT", 3600.0), ("ITC", 420.0), ("SBIN", 800.0)))]
        put("weekly_leaders.json", dict(slots=20, positions=[], market=dict(date=day, on=True, week_done=True, list=L), now={}))
        put("riders.json", dict(last_date=day, place=10000, pending=[dict(symbol="WIPRO", close=250.0, x=8.1, dr=5.2)], positions=[dict(symbol="HDFCBANK", go=True, last=920.0, entry=850.0, ma50=930.0)]))
        out = [m for k, m in morning_items(p, now, p / "a") + daily_items(p, now, p / "b") + riders_items(p, now, p / "c") if k != ["riders:hello"]]
    for k, m in enumerate(out):
        s = Msg("🧪 <i>SAMPLE, not a real trade</i>\n" + m)
        s.chart = getattr(m, "chart", None)
        out[k] = s
    return out


def test():
    if not enabled():
        print("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID is missing")
        return 1
    S = samples()
    ok = sum(bool(send(m)) for m in S)
    print("samples sent:", ok, "of", len(S))
    return 0 if ok == len(S) else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        sys.exit(test())
    try:
        print("telegram: sent", riders() if sys.argv[1:] == ["riders"] else daily())
    except Exception as e:
        print("telegram alerts skipped:", type(e).__name__)
