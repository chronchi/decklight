"""Create-room mocks (docs/ui/mocks/create-room): creating a room on an EDOPro server from the Online tab, as EDOPro's
Host window does (`../edopro/gframe/game.cpp:1146-1218`: banlist, card pool, best of, time limit, duel rule, no
shuffle, TCG rulings, deck content and size checks, LP/hand/draw, password; room notes).
1: the Online list with a Create room button; 2: the Create room sheet with the common fields; 3: the same sheet with
More rules open; 4: the room as its host, waiting for an opponent.
Drawn on the real Online page in mock mode (web/mock/93-online-fit.json, `i=39`); the sheets use the existing sheet,
field and chip classes. Names are invented, English. Counts are My Snake-Eye's (banlist_mocks.py).
Run: uv run --no-project --with playwright==1.57.0 python scripts/app/create_room_mocks.py web docs/ui/mocks/create-room"""
import functools, http.server, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>'

CSS = """
.crbtn { display:flex; align-items:center; justify-content:center; gap:8px; width:100%; min-height:48px; margin:10px 0 4px;
  border-radius:24px; border:1px solid rgba(var(--accent-rgb),0.6); background:var(--accent-tint); color:var(--accent);
  font:inherit; font-size:15px; }
.crbtn svg { width:18px; height:18px; stroke:currentColor; fill:none; stroke-width:2; }
.crrow { display:flex; align-items:center; justify-content:space-between; gap:12px; min-height:52px;
  border-bottom:1px solid var(--line); }
.crrow .k { color:var(--muted); font-size:14px; flex:1; } .crrow .v { color:var(--text); font-size:15px; text-align:right; }
.crrow .chev { margin-left:-4px; }
.crrow .v small { display:block; color:var(--muted); font-size:12px; }
.crrow .v.bad small { color:var(--danger); }
.crseg { display:flex; gap:6px; } .crseg .olchip { min-width:64px; }
.crmore { display:flex; align-items:center; justify-content:space-between; width:100%; min-height:48px; margin-top:6px;
  border:0; background:transparent; color:var(--accent); font:inherit; font-size:14px; padding:0; }
.crgrid { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; margin-top:6px; }
.crcheck { display:flex; align-items:center; gap:12px; min-height:48px; font-size:14px; color:var(--text); }
.crcheck .bx { width:20px; height:20px; border-radius:5px; border:2px solid var(--muted); flex:none; }
.crcheck .bx.on { border-color:var(--accent); background:var(--accent); }
.crcheck small { display:block; color:var(--muted); font-size:12px; }
.crhost { display:grid; gap:6px; padding:12px; border-radius:12px; border:1px solid var(--line-2); margin-top:12px; }
.crhost .k { color:var(--muted); font-size:13px; } .crhost .v { color:var(--text); font-size:15px; }
"""
PLUS = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12h14"/></svg>'


def field(label, value, hint="", ph=""):
    return ('<div class="rfield"><label>' + label + '</label>' + (f'<p class="rhint">{hint}</p>' if hint else "") +
            f'<input class="rinput" value="{value}" placeholder="{ph}"></div>')


def chips(label, opts, sel):
    return ('<div class="rfield"><span class="flabel">' + label + '</span><div class="olchips crseg">' +
            "".join(f'<button class="olchip" aria-pressed="{str(o == sel).lower()}">{o}</button>' for o in opts) +
            "</div></div>")


def row(k, v, sub="", bad=False, pick=True):
    return (f'<div class="crrow"><span class="k">{k}</span><span class="v{" bad" if bad else ""}">{v}' +
            (f"<small>{sub}</small>" if sub else "") + "</span>" + (CHEV if pick else "") + "</div>")


def check(text, sub, on=False):
    return (f'<div class="crcheck"><span class="bx{" on" if on else ""}"></span><span>{text}' +
            (f"<small>{sub}</small>" if sub else "") + "</span></div>")


def sheet(title, body, foot):
    return ('<div class="ak-scrim"></div><div class="ak-bsheet" role="dialog" aria-modal="true" aria-label="' + title +
            '"><div class="grab"></div><h2>' + title + '</h2><div class="sh-body">' + body + "</div>" +
            '<div class="olrow sh-sticky">' + foot + "</div></div>")


FOOT = '<button class="rbtn quiet">Cancel</button><button class="rbtn">Create room</button>'


def common():
    return (row("Server", "EU Central · Casual") +
            row("Your deck", "My Snake-Eye", "6 cards over the limit of TCG 2026.10", bad=True) +
            chips("Match", ["Bo1", "Bo3"], "Bo3") +
            row("Banlist", "TCG 2026.10") +
            row("Rules", "Master Rule 5 · TCG cards") +
            field("Password", "", "Optional. A room with a password is listed with a lock; only people you give it "
                  "to can join.", "No password") +
            field("Notes", "Bo3, side allowed", "Shown in the room list, up to 200 characters."))


def create_sheet():
    body = common() + ('<button class="crmore">More rules' + CHEV + "</button>"
                       '<p class="rnote">The room closes when you leave it. Hints, win chance and undo are off in '
                       "rooms.</p>")
    return sheet("Create room", body, FOOT)


def create_more():
    more = ('<div class="crgrid">' + field("Life points", "8000") + field("Hand", "5") + field("Draw", "1") + "</div>" +
            field("Time limit", "180", "Seconds; 0 = no limit.") +
            chips("Card pool", ["OCG", "TCG", "Both", "Any"], "TCG") +
            check("TCG rulings", "Simultaneous effects resolve as in the TCG", True) +
            check("Do not shuffle decks", "") +
            check("Do not check deck contents", "The server checks only the deck sizes") +
            check("Do not check deck sizes", ""))
    body = (row("Rules", "Master Rule 5 · TCG cards") + '<button class="crmore">Fewer rules ›</button>' + more)
    return sheet("Create room", body, FOOT)


def list_page():
    return ('<button class="crbtn">' + PLUS + "Create room</button>"
            '<p class="rnote" style="margin:0 0 8px">On EU Central · Casual, with your deck and the rules you pick.</p>')


def host_page():
    return ('<section class="rsec"><h2 style="margin:0">Your room</h2>'
            '<p class="rnote">Created on EU Central · Casual. It is listed now; it closes when you leave.</p>'
            '<div class="crhost"><span class="k">Rules</span><span class="v">Bo3 · TCG 2026.10 · Master Rule 5 · '
            "8000 LP</span><span class=\"k\">Password</span><span class=\"v\">None · open to anyone</span>"
            '<span class="k">Notes</span><span class="v">Bo3, side allowed</span></div>'
            '<div class="nearby" role="list" style="margin-top:12px"><div role="listitem"><button><span class="nm">'
            'Vegeta · you · host</span><span class="meta">My Snake-Eye</span><span class="go">✓ Ready</span></button>'
            '</div><div role="listitem"><button><span class="nm">Waiting for an opponent…</span><span class="meta">'
            "The second seat is open</span></button></div></div>"
            '<div class="btnrow" style="display:flex;gap:8px;margin-top:14px"><button class="rbtn" disabled '
            'style="flex:1;opacity:.5">Start duel</button><button class="rbtn quiet">Leave</button></div>'
            '<p class="rnote">Start duel turns on when your opponent is ready. The winner of the '
            "rock-paper-scissors chooses who goes first.</p></section>")


h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=web)
h.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
# mode "before": insert body before the room list status line; "replace": body replaces the tab content.
INJECT = """([css, mode, body, extra]) => {
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  if (body && mode === 'before') { const s = document.querySelector('.olstat'); s.insertAdjacentHTML('beforebegin', body); }
  if (body && mode === 'replace') { const intro = document.querySelector('.tabintro'); const parent = intro.parentElement;
    let n = intro; while (n) { const next = n.nextSibling; n.remove(); n = next; }
    parent.insertAdjacentHTML('beforeend', body); }
  if (extra) (document.querySelector('#lobby') || document.body).insertAdjacentHTML('beforeend', extra);
}"""
SHOTS = [("1-list-create", "before", list_page(), ""),
         ("2-create-sheet", "before", list_page(), create_sheet()),
         ("3-create-more", "before", list_page(), create_more()),
         ("4-host-waiting", "replace", host_page(), "")]
with sync_playwright() as p:
    b = p.chromium.launch()
    for vw, vh, tag in [(412, 915, ""), (360, 740, "-360")]:
        for name, mode, body, extra in SHOTS:
            pg = b.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=2)
            pg.goto(f"http://127.0.0.1:{PORT}/index.html?mock=1&i=39")
            pg.wait_for_timeout(1800)
            pg.evaluate(INJECT, [CSS, mode, body, extra])
            pg.wait_for_timeout(300)
            if mode == "before" and not extra:
                pg.evaluate("document.querySelector('.crbtn').scrollIntoView({block:'center'})")
            pg.screenshot(path=str(out / f"{name}{tag}.png"))
            pg.close()
    b.close()
print("mocks", sorted(x.name for x in out.glob("*.png")))
