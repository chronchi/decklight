"""UX mocks for three places where the EDOPro client leaves the player guessing (docs/ui/mocks/ux):
1: the Online list says, per room, whether the selected deck fits that room's banlist (counts measured for
   My Snake-Eye against EDOPro's lists, see banlist_mocks.py); 2: the room sheet lists the cards over the limit;
3: a join the server refuses says why and offers the next step; 4: a dropped connection mid-duel shows a reconnect
banner with the turn clock; 5: Bo3 siding with the swap summary, "Same as game 2", undo and who goes first.
Mock mode, no server; HTML is injected with the existing classes plus the CSS below. Names are invented, English.
Run: uv run --no-project --with playwright==1.57.0 python scripts/app/ux_mocks.py web docs/ui/mocks/ux"""
import functools, http.server, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>'

CSS = """
.olstat { display:flex; align-items:center; justify-content:space-between; gap:10px; color:var(--muted); font-size:13px; }
.nearby .why { grid-column:1; font-size:13px; color:var(--muted); }
.nearby .fit { grid-column:1; font-size:13px; color:var(--text); }
.nearby .fit.bad { color:var(--danger); }
.nearby .fit.ok::before { content:"✓ "; color:var(--accent); }
.nearby .go { white-space:nowrap; display:inline-flex; align-items:center; }
.nearby .go.muted { color:var(--muted); }
.olsec { display:grid; gap:8px; margin-top:14px; } .olsec h3 { font-size:13px; color:var(--muted); font-weight:500;
  letter-spacing:.12em; text-transform:uppercase; margin:0; }
.olrules { display:grid; grid-template-columns:auto 1fr; gap:6px 16px; margin:0; font-size:14px; }
.olrules dt { color:var(--muted); } .olrules dd { margin:0; color:var(--text); }
.olp { margin:0; font-size:14px; line-height:1.5; color:var(--text); } .olp.m { color:var(--muted); font-size:13px; }
.olbad { color:var(--danger); font-size:14px; margin:0; }
.prob { display:flex; justify-content:space-between; gap:10px; font-size:14px; padding:6px 0; border-bottom:1px solid var(--line); }
.prob span:last-child { color:var(--danger); white-space:nowrap; }
.btnrow { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; } .btnrow .rbtn { min-height:44px; padding:0 16px; border-radius:22px;
  border:1px solid var(--line-2); background:transparent; color:var(--text); font:inherit; font-size:14px; }
.rbtn.primary { color:var(--accent); background:var(--accent-tint); border-color:rgba(var(--accent-rgb),0.6); }
details.tech { margin-top:12px; font-size:13px; color:var(--muted); } details.tech summary { min-height:40px; display:flex; align-items:center; }
.rcbar { position:fixed; left:8px; right:8px; top:8px; z-index:50; display:grid; grid-template-columns:auto 1fr auto; gap:4px 12px;
  align-items:center; padding:10px 12px; border-radius:12px; background:rgba(20,18,16,0.96); border:1px solid var(--line-2); }
.rcbar .ring { width:18px; height:18px; border-radius:50%; border:2px solid var(--line-2); border-top-color:var(--accent); grid-row:span 2; }
.rcbar b { font-weight:500; font-size:14px; color:var(--text); } .rcbar p { margin:0; font-size:13px; color:var(--muted); grid-column:2; }
.rcbar button { grid-row:1 / span 2; grid-column:3; min-height:44px; padding:0 12px; border-radius:22px; border:1px solid var(--line-2);
  background:transparent; color:var(--text); font:inherit; font-size:13px; }
.sdtop { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:13px; color:var(--muted); margin:0; }
.sdtop b { color:var(--text); font-weight:500; }
.sdsum { display:grid; gap:4px; padding:10px 12px; border-radius:10px; border:1px solid var(--line-2); font-size:13px; color:var(--text); }
.sdsum .in::before { content:"+ "; color:var(--accent); } .sdsum .outx::before { content:"− "; color:var(--muted); }
.sdsum .bal { color:var(--muted); } .sdsum .bal::before { content:"✓ "; color:var(--accent); }
.sdtools { display:flex; gap:6px; } .siding .sdtools .rbtn { flex:1 1 0; white-space:nowrap; padding:0 8px !important; min-height:44px; padding:0 14px; font-size:13px; border-radius:22px;
  border:1px solid var(--line-2) !important; background:transparent !important; color:var(--text) !important; }
.siding .dkcard .tag { margin-left:auto; font-size:12px; color:var(--accent); }
.siding .dkcard.gone { color:var(--muted); text-decoration:line-through; }
"""

ROOMS = [
    ("Kaito", "Bo3 · MR5 · TCG 2026.10 · 8000 LP", "6 cards over the limit here", True),
    ("Mirei", "Bo1 · MR5 · No banlist · 8000 LP", "Your deck fits this room", False),
    ("Ren", "Bo3 · MR5 · OCG 2026.10", "7 cards over the limit here", True),
    ("Sora", "Bo1 · MR5 · Traditional 2026.10", "2 cards over the limit here", True),
    ("Aoi", "Bo3 · MR5 · Worlds 2026.10", "9 cards over the limit here", True),
]
TCG_OVER = [("Original Sinful Spoils - Snake-Eye", "3 of 0"), ("Bonfire", "3 of 1"), ("Called by the Grave", "1 of 0"),
            ("Crossout Designator", "1 of 0"), ("Apollousa, Bow of the Goddess", "1 of 0"),
            ("Number 41: Bagooska the Terribly Tired Tapir", "1 of 0")]


def rooms_html():
    h = ('<div class="seg" role="tablist" style="margin-top:4px"><button class="sel" role="tab" aria-selected="true">'
         'Online</button><button role="tab" aria-selected="false">Local</button></div>'
         '<section class="rsec"><h3>Server</h3><button class="pickbtn"><span class="nm">EU Central · Casual</span>'
         '<span class="g">72 ROOMS</span>' + CHEV + '</button></section>'
         '<section class="rsec"><h3>Your deck</h3><button class="pickbtn"><span class="nm">My Snake-Eye</span>'
         '<span class="g">40 · 15 · 15</span>' + CHEV + '</button>'
         '<div class="olstat"><span>Each room checks your deck against its own banlist.</span></div></section>')
    rows = "".join(
        '<div role="listitem"><button><span class="nm">' + n + '</span><span class="meta">' + m + '</span>'
        '<span class="fit ' + ("bad" if bad else "ok") + '">' + ("! " if bad else "") + f + '</span>'
        '<span class="go' + (" muted" if bad else "") + '" aria-hidden="true">' + ("Why ›" if bad else "Join") +
        "</span></button></div>" for n, m, f, bad in ROOMS)
    return h + '<section class="rsec"><h3>Rooms</h3><div class="nearby" role="list">' + rows + "</div></section>"


def sheet(body):
    return ('<div class="ak-scrim"></div><div class="ak-bsheet" role="dialog" aria-modal="true" style="position:fixed">'
            '<div class="grab"></div>' + body + "</div>")


def room_sheet():
    probs = "".join('<div class="prob"><span>' + n + "</span><span>" + c + "</span></div>" for n, c in TCG_OVER)
    return sheet(
        "<h2>Kaito</h2>"
        '<div class="olsec"><h3>Rules</h3><dl class="olrules"><dt>Match</dt><dd>Best of 3</dd><dt>Banlist</dt>'
        "<dd>TCG 2026.10</dd><dt>Life points</dt><dd>8000</dd><dt>Time</dt><dd>3 min per turn</dd></dl></div>"
        '<div class="olsec"><h3>Your deck · My Snake-Eye</h3><p class="olbad">6 cards are over the limit of '
        "TCG 2026.10, so this room would refuse the deck.</p>" + probs + "</div>"
        '<div class="btnrow"><button class="rbtn primary">Fix in the deck builder</button>'
        '<button class="rbtn">Use another deck</button></div>'
        '<p class="olp m" style="margin-top:12px">Rooms with no banlist accept this deck as it is.</p>')


def refused_sheet():
    return sheet(
        "<h2>Could not join Kaito's room</h2>"
        '<p class="olp" style="margin-top:8px">No player seat was free: the room filled or the duel started while you '
        'were joining. The server offered a spectator seat, so the app left.</p>'
        '<div class="btnrow"><button class="rbtn primary">Join Haru · Bo3 · No banlist</button>'
        '<button class="rbtn">Back to rooms</button></div>'
        '<p class="olp m" style="margin-top:12px">Haru\'s room is also Best of 3 and Master Rule 5, and it accepts '
        'your deck.</p>'
        '<details class="tech"><summary>Technical details</summary>Joined as spectator (type change, position 7) '
        "during the lobby.</details>")


def reconnect_bar():
    return sheet('<h2>Disconnected from the server</h2>'
                 '<p class="olp" style="margin-top:8px">The connection to EU Central · Casual closed during game 2. '
                 'EDOPro servers do not let a player return to a running duel, so this duel cannot continue. The '
                 'server sent no result before the connection closed.</p>'
                 '<div class="btnrow"><button class="rbtn primary">Review this game</button>'
                 '<button class="rbtn">Back to rooms</button></div>'
                 '<details class="tech"><summary>Technical details</summary>Socket closed by the network (no '
                 'STOC_DUEL_END) at turn 3.</details>')


SIDE_MAIN = [("Snake-Eye Ash", 3, ""), ("Diabellstar the Black Witch", 3, ""), ("Fire King High Avatar Kirin", 3, ""),
             ("Ash Blossom & Joyous Spring", 3, ""), ("Evenly Matched", 2, "from side"),
             ("Dark Ruler No More", 1, "from side"), ("Bonfire", 2, ""), ("Infinite Impermanence", 3, "")]


def siding_html():
    rows = "".join('<li><button class="dkcard"><span class="dkcn">' + n + (" ×" + str(k) if k > 1 else "") +
                   "</span>" + ('<span class="tag">' + t + "</span>" if t else "") + "</button></li>"
                   for n, k, t in SIDE_MAIN)
    return ('<section class="siding" aria-labelledby="sd-h"><h2 id="sd-h">Side deck · game 3</h2>'
            '<p class="sdtop"><span>Match <b>1–1</b> vs Kaito</span><span><b>2:41</b> left</span></p>'
            '<p class="sdtop">You lost game 2, so you choose who goes first after siding.</p>'
            '<div class="sdsum" aria-label="Changes from your registered deck"><span class="in">Evenly Matched ×2, '
            'Dark Ruler No More ×1</span><span class="outx">Bonfire ×1, Ghost Ogre &amp; Snow Rabbit ×2</span>'
            '<span class="bal">3 in, 3 out · Main 40 · Extra 15 · Side 15</span></div>'
            '<div class="sdtools"><button class="rbtn">Undo</button><button class="rbtn">As game 2</button>'
            '<button class="rbtn">As registered</button></div>'
            '<div class="seg sdseg" role="tablist"><button role="tab" aria-selected="true" class="sel">Main '
            '<span class="dkn">40</span></button><button role="tab" aria-selected="false">Extra <span class="dkn">15'
            '</span></button><button role="tab" aria-selected="false">Side <span class="dkn">15</span></button></div>'
            '<ul class="dkcards sdlist">' + rows + "</ul>"
            '<div class="sdfoot"><button class="rbtn primary">Done</button><button class="rbtn quiet">Leave match'
            "</button></div></section>")


h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=web)
h.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
INJECT = """([css, body, extra]) => {
  const st = document.createElement('style'); st.textContent = css; document.head.appendChild(st);
  if (body) { const intro = document.querySelector('.tabintro'); const parent = intro.parentElement;
    let n = intro; while (n) { const next = n.nextSibling; n.remove(); n = next; }
    parent.insertAdjacentHTML('beforeend', body); }
  if (extra) document.body.insertAdjacentHTML('beforeend', extra);
}"""
SHOTS = [("1-rooms-deck", "i=0&ltab=people", rooms_html(), ""),
         ("2-room-problems", "i=0&ltab=people", rooms_html(), room_sheet()),
         ("3-join-refused", "i=0&ltab=people", rooms_html(), refused_sheet()),
         ("4-reconnect", "i=1", "", reconnect_bar()),
         ("5-siding", "i=0&ltab=people", siding_html(), "")]
with sync_playwright() as p:
    b = p.chromium.launch()
    for vw, vh, tag in [(412, 915, ""), (360, 740, "-360")]:
        for name, q, body, extra in SHOTS:
            pg = b.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=2)
            pg.goto(f"http://127.0.0.1:{PORT}/index.html?mock=1&{q}")
            pg.wait_for_timeout(1800)
            pg.evaluate(INJECT, [CSS, body, extra])
            pg.wait_for_timeout(300)
            pg.screenshot(path=str(out / f"{name}{tag}.png"))
            pg.close()
    b.close()
print("mocks", sorted(x.name for x in out.glob("*.png")))
