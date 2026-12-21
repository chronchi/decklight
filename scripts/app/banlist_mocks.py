"""Deck banlist mocks: the Decks list and the deck page name the banlist a deck is checked against, tiles carry
Forbidden/Limited/Semi-limited badges, a Banlist sheet picks the list (each row says what that list means for this
deck), and a Problems sheet lists every card over the limit. Drawn on the real deck builder in mock mode
(web/features/deckbuilder/mock.js) with DOM edits, at 412x915 and 360x740, English.

The numbers are real: My Snake-Eye (web/mock/deckbuilder.json) against EDOPro's lists at ProjectIgnis/LFLists
038204fb (2026-12-04), aliases folded through BabelCDB: TCG 2026.10 6 cards over, OCG 7, Traditional 2, Worlds 9,
GOAT 2005.4 39 (a whitelist), no banlist 0.

Run: uv run --no-project --with playwright==1.57.0 python scripts/app/banlist_mocks.py [web] [out]"""
import subprocess, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
web = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "web")
out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "docs/ui/mocks/banlist")
out.mkdir(parents=True, exist_ok=True)
D = "my-snake-eye-3fa21c"

# TCG 2026.10 for this deck: name -> (limit, copies).
TCG = {
    "Original Sinful Spoils - Snake-Eye": (0, 3), "Bonfire": (1, 3), "Called by the Grave": (0, 1),
    "Crossout Designator": (0, 1), "Apollousa, Bow of the Goddess": (0, 1),
    "Number 41: Bagooska the Terribly Tired Tapir": (0, 1),
    "One for One": (1, 1), "Harpie's Feather Duster": (1, 1), "Linkuriboh": (1, 1),
}
LISTS = [("TCG 2026.10", "6 cards over the limit", True), ("OCG 2026.10", "7 cards over the limit", False),
         ("Traditional 2026.10", "2 cards over the limit", False), ("Worlds 2026.10", "9 cards over the limit", False),
         ("GOAT 2005.4", "38 not in this format, 1 forbidden", False), ("No banlist", "Legal", False)]

CSS = """
.blpill { display:inline-flex; align-items:center; gap:6px; min-height:32px; padding:0 12px; border-radius:16px;
  border:1px solid var(--line); background:transparent; color:var(--text); font:inherit; font-size:14px; white-space:nowrap; flex:none; }
.blpill svg { width:14px; height:14px; stroke:var(--muted); fill:none; stroke-width:2; }
.dbsub { flex-wrap: wrap; row-gap: 8px; }
.dbsub .blrow { flex-basis:100%; display:flex; align-items:center; gap:10px; min-width:0; }
.dbsub .blrow .dbbad { min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:14px; }
.blb { position:absolute; left:0; right:0; top:4px; padding:3px 0; text-align:center; font-size:11px; line-height:14px;
  background:rgba(12,11,10,0.88); color:var(--text); letter-spacing:.03em; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.blb.over { color:var(--danger); }
.dbcard:has(.blb) .dbn { top:28px; }
.blrow .see { flex:none; border:0; background:transparent; color:var(--accent); font:inherit; font-size:14px; padding:8px 0; min-height:40px; }
.dbtile.over .dbcard { box-shadow: 0 0 0 2px rgba(var(--danger-rgb),0.75); }
.dbcard { position:relative; }
.blopt { display:flex; align-items:center; gap:14px; width:100%; min-height:56px; padding:8px 4px; border:0;
  border-bottom:1px solid var(--line); background:transparent; color:var(--text); font:inherit; text-align:left; }
.blopt .r { width:20px; height:20px; border-radius:50%; border:2px solid var(--muted); flex:none; position:relative; }
.blopt[aria-checked=true] .r { border-color:var(--accent); }
.blopt[aria-checked=true] .r::after { content:""; position:absolute; inset:3px; border-radius:50%; background:var(--accent); }
.blopt .tx { display:flex; flex-direction:column; gap:2px; min-width:0; }
.blopt .nm { font-size:15px; } .blopt .s { font-size:13px; color:var(--muted); }
.blopt .s.bad { color:var(--danger); }
.blnote { margin:14px 0 4px; font-size:13px; line-height:1.5; color:var(--muted); }
.blprob { display:flex; align-items:center; gap:12px; min-height:56px; padding:8px 0; border-bottom:1px solid var(--line); }
.blprob .tx { display:flex; flex-direction:column; gap:2px; min-width:0; flex:1; }
.blprob .nm { font-size:15px; color:var(--text); } .blprob .s { font-size:13px; color:var(--danger); }
.blprob .fix { flex:none; min-height:40px; padding:0 14px; border-radius:20px; border:1px solid var(--line);
  background:transparent; color:var(--accent); font:inherit; font-size:14px; }
"""
CHEV = '<svg viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg>'


def status(limit):
    return {0: "Forbidden", 1: "Limited", 2: "Semi-limited"}[limit]


JS_PAGE = """([tcg, chev]) => {
  const sub = document.querySelector('.dbsub');
  sub.querySelector('.lg').remove();
  const row = document.createElement('div'); row.className = 'blrow';
  row.innerHTML = '<button class="blpill" aria-haspopup="dialog">TCG 2026.10' + chev + '</button>' +
    '<span class="dbbad">6 over the limit</span><button class="see">See all</button>';
  sub.appendChild(row);
  for (const b of document.querySelectorAll('.dbcard')) {
    const v = tcg[b.dataset.name]; if (!v) continue;
    const [lim, n] = v; const over = n > lim;
    const word = {0: 'Forbidden', 1: 'Limited', 2: 'Semi-limited'}[lim];
    const s = document.createElement('span'); s.className = 'blb' + (over ? ' over' : '');
    s.textContent = (over && lim > 0 ? '! ' : '') + word;
    b.appendChild(s); if (over) b.closest('.dbtile').classList.add('over');
  }
}"""

JS_LIST = """() => {
  const lg = document.querySelector('.dbrow .lg');
  lg.innerHTML = '<span class="dbbad">Not legal in TCG 2026.10 · 6 cards</span>';
}"""


def sheet_js(title, body, foot=""):
    return """([title, body, foot]) => {
  const s = document.createElement('div');
  s.innerHTML = '<div class="dbscrim"></div><div class="dbsheet" role="dialog" aria-modal="true" aria-label="' + title + '">' +
    '<div class="grab" aria-hidden="true"></div><div class="mhead"><span class="mtitle">' + title + '</span>' +
    '<button class="iconbtn" aria-label="Close"><svg viewBox="0 0 24 24" width="20" height="20" stroke="currentColor" fill="none" stroke-width="2"><path d="M6 6l12 12M18 6L6 18"/></svg></button></div>' +
    '<div class="mbody">' + body + '</div>' + (foot ? '<div class="dbfoot">' + foot + '</div>' : '') + '</div>';
  document.body.append(...s.childNodes);
}""", [title, body, foot]


def banlist_body():
    rows = "".join(
        f'<button class="blopt" role="radio" aria-checked="{"true" if sel else "false"}"><span class="r"></span>'
        f'<span class="tx"><span class="nm">{n}</span><span class="s{"" if s == "Legal" or s.endswith("rules") else " bad"}">'
        f'{"✓ " if s == "Legal" else ""}{s}</span></span></button>' for n, s, sel in LISTS)
    note = ('<p class="blnote">The lists come from EDOPro (October 2026) and update with the app. A room checks your '
            'deck against its own list when you join. Speed Duel and Rush Duel use other rules and are not offered '
            'here.</p>')
    return '<div role="radiogroup" aria-label="Banlist">' + rows + "</div>" + note


def problems_body():
    over = [(k, v) for k, v in TCG.items() if v[1] > v[0]]
    rows = "".join(
        f'<div class="blprob"><span class="tx"><span class="nm">{k}</span><span class="s">{status(lim)} in TCG '
        f'2026.10 · you have {n}, the limit is {lim}</span></span><button class="fix">'
        f'{"Remove" if lim == 0 else f"Keep {lim}"}</button></div>' for k, (lim, n) in over)
    return ('<p class="blnote" style="margin-top:0">6 cards are over the limit of TCG 2026.10. The deck stays as '
            'it is; rooms on this list refuse it until these are fixed.</p>' + rows)


def main():
    srv = subprocess.Popen([sys.executable, "-m", "http.server", "8798", "--bind", "127.0.0.1", "-d", web],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    shots = [
        ("01-decks-list", "ltab=decks", [(JS_LIST, None)]),
        ("02-deck-page", f"ltab=decks&dbopen={D}", [(JS_PAGE, [TCG, CHEV])]),
        ("03-banlist-sheet", f"ltab=decks&dbopen={D}", [(JS_PAGE, [TCG, CHEV]), sheet_js("Banlist", banlist_body())]),
        ("04-problems-sheet", f"ltab=decks&dbopen={D}",
         [(JS_PAGE, [TCG, CHEV]), sheet_js("Over the limit in TCG 2026.10", problems_body())]),
    ]
    try:
        with sync_playwright() as p:
            b = p.chromium.launch()
            for vw, vh, tag in [(412, 915, ""), (360, 740, "-360")]:
                ctx = b.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=2, is_mobile=True,
                                    has_touch=True)
                for name, q, steps in shots:
                    pg = ctx.new_page()
                    pg.goto(f"http://127.0.0.1:8798/index.html?mock=1&i=0&{q}")
                    pg.wait_for_timeout(1200)
                    pg.add_style_tag(content=CSS)
                    for js, arg in steps:
                        pg.evaluate(js, arg)
                    pg.wait_for_timeout(200)
                    pg.screenshot(path=str(out / f"{name}{tag}.png"))
                    print(f"{name}{tag}")
                    pg.close()
            b.close()
    finally:
        srv.terminate()


main()
