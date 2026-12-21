"""Every sheet at both phone sizes, in mock mode: one screenshot each in `out_dir` and one layout check per sheet —
the panel stays inside the visual viewport, it has one scrolling body, and its action footer is on screen with 44 px
buttons. The sheets are the ones from ux6-sheets: the Online Why / deck picker / join-refused / servers sheets, the
terminal disconnect, the deck builder's Banlist and Problems, the game's pile (GY), the game menu, the primer, the log,
the deck browser, the Ask attachment sheets and Games > Export.

    HOME=/tmp/ux6-home PLAYWRIGHT_BROWSERS_PATH=~/.cache/ms-playwright \\
      uv run --no-project --with playwright==1.57.0 python -u scripts/app/web_checks/sheet_shots.py [out_dir]

Chromium is launched with HOME outside the checkout (the guard: it writes ~/.pki there) and the browser is the one
already installed. `out_dir` defaults to /tmp/ux6-sheets.
"""
from __future__ import annotations

import functools
import http.server
import sys
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.app.web_screens import launch_kwargs  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ux6-sheets")
OUT.mkdir(parents=True, exist_ok=True)
LOG = (OUT / "sheets.log").open("w", encoding="utf-8")
problems: list[str] = []


def say(line: str) -> None:
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def check(ok: bool, what: str) -> None:
    say(("PASS " if ok else "FAIL ") + what)
    if not ok:
        problems.append(what)


handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
handler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/index.html"

# ---- how to reach each sheet -----------------------------------------------------------------------------------

def ask_tab(page) -> None:
    page.click('.bbar button[data-tab="ask"]')
    page.wait_for_timeout(400)


def click(sel: str):
    def go(page) -> None:
        page.wait_for_selector(sel, timeout=15000)
        page.locator(sel).first.click()
    return go


def export_state() -> str:
    """The real Games > Export sheet (features/games/export.js) with a mock game: its HTML into the empty page."""
    return """async () => {
      const {exportSheet} = await import('/features/games/export.js');
      const x = exportSheet({mock: true, send() {}, render() {}});
      x.open({ids: ['demo-1'], game: {log: [{turn: 1}, {turn: 2}, {turn: 3}]}, what: 'game'});
      const wrap = document.createElement('div');
      wrap.id = 'ux6-export';
      wrap.innerHTML = x.html();
      document.getElementById('app').appendChild(wrap);
      return document.querySelectorAll('#ux6-export .gm-sheet').length;
    }"""


ASK_JS = """async (kind) => {
  const {askFeature} = await import('/features/ask/index.js');
  const f = askFeature({mock: true, send() {}, render() {}, say() {}, openCard() {}, watch() {}});
  f.onMessage({t: 'ask_settings', preset: 'deepseek', model: 'deepseek-chat', base_url: '',
    presets: [{id: 'deepseek', name: 'DeepSeek', needs_key: false, key: 'sk-test', default_model: 'deepseek-chat'},
              {id: 'custom', name: 'Custom endpoint', needs_key: false, base_url: 'https://example.invalid', default_model: ''}]});
  f.onMessage({t: 'ask_models', preset: 'deepseek',
    models: [{id: 'deepseek-chat'}, {id: 'deepseek-reasoner'}, {id: 'deepseek-v4.1-flash'}]});
  if (kind === 'model') f.act('ask:model', null);
  else if (kind === 'provider') f.act('ask:provider', null);
  else {
    f.act('ask:find', {getAttribute: () => 'Snake-Eye', textContent: 'Snake-Eye'});
    f.onMessage({t: 'cards', req: 'ask:find:1', rows: [
      {code: 89023486, name: 'Snake-Eye Ash', line: 'FIRE · Level 1'},
      {code: 67723438, name: 'Snake-Eyes Flamberge Dragon', line: 'FIRE · Link'}]});
  }
  const wrap = document.createElement('div');
  wrap.id = 'ux6-ask';
  wrap.innerHTML = f.sheetHTML();
  document.getElementById('app').appendChild(wrap);
  return document.querySelectorAll('#ux6-ask .ak-bsheet').length;
}"""

STORAGE_JS = """async (kind) => {
  const S = await import('/features/storage/sheet.js');
  const usage = {budget_bytes: 2000000000, trash: {bytes: 600000000, count: 5}};
  const preview = {count: 3, estimated_bytes: 900000000, protected_count: 1, protected_bytes: 200000000,
    consequences: [{text: '3 saved games will be permanently deleted.'},
                   {text: '1 game is kept because it is starred.'}]};
  let html = '';
  if (kind === 'confirm') {
    html = S.flowSheetHTML({open: true, kind: 'delete', itemKind: 'games', preview}, usage, 'storage:flow');
  } else if (kind === 'cap') {
    html = S.flowSheetHTML({open: true, kind: 'cap', capChoice: 500,
      preview: {count: 2, estimated_bytes: 300000000, consequences: [{text: '2 old games would be removed.'}]}},
      usage, 'storage:flow');
  } else {
    html = S.ageSheetHTML({ageDate: '2026-11-01'}, 'storage:flow');
  }
  const wrap = document.createElement('div');
  wrap.id = 'ux6-storage';
  wrap.innerHTML = html;
  document.getElementById('app').appendChild(wrap);
  return document.querySelectorAll('#ux6-storage .st-sheet').length;
}"""

SHOTS = [
    # name, url, setup, inject (module-rendered sheet: (js, arg)), panel, body, footer (a container whose buttons are
    # the sheet's actions), targets (extra tap targets to measure), what the sheet is
    dict(name="online-why", url="?mock=1&i=39", setup=click('[data-act="online:why"]'),
         panel='[data-close="online:closewhy"]', body=".sh-body", footer=".sh-sticky", what="Online Why"),
    dict(name="online-deck-picker", url="?mock=1&i=39", setup=click('[data-act="online:opendeck"]'),
         panel='[data-close="online:closedeck"]', body=".sh-body", targets=".deckrow", what="Online deck picker"),
    dict(name="online-servers", url="?mock=1&i=39", setup=click('[data-act="online:openservers"]'),
         panel='[data-close="online:closeservers"]', body=".sh-body", footer=".sh-sticky", what="Online servers"),
    dict(name="online-join-refused", url="?mock=1&i=42",
         panel='[data-close="online:backrooms"]', body=".sh-body", footer=".sh-sticky", what="join refused"),
    dict(name="disconnect", url="?mock=1&i=40", panel=".dcpanel", body=".sh-body",
         footer=".btnrow.sh-sticky", what="disconnect"),
    dict(name="deckbuilder-banlist", url="?mock=1&i=0&ltab=decks&dbopen=my-snake-eye-3fa21c&dbsheet=banlist",
         panel=".dbsheet", body=".mbody", targets=".blopt", what="deck builder Banlist"),
    dict(name="deckbuilder-problems", url="?mock=1&i=0&ltab=decks&dbopen=my-snake-eye-3fa21c&dbsheet=problems",
         panel=".dbsheet", body=".mbody", targets=".blprob .fix", what="deck builder Problems"),
    dict(name="gy", url="?mock=1&i=8", panel="#sheet.pilesheet", body=".sbody", footer=".sfoot", what="game GY sheet"),
    dict(name="gamemenu", url="?mock=1&i=1&gamemenu=1", panel="#gamemenu", body=".mbody", what="game menu"),
    dict(name="primer", url="?mock=1&i=0&primer=1", panel="#primersheet", body=".mbody", what="primer"),
    dict(name="log", url="?mock=1&i=1&log=1", panel="#logdrawer", body=".dbody", what="duel log"),
    dict(name="deck-browser", url="?mock=1&i=0&picker=you", panel="#decksheet", body=".mbody", what="deck browser"),
    dict(name="ask-attach", url="?mock=1&i=39", setup=lambda p: (ask_tab(p), click('[data-act="ask:attach"]')(p)),
         panel='[data-close="ask:closesheet"]', body=".sh-body", targets=".ak-arow", what="Ask attachments"),
    dict(name="ask-attach-deck", url="?mock=1&i=39",
         setup=lambda p: (ask_tab(p), click('[data-act="ask:attach"]')(p), click('[data-act="ask:attach-deck"]')(p)),
         panel='[data-close="ask:closesheet"]', body=".sh-body", what="Ask attach a deck"),
    dict(name="ask-attach-game", url="?mock=1&i=39",
         setup=lambda p: (ask_tab(p), click('[data-act="ask:attach"]')(p), click('[data-act="ask:attach-game"]')(p)),
         panel='[data-close="ask:closesheet"]', body=".sh-body", what="Ask attach a game"),
    dict(name="ask-attach-card", url="?mock=1&i=39",
         setup=lambda p: (ask_tab(p), click('[data-act="ask:attach"]')(p), click('[data-act="ask:attach-card"]')(p)),
         panel='[data-close="ask:closesheet"]', body=".sh-body", what="Ask attach a card"),
    dict(name="ask-model", url="?mock=1&i=39", inject=(ASK_JS, "model"),
         panel='[data-close="ask:closesheet"]', body=".sh-body", targets=".ak-mrow, .ak-btn", what="Ask model"),
    dict(name="ask-provider", url="?mock=1&i=39", inject=(ASK_JS, "provider"),
         panel='[data-close="ask:provback"]', body=".sh-body", targets=".ak-mrow", what="Ask provider"),
    dict(name="ask-find", url="?mock=1&i=39", inject=(ASK_JS, "find"),
         panel='[data-close="ask:closesheet"]', body=".sh-body", targets=".ak-mrow", what="Ask find"),
    dict(name="storage-confirm", url="?mock=1&i=39", inject=(STORAGE_JS, "confirm"),
         panel=".st-sheet", body=".sh-body", footer=".st-acts", what="Storage confirm"),
    dict(name="storage-cap", url="?mock=1&i=39", inject=(STORAGE_JS, "cap"),
         panel=".st-sheet", body=".sh-body", targets=".sh-sticky", what="Storage cap"),
    dict(name="storage-age", url="?mock=1&i=39", inject=(STORAGE_JS, "age"),
         panel=".st-sheet", body=".sh-body", footer=".st-acts", what="Storage age"),
    dict(name="export", url="?mock=1&i=1", setup="export", panel=".gm-sheet.gx", body=".sh-body",
         footer=".gx-foot", what="Games Export"),
]


def targets_in(page, selector: str) -> list[dict]:
    """Visible tap targets under `selector`, each as {h, y, b, t}; a matched element that is itself a button counts."""
    return page.eval_on_selector_all(selector, """els => els.flatMap(e => {
      const own = e.tagName === 'BUTTON' || e.tagName === 'LABEL' || e.tagName === 'A' ? [e]
        : [...e.querySelectorAll('button, a, label')];
      return own.filter(n => n.offsetParent).map(n => {
        const b = n.getBoundingClientRect();
        return {h: b.height, y: b.y, b: b.bottom, t: (n.textContent || '').trim().slice(0, 24)};
      });
    })""")


def run(browser, width: int, height: int) -> None:
    tag = f"{width}x{height}"
    ctx = browser.new_context(viewport={"width": width, "height": height}, is_mobile=True, has_touch=True,
                              device_scale_factor=2)
    for shot in SHOTS:
        name, label = shot["name"], shot["what"]
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(BASE + shot["url"])
        page.wait_for_timeout(900)
        try:
            if shot.get("setup") == "export":
                made = page.evaluate(export_state())
                if not made:
                    check(False, f"{tag} {label}: the Export sheet did not render")
                    page.close()
                    continue
            elif shot.get("inject"):
                fn, arg = shot["inject"]
                made = page.evaluate(fn, arg)
                if not made:
                    check(False, f"{tag} {label}: the sheet did not render")
                    page.close()
                    continue
            elif shot.get("setup"):
                shot["setup"](page)
            page.wait_for_selector(shot["panel"], timeout=5000)
            page.wait_for_timeout(400)          # sheets slide up for 240 ms
            box = page.locator(shot["panel"]).first.bounding_box()
            check(box is not None and box["y"] >= -0.5 and box["y"] + box["height"] <= height + 0.5,
                  f"{tag} {label}: stays inside the visual viewport ({box})")
            if shot.get("body"):
                body = page.locator(shot["panel"] + " " + shot["body"]).first
                check(body.count() > 0, f"{tag} {label}: has a scrolling body ({shot['body']})")
                if body.count():
                    m = body.evaluate("(e)=>({sh:e.scrollHeight,ch:e.clientHeight,ov:getComputedStyle(e).overflowY})")
                    check(m["ov"] in ("auto", "scroll"), f"{tag} {label}: the body itself scrolls ({m['ov']})")
                    if m["sh"] > m["ch"] + 1:
                        body.evaluate("(e)=>{e.scrollTop=e.scrollHeight}")
                        page.wait_for_timeout(120)
                        check(body.evaluate("(e)=>e.scrollTop") > 0, f"{tag} {label}: its last content is reachable")
            if shot.get("footer"):
                foot = page.locator(shot["panel"] + " " + shot["footer"]).first
                check(foot.count() > 0, f"{tag} {label}: its actions are a footer ({shot['footer']})")
            boxes = targets_in(page, shot["panel"] + " " + shot.get("footer", ".__none__")) \
                if shot.get("footer") else []
            if shot.get("targets"):
                boxes += targets_in(page, shot["panel"] + " " + shot["targets"])
            if shot.get("footer") or shot.get("targets"):
                check(bool(boxes), f"{tag} {label}: its actions/targets are on screen")
            for b in boxes:
                check(b["h"] >= 44 and b["y"] >= -0.5 and b["b"] <= height + 0.5,
                      f"{tag} {label}: target '{b['t']}' is 44 px on screen ({b['h']:.0f} px at {b['y']:.0f})")
            check(not errors, f"{tag} {label}: no page errors ({errors[:2]})")
            page.screenshot(path=str(OUT / f"{name}-{tag}.png"))
        except Exception as e:  # noqa: BLE001 — one broken sheet must not hide the rest
            check(False, f"{tag} {label}: {type(e).__name__}: {str(e).splitlines()[0]}")
        page.close()
    ctx.close()


with sync_playwright() as p:
    browser = p.chromium.launch(**launch_kwargs())
    for width, height in ((360, 740), (412, 915)):
        run(browser, width, height)
    browser.close()

say("")
say("RESULT " + ("PASS" if not problems else f"FAIL ({len(problems)})"))
for what in problems:
    say("  - " + what)
srv.shutdown()
sys.exit(0 if not problems else 1)
