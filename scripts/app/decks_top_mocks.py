"""Decks tab hierarchy mocks (user 2026-11-28: the four top buttons have equal weight). Mock mode, no server; the
variants are CSS/DOM edits applied in the browser, nothing in the app changes.
A: "+" in the header opens an "Add a deck" sheet (New deck + the three import rows); B: extended floating
"New deck" button that opens the same sheet. Both: search first, then Ready/Drafts as one segmented control.
Run: uv run --no-project --with playwright==1.57.0 --with pillow python scripts/app/decks_top_mocks.py web docs/ui/mocks/decks"""
import subprocess, sys, time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
COMMON_CSS = """
.dbtop { display: none !important; }
[data-feature=deckbuilder] .dbsearch { margin: 16px 0 10px; }
.dblibseg { padding: 3px !important; gap: 0 !important; border: 1px solid var(--line-2) !important; border-radius: 12px;
  background: rgba(var(--well-rgb), calc(0.5 * var(--well-k))); margin: 0 0 6px; }
.dblibseg button { min-height: 40px !important; border: 0 !important; border-radius: 9px !important; background: transparent !important; }
.dblibseg button.sel { background: rgba(var(--accent-rgb), 0.16) !important; color: var(--accent) !important; }
.mocknote, [class*=mockstep] { display: none !important; }
"""
A_CSS = """
.mk-plus { position: absolute; left: 16px; top: 50%; transform: translateY(-50%); width: 44px; height: 44px;
  border-radius: 12px; display: grid; place-items: center; color: var(--accent);
  box-shadow: inset 0 0 0 1px rgba(var(--accent-rgb), 0.55); background: var(--accent-tint); }
.mk-plus svg { width: 22px; height: 22px; }
"""
B_CSS = """
.mk-fab { position: fixed; right: 16px; bottom: calc(57px + 16px); height: 52px; padding: 0 20px 0 16px; border-radius: 16px;
  display: flex; align-items: center; gap: 8px; font-size: 15px; font-weight: 500; color: var(--bg); background: var(--accent);
  box-shadow: 0 6px 18px rgba(0, 0, 0, 0.45); z-index: 50; }
.mk-fab svg { width: 20px; height: 20px; }
"""
PLUS = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>'
JS_COMMON = """() => {
  const seg = document.querySelector('.dblibseg'), search = document.querySelector('[data-feature=deckbuilder] .dbsearch');
  search.after(seg);
  document.querySelectorAll('body *').forEach(n => { if (/^mock \\d+\\/\\d+/.test(n.textContent.trim()) && n.children.length === 0) n.style.display = 'none'; });
}"""
JS_A = """(plus) => { const h = document.querySelector('.lhead'); h.style.position = 'relative';
  const b = document.createElement('button'); b.className = 'mk-plus'; b.setAttribute('aria-label', 'Add a deck'); b.innerHTML = plus; h.appendChild(b); }"""
JS_B = """(plus) => { const b = document.createElement('button'); b.className = 'mk-fab'; b.innerHTML = plus + '<span>New deck</span>';
  document.body.appendChild(b); }"""
JS_SHEET = """() => {
  const box = document.querySelector('.dbimport'), first = box.querySelector('.dbimportrow');
  const row = first.cloneNode(true); row.querySelector('.tt').textContent = 'New deck';
  row.querySelector('.ts').textContent = 'Start empty and add cards'; box.prepend(row);
  const title = [...document.querySelectorAll('*')].find(n => n.children.length === 0 && n.textContent.trim() === 'Import deck');
  if (title) title.textContent = 'Add a deck';
  const help = document.querySelector('.dbhelp'); if (help) help.textContent = 'New and imported decks open as drafts.';
}"""

srv = subprocess.Popen([sys.executable, "-m", "http.server", "8799", "--bind", "127.0.0.1", "-d", web],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
shots, errs = [], []
try:
    with sync_playwright() as p:
        b = p.chromium.launch()
        for theme in ("dark",):
            ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True,
                                has_touch=True, color_scheme=theme)
            for name, q, css, js in (("A", "ltab=decks", A_CSS, JS_A), ("B", "ltab=decks", B_CSS, JS_B),
                                     ("A-sheet", "ltab=decks&dbsheet=import", A_CSS, JS_A)):
                pg = ctx.new_page()
                pg.on("pageerror", lambda e, n=name: errs.append(f"{n}: {e}"))
                pg.goto(f"http://127.0.0.1:8799/index.html?mock=1&i=0&{q}")
                pg.wait_for_timeout(900)
                pg.add_style_tag(content=COMMON_CSS + css)
                pg.evaluate(JS_COMMON)
                pg.evaluate(js, PLUS)
                if "sheet" in name:
                    pg.evaluate(JS_SHEET)
                pg.wait_for_timeout(200)
                f = out / f"decks-top-{name}{'' if theme == 'dark' else '-light'}.png"
                pg.screenshot(path=str(f))
                shots.append((theme, name, f))
                pg.close()
            ctx.close()
        b.close()
finally:
    srv.kill()
if errs:
    sys.exit("page errors: " + "; ".join(errs))
# One sheet per theme for phone review: A | B | the shared sheet, labelled.
for theme in ("dark",):
    imgs = [(n, Image.open(f)) for t, n, f in shots if t == theme]
    w, h = imgs[0][1].size
    bg = (20, 19, 16) if theme == "dark" else (245, 241, 232)
    fg = (214, 207, 192) if theme == "dark" else (42, 39, 33)
    sheet = Image.new("RGB", (3 * w + 4 * 40, h + 140), bg)
    d = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 44)
    except OSError:
        font = ImageFont.load_default()
    labels = {"A": "A: + in the header (left)", "B": "B: floating New deck", "A-sheet": "A and B: Add a deck sheet"}
    for i, (n, im) in enumerate(imgs):
        x = 40 + i * (w + 40)
        d.text((x, 40), labels[n], fill=fg, font=font)
        sheet.paste(im, (x, 120))
    f = out / f"decks-top-AB{'' if theme == 'dark' else '-light'}.png"
    sheet.save(f)
    print(f)
