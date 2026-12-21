"""Settings reorganization mock (user 2026-12-10: "check the whole settings page … UI/UX best practices"; plan
docs/plans/i18n.md Revision 1). Mock mode, no server; the proposed page is built in the browser by moving the existing
nodes and adding rows with the existing classes (.seg, .mrow, .pickbtn, .packid/.packnote, .field-group), nothing in
the app changes. Output: the current page and the proposal side by side, full height.
Order: General (Language, Card text, Theme, Duelist name) → Gameplay → Learning aids → Cards → Downloads & storage →
About. Sound placeholder removed.
Run: uv run --no-project --with playwright==1.57.0 --with pillow python scripts/app/settings_mocks.py web docs/ui/mocks/settings"""
import subprocess, sys, time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>'
NEXT = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M8 5l5 5-5 5"/></svg>'
EXT = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M8 5h7v7M15 5l-9 9"/></svg>'
CSS = """
#settings .mk-row { display: flex; align-items: center; gap: 12px; width: 100%; min-height: 48px; font-size: 15px; }
#settings .mk-row .g { margin-left: auto; }
#settings .mk-row .chev { margin-left: 4px; }
#settings a.mk-row { color: var(--text); text-decoration: none; }
#settings .mk-gap { height: 14px; }
#settings details.mk-more summary { list-style: none; min-height: 44px; display: flex; align-items: center;
  font-size: 13px; color: var(--muted); cursor: pointer; }
#settings details.mk-more summary .chev { margin-left: auto; }
"""
GENERAL = ('<section id="set-general" aria-labelledby="set-general-h"><h2 id="set-general-h">General</h2>'
           '<div class="setlbl" id="set-lang">App language</div>'
           '<button class="pickbtn" aria-expanded="false"><span class="nm">System default</span>'
           '<span class="g">English</span>' + CHEV + "</button>"
           '<div class="mhint">System follows your phone\'s language.</div>'
           '<div class="setlbl" id="set-cardlang">Card text</div>'
           '<div class="seg" role="radiogroup" aria-labelledby="set-cardlang">'
           '<button role="radio" aria-checked="true" class="sel">Same as app</button>'
           '<button role="radio" aria-checked="false">English</button></div>'
           '<div class="mhint">Cards without a translation in your language show English.</div>'
           '<div id="mk-theme"></div><div id="mk-name"></div></section>')
DOWNLOADS = ('<section id="set-downloads" aria-labelledby="set-downloads-h"><h2 id="set-downloads-h">Downloads &amp; storage</h2>'
             '<section class="field-group"><h3 class="flabel">Card art</h3>'
             '<p class="packnote">8,412 of 13,940 images saved · 1.1 GB · waiting for Wi-Fi</p>'
             '<div class="mk-row"><button class="linkbtn">Pause</button><button class="linkbtn">Download on mobile data</button></div>'
             "</section>"
             '<section class="field-group packpanel"><h3 class="flabel">Card pack</h3>'
             '<p class="packnote">Up to date · installed 2 Nov 2026</p>'
             '<button class="pickbtn packrow"><span class="nm">Check for updates</span><span class="g">Online</span></button>'
             '<details class="mk-more"><summary>Version details' + CHEV + "</summary>"
             '<p class="packnote">cards-2026-11-02 · 12 cards · 12 scripts</p>'
             '<button class="linkbtn">Roll back to the 26 Oct 2026 pack</button></details>'
             "</section><div id=\"mk-dm\"></div></section>")
ABOUT = ('<section id="set-about" aria-labelledby="set-about-h"><h2 id="set-about-h">About</h2>'
         '<div class="mk-row">decklight<span class="g">v0.4.0 · build 4001</span></div>'
         '<a class="mk-row" href="#">Source code (GitHub)<span class="g"></span>' + EXT + "</a>"
         '<a class="mk-row" href="#">Card data and images: YGOPRODeck<span class="g"></span>' + EXT + "</a>"
         '<button class="mk-row">Open-source licences<span class="g">AGPL-3.0 and others</span>' + NEXT + "</button>"
         '<p class="setnote">Engine: EDOPro\'s ygopro-core. Card data and scripts: Project Ignis. Rust core: tsoj.</p>'
         "</section>")
JS = """([general, downloads, about]) => {
  const q = (s) => document.querySelector(s);
  const body = q('#settings .sbody');
  body.insertAdjacentHTML('afterbegin', general);
  // Theme (label, seg, hint) from Appearance; Duelist name from Profile.
  const app = q('#set-appearance'); const th = q('#mk-theme');
  [...app.children].slice(1).forEach((n) => th.before(n)); th.remove(); app.remove();
  const prof = q('#set-profile'); const nm = q('#mk-name');
  const fg = prof.querySelector('.field-group'); fg.querySelector('.flabel').className = 'setlbl';
  nm.replaceWith(fg); prof.remove();
  q('#set-sound').remove();
  // Cards keeps the Card art switch; the pack and the Describe download move to Downloads & storage.
  const cards = q('#set-cards');
  cards.insertAdjacentHTML('afterend', downloads);
  const dm = [...cards.children].find((n) => /Describe a card/.test(n.textContent) && !n.matches('h2'));
  cards.querySelector('.packpanel').remove();
  const hint = cards.querySelector('.mrow.tog .th'); if (hint) hint.textContent = 'Card images from YGOPRODeck, saved on this device.';
  if (dm) q('#mk-dm').replaceWith(dm); else q('#mk-dm').remove();
  q('#set-about').outerHTML = about;
  body.scrollTop = 0;
}"""

srv = subprocess.Popen([sys.executable, "-m", "http.server", "8813", "--bind", "127.0.0.1", "-d", web],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
shots, errs = [], []
try:
    with sync_playwright() as p:
        b = p.chromium.launch()
        for name, proposed in (("current", False), ("proposed", True)):
            ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True,
                                has_touch=True, color_scheme="dark")
            pg = ctx.new_page()
            pg.on("pageerror", lambda e, n=name: errs.append(f"{n}: {e}"))
            pg.goto("http://127.0.0.1:8813/index.html?mock=1&i=27")
            pg.wait_for_timeout(900)
            pg.click(".lgear")
            pg.wait_for_timeout(500)
            if proposed:
                pg.add_style_tag(content=CSS)
                pg.evaluate(JS, [GENERAL, DOWNLOADS, ABOUT])
                pg.wait_for_timeout(200)
            h = pg.evaluate("() => document.querySelector('#settings .sbody').scrollHeight + 80")
            pg.set_viewport_size({"width": 412, "height": h})
            pg.wait_for_timeout(300)
            f = out / f"settings-{name}.png"
            pg.screenshot(path=str(f), full_page=True)
            shots.append((name, f))
            ctx.close()
        b.close()
finally:
    srv.kill()
if errs:
    sys.exit("page errors: " + "; ".join(errs))
imgs = [(n, Image.open(f)) for n, f in shots]
w = max(im.size[0] for _, im in imgs)
h = max(im.size[1] for _, im in imgs)
sheet = Image.new("RGB", (2 * w + 3 * 40, h + 140), (20, 19, 16))
d = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 44)
except OSError:
    font = ImageFont.load_default()
for i, (n, im) in enumerate(imgs):
    x = 40 + i * (w + 40)
    d.text((x, 40), {"current": "Current", "proposed": "Proposed"}[n], fill=(214, 207, 192), font=font)
    sheet.paste(im, (x, 120))
f = out / "settings-compare.png"
sheet.save(f)
print(f)
