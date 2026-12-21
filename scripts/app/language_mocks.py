"""Settings › Language mocks (docs/plans/i18n.md §4; user 2026-12-10: pt-BR first, any language later). Mock mode, no
server; the Language section is injected in the browser with the existing picker styles (.pickbtn/.pickpanel/.deckrow,
the lobby's model picker), nothing in the app changes.
1: Settings with the Language section first (closed); 2: the App language picker open; 3: the same screen in pt-BR
(hand-translated strings, to judge text length).
Run: uv run --no-project --with playwright==1.57.0 --with pillow python scripts/app/language_mocks.py web docs/ui/mocks/language"""
import subprocess, sys, time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

web, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
CHEV = '<svg class="chev" viewBox="0 0 20 20" aria-hidden="true"><path d="M5 8l5 5 5-5"/></svg>'
CHECK = '<svg viewBox="0 0 20 20" width="18" height="18" aria-hidden="true"><path d="M4.5 10.5l3.5 3.5 7.5-8" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>'
EN = {
    "h": "Language", "app": "App language", "sys": "System default", "sysval": "English",
    "hint": "System follows your phone's language. Android also lists it in Settings › Apps › decklight › Language.",
    "card": "Card text", "cardval": "English",
    "cardhint": "Card names and texts in Portuguese are not available yet; they stay in English.",
}
PT = {
    "h": "Idioma", "app": "Idioma do app", "sys": "Padrão do sistema", "sysval": "Português (Brasil)",
    "hint": "Padrão do sistema segue o idioma do celular. O Android também mostra em Configurações › Apps › decklight › Idioma.",
    "card": "Texto das cartas", "cardval": "Inglês",
    "cardhint": "Nomes e textos das cartas em português ainda não estão disponíveis; ficam em inglês.",
}
# The rest of the Settings screen in pt-BR (text nodes replaced verbatim).
PT_REST = {
    "Settings": "Configurações", "Appearance": "Aparência", "Theme": "Tema", "Dark": "Escuro", "Light": "Claro",
    "System": "Sistema", "System follows your phone's dark mode.": "Sistema segue o modo escuro do celular.",
    "Gameplay": "Jogo", "Chain responses": "Respostas em corrente", "Auto": "Auto", "All": "Todas",
    "Auto skips empty windows with nothing to respond to.": "Auto pula as janelas sem nada a que responder.",
    "Pacing": "Ritmo", "Instant": "Instantâneo", "Pause after each bot action": "Pausar após cada ação do bot",
    "Tap anywhere or press Enter to continue.": "Toque em qualquer lugar ou pressione Enter para continuar.",
    "Learning aids": "Ajudas de aprendizado", "Show win chance": "Mostrar chance de vitória",
}


def section(s, open_):
    rows = [("system", s["sys"] + " (" + s["sysval"] + ")", True), ("en", "English", False),
            ("pt-BR", "Português (Brasil)", False)]
    h = ('<section id="set-language" aria-labelledby="set-language-h"><h2 id="set-language-h">' + s["h"] + "</h2>"
         '<div class="setlbl" id="set-lang">' + s["app"] + "</div>"
         '<button class="pickbtn' + (" open" if open_ else "") + '" aria-expanded="' + str(open_).lower() + '">'
         '<span class="nm">' + s["sys"] + '</span><span class="g">' + s["sysval"] + "</span>" + CHEV + "</button>")
    if open_:
        h += '<div class="pickpanel"><div class="decklist" role="listbox" aria-labelledby="set-lang">'
        for v, label, sel in rows:
            h += ('<button role="option" aria-selected="' + str(sel).lower() + '" class="deckrow' + (" sel" if sel else "")
                  + '" lang="' + ("" if v == "system" else v) + '"><span class="nm">' + label + "</span>"
                  + (CHECK if sel else "") + "</button>")
        h += "</div></div>"
    h += ('<div class="mhint">' + s["hint"] + "</div>"
          '<div class="mrow disabled" aria-disabled="true">' + s["card"] + '<span class="sub">' + s["cardval"] + "</span></div>"
          '<div class="mhint">' + s["cardhint"] + "</div></section>")
    return h


JS = """([html, rest]) => {
  const body = document.querySelector('#settings .sbody');
  body.insertAdjacentHTML('afterbegin', html);
  if (rest) {
    document.documentElement.lang = 'pt-BR';
    const w = document.createTreeWalker(document.querySelector('#settings'), NodeFilter.SHOW_TEXT);
    for (let n; (n = w.nextNode());) { const k = n.nodeValue.trim(); if (rest[k]) n.nodeValue = n.nodeValue.replace(k, rest[k]); }
  }
  const s = document.querySelector('#settings .sbody'); if (s) s.scrollTop = 0;
}"""

srv = subprocess.Popen([sys.executable, "-m", "http.server", "8811", "--bind", "127.0.0.1", "-d", web],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(1)
shots, errs = [], []
try:
    with sync_playwright() as p:
        b = p.chromium.launch()
        ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True,
                            has_touch=True, color_scheme="dark")
        for name, strings, open_, rest in (("1-closed", EN, False, None), ("2-open", EN, True, None),
                                           ("3-pt-BR", PT, False, PT_REST)):
            pg = ctx.new_page()
            pg.on("pageerror", lambda e, n=name: errs.append(f"{n}: {e}"))
            pg.goto("http://127.0.0.1:8811/index.html?mock=1&i=27")
            pg.wait_for_timeout(900)
            pg.click(".lgear")
            pg.wait_for_timeout(500)
            if not pg.query_selector("#settings .sbody"):
                errs.append(f"{name}: settings did not open from the lobby gear")
                break
            pg.evaluate(JS, [section(strings, open_), rest])
            pg.wait_for_timeout(200)
            f = out / f"language-{name}.png"
            pg.screenshot(path=str(f))
            shots.append((name, f))
            pg.close()
        b.close()
finally:
    srv.kill()
if errs:
    sys.exit("page errors: " + "; ".join(errs))
imgs = [(n, Image.open(f)) for n, f in shots]
w, h = imgs[0][1].size
sheet = Image.new("RGB", (3 * w + 4 * 40, h + 140), (20, 19, 16))
d = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 44)
except OSError:
    font = ImageFont.load_default()
labels = {"1-closed": "1: Language section first", "2-open": "2: App language open", "3-pt-BR": "3: same screen in pt-BR"}
for i, (n, im) in enumerate(imgs):
    x = 40 + i * (w + 40)
    d.text((x, 40), labels[n], fill=(214, 207, 192), font=font)
    sheet.paste(im, (x, 120))
f = out / "language-all.png"
sheet.save(f)
print(f)
