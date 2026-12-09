"""Screenshots of the app in the current font and in Atkinson Hyperlegible / Atkinson Hyperlegible Next, with a
side-by-side PNG per screen. Preview only: web/ is served read-only and the font is injected at runtime via a
Playwright route (the woff2 bytes) plus an add_style_tag that replaces the body font-family (web/styles.css:162).

Run: uv run --no-project --with playwright==1.57.0 --with pillow python -u scripts/app/font_shots.py web <out_dir> \
        [--font <dir>]

<out_dir>/<variant>/<screen>.png, <out_dir>/side-by-side/<screen>.png and <out_dir>/index.txt. Exits 2 when a
variant's font did not load (document.fonts.check or the computed body font-family), 3 when a PNG is empty or a
variant is pixel-identical to the current font, 1 on page errors."""
import argparse
import http.server
import json
import posixpath
import sys
import threading
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageChops, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "Atkinson Shot"       # the injected @font-face family, so it can never collide with an installed font
VIEW = {"width": 412, "height": 915}
DPR = 2
LONG_CARD = 34022970           # Ext Ryzeal (611 chars in web/mock/deckbuilder.json)

# name -> page path (relative to ROOT) + query. Ask has no reply in the app's mock mode (the feature's send is a
# no-op), so its reply screen is the approved static mock that the Ask feature was built from.
SCREENS = [
    ("lobby", "web/index.html", "mock=1&i=0"),
    ("play-main", "web/index.html", "mock=1&i=1"),
    ("play-chain", "web/index.html", "mock=1&i=2"),
    ("play-select", "web/index.html", "mock=1&i=3"),
    ("play-battle", "web/index.html", "mock=1&i=5"),
    ("card-detail", "web/index.html", "mock=1&i=1&detailcode=" + str(LONG_CARD)),
    ("deck-editor", "web/index.html", "mock=1&ltab=decks&dbopen=my-snake-eye-3fa21c"),
    ("ask-reply", "docs/ui/mocks/ask/mocks.html", "v=ask-answer&bar=bottom"),
]
VARIANTS = ["current", "atkinson", "next"]
LABELS = {"current": "Current font", "atkinson": "Atkinson Hyperlegible", "next": "Atkinson Hyperlegible Next"}
FONT_FILES = {
    "atkinson": {"regular": "atkinson-400-latin.woff2", "bold": "atkinson-700-latin.woff2"},
    "next": {"regular": "atkinson-next-400-latin.woff2", "bold": "atkinson-next-700-latin.woff2"},
}


def serve(web_dir: Path):
    """Read-only server rooted at the repo (web/ and the Ask mock's /web/styles.css need both), restricted to web/
    and docs/ui/mocks/."""
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(ROOT), **kw)

        def log_message(self, *a):
            pass

        def do_GET(self):
            p = posixpath.normpath(urlsplit(self.path).path)
            if not p.startswith(("/web/", "/docs/ui/mocks/")):
                self.send_error(404, "not served")
                return
            super().do_GET()

    h = Handler
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)   # port 0: the OS hands us a free one (never 8799)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


def font_css(font_dir: Path, variant: str, base: str) -> str:
    files = FONT_FILES[variant]
    faces = "".join(
        f'@font-face {{ font-family: "{FAMILY}"; font-style: normal; font-weight: {weight}; '
        f'font-display: block; src: url("{base}/__font/{variant}/{files[key]}") format("woff2"); }}\n'
        for key, weight in (("regular", 400), ("bold", 700)))
    # Replaces the body font-family (web/styles.css:162); everything else inherits it (buttons use font: inherit).
    return faces + (
        f'body {{ font-family: "{FAMILY}", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, '
        f'"Helvetica Neue", Arial, sans-serif !important; }}\n')


def long_card_text() -> dict:
    """The real text of LONG_CARD from the deck-editor mock, so the card-detail shot shows a long, true card text
    (mock mode otherwise has only the one Ash Blossom entry in web/mock/card-text.json)."""
    cards = json.loads((ROOT / "web/mock/deckbuilder.json").read_text())["cards"]
    c = next(c for c in cards if c["code"] == LONG_CARD)
    return {"name": c["name"], "type_str": c.get("line", ""), "text": c["text"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("web", help="the web/ directory (read-only)")
    ap.add_argument("out", help="output directory")
    ap.add_argument("--font", default=str(ROOT / "data/cache/fonts/atkinson"), help="directory with the woff2 files")
    args = ap.parse_args()
    web_dir, out, font_dir = Path(args.web).resolve(), Path(args.out), Path(args.font).resolve()
    if not (web_dir / "index.html").is_file():
        sys.exit(f"not a web directory: {web_dir}")
    missing = [f for v in FONT_FILES.values() for f in v.values() if not (font_dir / f).is_file()]
    if missing:
        sys.exit(f"missing font files in {font_dir}: {missing}")

    out.mkdir(parents=True, exist_ok=True)
    for v in VARIANTS + ["side-by-side"]:
        (out / v).mkdir(exist_ok=True)
    extra_text = long_card_text()

    srv, port = serve(web_dir)
    base = f"http://127.0.0.1:{port}"
    problems, page_errors = [], []
    checks = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport=VIEW, device_scale_factor=DPR, is_mobile=True, has_touch=True)
            # The font bytes the @font-face points at: fulfilled from data/cache/fonts, never from web/.
            def font_route(route):
                parts = urlsplit(route.request.url).path.split("/")   # /__font/<variant>/<file>
                variant, name = parts[-2], parts[-1]
                f = font_dir / name
                if variant not in FONT_FILES or name not in FONT_FILES[variant].values() or not f.is_file():
                    route.fulfill(status=404, body=b"")
                    return
                route.fulfill(status=200, content_type="font/woff2", body=f.read_bytes())
            ctx.route("**/__font/**", font_route)
            # Card text for the long card-detail shot (mock/card-text.json is fetched once at boot).
            def text_route(route):
                body = json.loads((web_dir / "mock/card-text.json").read_text())
                body[str(LONG_CARD)] = extra_text
                route.fulfill(status=200, content_type="application/json", body=json.dumps(body).encode())
            ctx.route("**/mock/card-text.json*", text_route)

            n = 0
            for name, path, q in SCREENS:
                url = f"{base}/{path}?{q}"
                for variant in VARIANTS:
                    pg = ctx.new_page()
                    pg.on("pageerror", lambda e, s=f"{name}/{variant}": page_errors.append(f"{s}: {e}"))
                    # Mock mode has no card-art server: /img/<code>.jpg 404s (the <img> removes itself). Those
                    # resource errors are expected here; any other console error is a failure.
                    pg.on("console", lambda m, s=f"{name}/{variant}":
                          m.type == "error" and not m.text.startswith("Failed to load resource")
                          and page_errors.append(f"{s}: console {m.text}"))
                    pg.goto(url)
                    pg.wait_for_timeout(800)
                    if variant != "current":
                        pg.add_style_tag(content=font_css(font_dir, variant, base))
                    # Every variant waits for the same things so the only difference is the font.
                    loaded = pg.evaluate("""async ([family, inject]) => {
                        // Load both faces on purpose: a screen with no bold text never requests the 700 file, and
                        // fonts.check would then report the face as not loaded. Screenshotted text is already laid
                        // out by the time this runs.
                        if (inject) await Promise.all([
                            document.fonts.load('400 16px "' + family + '"'),
                            document.fonts.load('700 16px "' + family + '"')]);
                        await document.fonts.ready;
                        const faces = [...document.fonts].filter(f => f.family.replace(/['"]/g, '') === family)
                            .map(f => f.weight + ':' + f.status);
                        const samples = ['.lp', '.stat', '.pname', '.card', '.dtext', '.rtext', '.q', '.a',
                                         '.sheet', 'button', '#app'].map(sel => {
                            const el = document.querySelector(sel);
                            if (!el) return null;
                            const cs = getComputedStyle(el);
                            return sel + ' => ' + cs.fontFamily.split(',')[0].replace(/['"]/g, '');
                        }).filter(Boolean);
                        return {ok400: document.fonts.check('400 16px "' + family + '"'),
                                ok700: document.fonts.check('700 16px "' + family + '"'),
                                body: getComputedStyle(document.body).fontFamily.replace(/['"]/g, ''),
                                faces, samples};
                    }""", [FAMILY, variant != "current"])
                    pg.wait_for_timeout(250)
                    shot = out / variant / f"{name}.png"
                    pg.screenshot(path=str(shot))
                    pg.close()
                    n += 1
                    print(f"{n}/{len(SCREENS) * len(VARIANTS)} {name} {variant}", flush=True)
                    checks[f"{name}/{variant}"] = loaded
                    if variant == "current":
                        if FAMILY.lower() in loaded["body"].lower():
                            problems.append(f"{name}/current: the page already uses {FAMILY}")
                    else:
                        if not (loaded["ok400"] and loaded["ok700"]):
                            problems.append(f"{name}/{variant}: document.fonts.check failed (400={loaded['ok400']}, "
                                            f"700={loaded['ok700']}, faces={loaded['faces']})")
                        if FAMILY.lower() not in loaded["body"].lower():
                            problems.append(f"{name}/{variant}: body font-family is {loaded['body']!r}")
                        if not any(FAMILY.lower() in s.lower() for s in loaded["samples"]):
                            problems.append(f"{name}/{variant}: no sampled element uses {FAMILY}")
            browser.close()
    finally:
        srv.shutdown()
        srv.server_close()

    # Every PNG non-empty; each variant must differ from the current font (a pixel-identical shot means no font).
    diffs = {}
    for name, _, _ in SCREENS:
        cur = Image.open(out / "current" / f"{name}.png").convert("RGB")
        row = []
        for variant in VARIANTS[1:]:
            img = Image.open(out / variant / f"{name}.png").convert("RGB")
            if img.size != cur.size:
                problems.append(f"{name}/{variant}: size {img.size} != current {cur.size}")
                continue
            diff = ImageChops.difference(cur, img)
            bbox = diff.getbbox()
            # luminance >= 9 differs visibly; a handful of changed px would mean the font barely applied.
            changed = 0 if bbox is None else sum(diff.convert("L").histogram()[9:])
            row.append((variant, bbox, changed))
            if changed < 100:
                problems.append(f"{name}/{variant}: pixel-identical to the current font ({changed} changed px)")
        for variant in VARIANTS:
            f = out / variant / f"{name}.png"
            if f.stat().st_size == 0:
                problems.append(f"{name}/{variant}: empty PNG")
        images = [cur] + [Image.open(out / v / f"{name}.png").convert("RGB") for v in VARIANTS[1:]]
        diffs[name] = (row, images)

    def label_font(size):
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                  "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"):
            if Path(p).is_file():
                return ImageFont.truetype(p, size)
        return ImageFont.load_default(size=size)
    lf = label_font(26)
    strip, gap = 46, 8
    for name, _, _ in SCREENS:
        row, images = diffs[name]
        w, h = images[0].size
        sheet = Image.new("RGB", (w * len(images) + gap * (len(images) - 1), h + strip), (24, 24, 24))
        d = ImageDraw.Draw(sheet)
        for i, (variant, img) in enumerate(zip(VARIANTS, images)):
            x = i * (w + gap)
            sheet.paste(img, (x, strip))
            d.rectangle([x, 0, x + w - 1, strip - 1], fill=(38, 38, 38))
            d.text((x + 12, 9), LABELS[variant], font=lf, fill=(233, 228, 216))
        dest = out / "side-by-side" / f"{name}.png"
        sheet.save(dest)
        print("side-by-side", dest, flush=True)

    lines = [f"screens={len(SCREENS)} variants={len(VARIANTS)} dpr={DPR} viewport={VIEW['width']}x{VIEW['height']}",
             f"font dir: {font_dir}", f"long card text: {extra_text['name']} ({len(extra_text['text'])} chars)",
             "note: the Analysis screen is not shot: no analysis mock exists in web/mock/ or docs/ui/mocks/.",
             ""]
    for name, path, q in SCREENS:
        row, _ = diffs[name]
        parts = [f"{name}: {path}?{q}"]
        for variant in VARIANTS:
            f = out / variant / f"{name}.png"
            c = checks[f"{name}/{variant}"]
            parts.append(f"  {variant}/{name}.png {f.stat().st_size} B  "
                         f"faces={','.join(c['faces']) or '-'} samples={'; '.join(c['samples'][:4])}")
        for variant, bbox, changed in row:
            parts.append(f"  diff current vs {variant}: {changed} px, bbox={bbox}")
        parts.append(f"  side-by-side/side-by-side/{name}.png")
        lines += parts
    (out / "index.txt").write_text("\n".join(lines) + "\n")

    print(f"\nfont checks: {len(checks)} (styles sampled per shot)")
    print("page errors:", page_errors or "none")
    print("problems:", problems or "none")
    if problems:
        sys.exit(3 if any("pixel-identical" in p or "empty PNG" in p or "size " in p for p in problems) else 2)
    if page_errors:
        sys.exit(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
