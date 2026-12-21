"""Review shots of the real Storage screen and shared sheets (web/features/storage) at 360 and 412 px in en and
pt-BR, with the same contrast/overflow check as scripts/app/storage_mocks.py. The HTML comes from
scripts/app/storage_ui_render.mjs (the feature rendered with fixture server replies), styled by web/styles.css,
features/games/games.css and features/storage/storage.css, so the shots and the app share one implementation.

Run: uv run --no-project --with playwright==1.57.0 python -u scripts/app/storage_ui_shots.py [out_dir]
Writes out_dir/<screen>-<lang>-<width>.png and out_dir/problems.txt.
"""
from __future__ import annotations

import glob, http.server, json, os, subprocess, sys, threading, time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / f"storage-ui-{time.strftime('%Y%m%d-%H%M%S')}"
out.mkdir(parents=True, exist_ok=True)
html_dir = out / "html"
subprocess.run(["node", str(ROOT / "scripts/app/storage_ui_render.mjs"), str(html_dir)], check=True, cwd=ROOT)
screens = json.loads((html_dir / "index.json").read_text())

CHECK = (open(ROOT / "scripts/app/storage_mocks.py", encoding="utf-8").read()
         .split('CHECK = """', 1)[1].split('"""', 1)[0].replace("\\\\", "\\"))

STYLE = """<!doctype html><html lang="%s" style="background:#141310"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#141310"><meta name="color-scheme" content="dark">
<link rel="stylesheet" href="/styles.css"><link rel="stylesheet" href="/features/ask/ask.css">
<link rel="stylesheet" href="/features/games/games.css"><link rel="stylesheet" href="/features/storage/storage.css">
</head><body>%s</body></html>"""


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT / "web"), **kw)

    def do_GET(self):
        name = self.path.split("?")[0]
        if name.startswith("/__ui/"):
            file = html_dir / (Path(name).name + ".html")
            if not file.is_file():
                self.send_error(404)
                return
            lang = "pt-BR" if name.endswith("-pt-BR") else "en"
            body = (STYLE % (lang, file.read_text(encoding="utf-8"))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

problems, ratios = [], []
with sync_playwright() as p:
    try:
        b = p.chromium.launch()
    except Exception:
        pats = ["~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell",
                "~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome"]
        found = [f for pat in pats for f in sorted(glob.glob(os.path.expanduser(pat)), reverse=True)]
        b = p.chromium.launch(executable_path=found[0]) if found else p.chromium.launch()
    for name in screens:
        for width, height in ((412, 915), (360, 800)):
            ctx = b.new_context(viewport={"width": width, "height": height}, device_scale_factor=2 if width == 412 else 1,
                                is_mobile=True, has_touch=True, color_scheme="dark")
            pg = ctx.new_page()
            errs = []
            pg.on("pageerror", lambda e: errs.append(str(e)))
            pg.goto(f"http://127.0.0.1:{port}/__ui/{name}")
            pg.wait_for_load_state("networkidle")
            pg.evaluate("() => document.fonts.ready")
            pg.wait_for_timeout(120)
            res = pg.evaluate(CHECK)
            for item in res["items"]:
                ratios.append((name, width, item))
                if item["ratio"] < 4.5:
                    problems.append(f'{name}-{width}: {item["ratio"]}:1  {item["text"]!r} ({item["cls"]})')
            problems.extend(f"{name}-{width}: overflow {o}" for o in res["overflows"])
            problems.extend(f"{name}-{width}: page errors: {'; '.join(errs)}" for _ in [0] if errs)
            pg.screenshot(path=str(out / f"{name}-{width}.png"))
            ctx.close()
    b.close()
srv.shutdown()

(out / "problems.txt").write_text("\n".join(problems) + ("\n" if problems else ""), encoding="utf-8")
print(f"{len(screens)} screens x 2 widths -> {out}")
low = [r for r in ratios if r[2]["ratio"] < 4.5]
print(f"text elements: {len(ratios)}; below 4.5:1: {len(low)}")
if problems:
    print("PROBLEMS:")
    print("\n".join(problems))
    raise SystemExit(1)
print("all contrast and overflow checks pass")
