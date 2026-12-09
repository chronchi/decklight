"""Turns view mock screenshots (docs/ui/mocks/turns/mocks.html), phone size 412x915.
Run: uv run --no-project --with playwright==1.57.0 python -u scripts/app/turns_mock_shots.py <out_dir> [name,name...]

A (top and scrolled to the last turns), B (mistakes and all-mine), C (timeline and the expanded raw view), then C end to end
(c1-c6: unreviewed, reviewing, reviewed, a swing tapped, a turn opened, Watch at a marked decision).
Each alternative's PNG carries its letter in the top-right corner (A/B/C in the page)."""
import http.server, sys, threading
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/ui/mocks/turns/png"
out.mkdir(parents=True, exist_ok=True)

# (file name, ?v= screen, scrollTop of .scroll)
SHOTS = [
    ("01-a", "a", 0),
    ("02-a-scrolled", "a", 1330),
    ("03-b", "b", 0),
    ("04-b-all", "b-all", 0),
    ("05-c", "c", 0),
    ("06-c-raw", "c-raw", 468),
    # C end to end: before Review, Review running, reviewed, a swing tapped (chart, then its turn), a turn opened,
    # Watch at a marked decision. A string scroll is a selector scrolled to the top.
    ("c1-unreviewed", "c1-unreviewed", 0),
    ("c2-reviewing", "c2-reviewing", 0),
    ("c3-reviewed", "c3-reviewed", 0),
    ("c4-swing", "c4-swing", 0),
    ("c4b-swing-turn", "c4-swing", ".ts-trow.sel"),
    ("c5-turn", "c5-turn", ".gm-turn.open"),
    ("c6-watch", "c6-watch", 0),
]
if len(sys.argv) > 2:
    wanted = set(sys.argv[2].split(","))
    SHOTS = [s for s in SHOTS if s[0] in wanted]

class Quiet(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()

errs = []
with sync_playwright() as p:
    b = p.chromium.launch()
    for i, (name, view, scroll) in enumerate(SHOTS, 1):
        pg = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2)
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.goto(f"http://127.0.0.1:{port}/docs/ui/mocks/turns/mocks.html?v={view}")
        pg.wait_for_timeout(900)
        if isinstance(scroll, str):
            pg.eval_on_selector(scroll, "el => { const s = document.querySelector('.scroll'); s.scrollTop = el.getBoundingClientRect().top + s.scrollTop - 60; }")
            pg.wait_for_timeout(250)
        elif scroll:
            pg.eval_on_selector(".scroll", "(el, y) => { el.scrollTop = y; }", scroll)
            pg.wait_for_timeout(250)
        pg.screenshot(path=str(out / (name + ".png")))
        pg.close()
        print(f"{i}/{len(SHOTS)} {name} ({view}, scroll {scroll})", flush=True)
    b.close()
srv.shutdown()
print("errors", errs)
sys.exit(1 if errs else 0)
