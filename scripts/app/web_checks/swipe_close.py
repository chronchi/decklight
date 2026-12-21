# Browser check (user 2026-11-11: the sheets could not be pushed down; user 2026-12-13: from anywhere on the sheet):
# a touch drag from the pile sheet / the duel log body closes it. The shared gesture lives in web/lib/sheetgesture.js;
# the full sheet matrix (Why, join, disconnect, reduced motion, snap-back, scrolled content) is
# scripts/app/web_checks/sheet_swipe.py.
# `HOME=/tmp/ux6-home PLAYWRIGHT_BROWSERS_PATH=~/.cache/ms-playwright uv run --no-project --with playwright python
#  scripts/app/web_checks/swipe_close.py`.
import functools, http.server, threading, time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from scripts.app.web_screens import launch_kwargs
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
h.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h)
threading.Thread(target=srv.serve_forever, daemon=True).start()


def drag(cdp, x, y, dy, steps=6):
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y, "id": 1}]})
    for i in range(1, steps + 1):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove",
            "touchPoints": [{"x": x, "y": y + dy * i / steps, "id": 1}]})
        time.sleep(0.05)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


with sync_playwright() as p:
    b = p.chromium.launch(**launch_kwargs())
    ctx = b.new_context(viewport={"width": 412, "height": 915}, device_scale_factor=2, is_mobile=True, has_touch=True)
    pg = ctx.new_page()
    errs = []
    pg.on("pageerror", lambda e: errs.append(str(e)))
    base = f"http://127.0.0.1:{srv.server_address[1]}/index.html?mock=1&i=1"
    for q, sel in (("&pile=extra:you", "#sheet.pilesheet"), ("&log=1", "#logdrawer")):
        pg.goto(base + q)
        pg.wait_for_timeout(700)
        el = pg.locator(sel)
        print(sel, "open", el.count())
        if not el.count():
            continue
        bb = el.bounding_box()
        # From the middle of the sheet, not its header: the point of the change.
        drag(ctx.new_cdp_session(pg), int(bb["x"] + bb["width"] / 2), int(bb["y"] + bb["height"] / 2), 160)
        pg.wait_for_timeout(450)
        print(sel, "after swipe", pg.locator(sel).count())
    print("errors", errs)
    ctx.close()
    b.close()
srv.shutdown()
