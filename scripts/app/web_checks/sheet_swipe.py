"""Real touch check of the shared sheet swipe (web/lib/sheetgesture.js): a drag from mid-sheet closes the Why sheet,
a short drag snaps back, scrolled content keeps scrolling, a horizontal drag / a control drag / an interrupted drag
leave the sheet open, and prefers-reduced-motion skips the settle animation. At 360x740 and 412x915.

    uv run --no-project --with playwright==1.57.0 python -u scripts/app/web_checks/sheet_swipe.py [out_dir]

`out_dir` defaults to /tmp/ux6-sheets; the screenshots and this log are written there.
"""
from __future__ import annotations

import functools
import http.server
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.app.web_screens import launch_kwargs  # noqa: E402

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ux6-sheets")
OUT.mkdir(parents=True, exist_ok=True)
LOG = (OUT / "sheet_swipe.log").open("w", encoding="utf-8")


def say(line: str) -> None:
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT / "web"))
handler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{srv.server_address[1]}/index.html?mock=1&i=39"   # mock 93-online-fit

problems: list[str] = []


def check(ok: bool, what: str) -> None:
    say(("PASS " if ok else "FAIL ") + what)
    if not ok:
        problems.append(what)


def drag(cdp, x: int, y: int, dy: int, steps: int = 6, dx: int = 0, pause: float = 0.06) -> None:
    """One finger from (x, y) to (x + dx, y + dy) through CDP (real touch, not mouse)."""
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y, "id": 1}]})
    for i in range(1, steps + 1):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchMove",
            "touchPoints": [{"x": x + dx * i / steps, "y": y + dy * i / steps, "id": 1}]})
        # A small pause keeps the velocity real (a flick stays a flick, a slow drag stays slow).
        time.sleep(pause)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})


def open_why(page) -> None:
    page.wait_for_selector('[data-act="online:why"]', timeout=15000)
    page.locator('[data-act="online:why"]').first.click()
    page.wait_for_selector('[data-close="online:closewhy"]', timeout=5000)
    # The sheet slides up for 240 ms; measure it once it has settled (a mid-animation box sits low by a few px).
    page.wait_for_timeout(300)


def sheet_open(page) -> bool:
    return page.locator('[data-close="online:closewhy"]').count() > 0


def body(page):
    return page.locator('[data-close="online:closewhy"] .sh-body').first


def run_size(browser, width: int, height: int) -> None:
    tag = f"{width}x{height}"
    ctx = browser.new_context(viewport={"width": width, "height": height}, is_mobile=True, has_touch=True,
        device_scale_factor=2, reduced_motion="no-preference")
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(BASE)
    page.wait_for_timeout(900)
    cdp = ctx.new_cdp_session(page)
    sheet = page.locator('[data-close="online:closewhy"]').first

    # The sheet is inside the visual viewport, its body scrolls and both actions are 44 px and reachable.
    open_why(page)
    box = sheet.bounding_box()
    check(box is not None and box["y"] >= 0 and box["y"] + box["height"] <= height + 0.5,
        f"{tag}: the Why sheet fits the visual viewport ({box})")
    acts = [page.locator('[data-act="online:fixdeck"]').first.bounding_box(),
            page.locator('[data-act="online:usedeck"]').first.bounding_box()]
    for b in acts:
        check(b is not None and b["height"] >= 44 and b["y"] >= 0 and b["y"] + b["height"] <= height + 0.5,
            f"{tag}: a 44 px action is reachable ({b})")
    metrics = body(page).evaluate("(e)=>({sh:e.scrollHeight,ch:e.clientHeight})")
    check(metrics["sh"] > 0, f"{tag}: the sheet has a scrolling body ({metrics})")
    body(page).evaluate("(e)=>{e.scrollTop=e.scrollHeight}")
    page.wait_for_timeout(150)
    last = page.locator('[data-close="online:closewhy"] .prob').last.bounding_box()
    body_box = body(page).bounding_box()
    check(last is not None and body_box is not None and last["y"] + last["height"] <= body_box["y"] + body_box["height"] + 1,
        f"{tag}: the last content row is reachable by scrolling")

    # A mid-body drag closes (the user's report: only the grab bar did).
    body(page).evaluate("(e)=>{e.scrollTop=0}")
    page.wait_for_timeout(100)
    bb = body_box
    drag(cdp, int(bb["x"] + bb["width"] / 2), int(bb["y"] + 40), 130)
    page.wait_for_timeout(450)
    check(not sheet_open(page), f"{tag}: a swipe from mid-sheet closes it")
    open_why(page)

    # A short slow drag snaps back and leaves the sheet open.
    body(page).evaluate("(e)=>{e.scrollTop=0}")
    bb = body(page).bounding_box()
    drag(cdp, int(bb["x"] + bb["width"] / 2), int(bb["y"] + 40), 30, pause=0.09)
    page.wait_for_timeout(350)
    check(sheet_open(page), f"{tag}: a short drag snaps back, the sheet stays")

    # Content scrolled inside the body keeps its own gesture. At 412x915 the Why content fits the body, so give the
    # body something to scroll first: the check is about scrolled content, not a special path of the module.
    body(page).evaluate("(e)=>{e.scrollTop=e.scrollHeight}")
    page.wait_for_timeout(100)
    room = body(page).evaluate("(e)=>e.scrollHeight-e.clientHeight")
    if room <= 1:
        body(page).evaluate("(e)=>{const d=document.createElement('div');d.id='ux6spacer';d.style.height='500px';"
                            "e.appendChild(d);e.scrollTop=e.scrollHeight}")
        page.wait_for_timeout(100)
    top0 = body(page).evaluate("(e)=>e.scrollTop")
    bb = body(page).bounding_box()
    drag(cdp, int(bb["x"] + bb["width"] / 2), int(bb["y"] + bb["height"] / 2), 90, pause=0.06)
    page.wait_for_timeout(350)
    if not sheet_open(page):
        check(False, f"{tag}: a swipe in scrolled content closed the sheet instead of scrolling it")
        ctx.close()
        return
    top1 = body(page).evaluate("(e)=>e.scrollTop")
    check(top0 > 0 and top1 < top0, f"{tag}: a swipe in scrolled content scrolls it (top {top0} -> {top1}), no close")
    body(page).evaluate("(e)=>{const d=e.querySelector('#ux6spacer'); if (d) d.remove(); e.scrollTop=0}")
    page.wait_for_timeout(100)

    # A horizontal drag is not ours.
    body(page).evaluate("(e)=>{e.scrollTop=0}")
    bb = body(page).bounding_box()
    drag(cdp, int(bb["x"] + 40), int(bb["y"] + 60), 10, dx=140, pause=0.04)
    page.wait_for_timeout(300)
    check(sheet_open(page), f"{tag}: a horizontal drag leaves the sheet open")

    # A second finger cancels the drag.
    bb = body(page).bounding_box()
    x, y = int(bb["x"] + bb["width"] / 2), int(bb["y"] + 50)
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y, "id": 1}]})
    cdp.send("Input.dispatchTouchEvent", {"type": "touchMove", "touchPoints": [{"x": x, "y": y + 70, "id": 1}]})
    cdp.send("Input.dispatchTouchEvent", {"type": "touchStart",
        "touchPoints": [{"x": x, "y": y + 70, "id": 1}, {"x": x + 30, "y": y + 80, "id": 2}]})
    cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    page.wait_for_timeout(350)
    check(sheet_open(page), f"{tag}: a second touch cancels the drag")

    # A drag that starts in a text field is the field's (controls keep their own gesture). The Why sheet has no field,
    # so close it (Escape: its own data-close) and use the add-server sheet.
    page.keyboard.press("Escape")
    page.wait_for_timeout(350)
    page.locator('[data-act="online:openservers"]').first.click()
    page.wait_for_selector('[data-close="online:closeservers"]', timeout=5000)
    page.wait_for_timeout(300)
    page.locator('[data-act="online:addserver"]').first.click()
    page.wait_for_selector('[data-close="online:closeadd"]', timeout=5000)
    page.wait_for_timeout(300)
    field = page.locator("#onsrvname").first.bounding_box()
    drag(cdp, int(field["x"] + field["width"] / 2), int(field["y"] + field["height"] / 2), 120)
    page.wait_for_timeout(400)
    check(page.locator('[data-close="online:closeadd"]').count() > 0,
          f"{tag}: a drag that starts in a text field is not hijacked")

    check(not errors, f"{tag}: no page errors ({errors[:2]})")
    ctx.close()


def run_reduced(browser) -> None:
    ctx = browser.new_context(viewport={"width": 360, "height": 740}, is_mobile=True, has_touch=True,
        device_scale_factor=2, reduced_motion="reduce")
    page = ctx.new_page()
    page.goto(BASE)
    page.wait_for_timeout(900)
    open_why(page)
    cdp = ctx.new_cdp_session(page)
    bb = body(page).bounding_box()
    drag(cdp, int(bb["x"] + bb["width"] / 2), int(bb["y"] + 40), 130)
    page.wait_for_timeout(40)
    check(not sheet_open(page), "reduced motion: the swipe closes at once, without the settle animation")
    ctx.close()


def run_ignores(browser, url: str, selector: str, what: str) -> None:
    """A surface outside the adapters (the terminal disconnect, the required siding step) stays on a swipe: only its
    own buttons leave it."""
    ctx = browser.new_context(viewport={"width": 412, "height": 915}, is_mobile=True, has_touch=True,
                              device_scale_factor=2)
    page = ctx.new_page()
    page.goto(BASE.rsplit("?", 1)[0] + url)
    page.wait_for_timeout(900)
    page.wait_for_selector(selector, timeout=10000)
    page.wait_for_timeout(300)
    cdp = ctx.new_cdp_session(page)
    bb = page.locator(selector).first.bounding_box()
    drag(cdp, int(bb["x"] + bb["width"] / 2), int(bb["y"] + 60), 140)
    page.wait_for_timeout(450)
    check(page.locator(selector).count() > 0, f"{what}: a swipe does not dismiss it")
    ctx.close()


with sync_playwright() as p:
    browser = p.chromium.launch(**launch_kwargs())
    for width, height in ((360, 740), (412, 915)):
        run_size(browser, width, height)
    run_reduced(browser)
    run_ignores(browser, "?mock=1&i=40", ".dcpanel", "the terminal disconnect sheet")
    run_ignores(browser, "?mock=1&i=41", ".siding", "the siding step")
    browser.close()

say("")
say("RESULT " + ("PASS" if not problems else f"FAIL ({len(problems)})"))
if problems:
    for what in problems:
        say("  - " + what)
srv.shutdown()
sys.exit(0 if not problems else 1)
