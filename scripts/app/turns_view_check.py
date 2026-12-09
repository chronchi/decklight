"""Games > Analysis > Turns (mock C, docs/plans/2026-12-06-turns-view-c.md) end to end on the real server and sample-1:
the gate before Review, Review running, marks on the chart and the lane, a chart turn tapped (its row opens with the end
board), Watch at a marked decision with the decision panel and Next mark, and Raw (for Ask). Writes PNGs at 412x915.

Run: ORT_DYLIB_PATH=<libonnxruntime.so> uv run --no-project --with playwright==1.57.0 python -u
     scripts/app/turns_view_check.py [out_dir]   (DECKLIGHT_SERVE picks the binary; default the debug build)
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/cache/app/turns-view"
out.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix="turns-view-"))
server = os.environ.get("DECKLIGHT_SERVE", str(ROOT / "rust/target/debug/decklight-serve"))
if not os.environ.get("ORT_DYLIB_PATH"):
    sys.exit("ALERT turns_view_check: set ORT_DYLIB_PATH (Review runs the bot's model)")
port = "8821"
srv = subprocess.Popen([server, "--root", str(ROOT), "--port", port, "--token", "tv", "--records", str(work / "records")],
                       stdout=open(out / "server.log", "wb"), stderr=subprocess.STDOUT)
problems = []
step = [0]


def shot(pg, name):
    step[0] += 1
    pg.wait_for_timeout(350)
    pg.screenshot(path=str(out / f"{step[0]}-{name}.png"))
    print(f"{step[0]}/7 {name}", flush=True)


try:
    time.sleep(3)
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2, has_touch=True)
        pg.on("pageerror", lambda e: problems.append("page error: " + str(e)))
        pg.goto(f"http://127.0.0.1:{port}/?t=tv")
        pg.wait_for_selector(".bbar svg", timeout=60000)
        pg.click('[data-tab="play"]')
        pg.click('.lsub [data-tab="games"]')
        pg.click('.gm-row[data-id="sample-1"]')
        pg.click('[data-act="games:analysis"]')
        pg.wait_for_selector(".gm-end")
        pg.click('[data-act="games:ansection"][data-view="turns"]')
        pg.wait_for_selector(".gm-tchart", timeout=30000)
        pg.wait_for_selector(".gm-tgate", timeout=30000)
        if pg.locator(".gm-tmk").count():
            problems.append("marks shown before any review")
        if not pg.locator(".gm-tline").first.inner_text().strip():
            problems.append("the lane has no summary line")
        shot(pg, "unreviewed")
        pg.tap('[data-act="games:treview"]')
        pg.wait_for_selector(".gm-tprog", timeout=60000)
        shot(pg, "reviewing")
        deadline = time.time() + 400
        while time.time() < deadline and not pg.locator(".gm-tmk, .gm-tkey + *, .gm-tcard .gm-note").count():
            if pg.locator(".gm-tgate .ab-fail, .ab-fail").count():
                problems.append("review failed: " + pg.locator(".ab-fail").first.inner_text())
                break
            pg.wait_for_timeout(2000)
        if not pg.locator(".gm-tmk").count():
            problems.append("no marks after the review")
        shot(pg, "reviewed")
        marked = pg.locator(".gm-trow .gm-tg").first
        turn = None
        if marked.count():
            turn = marked.locator("xpath=ancestor::button[1]").get_attribute("data-turn")
        turn = turn or "2"
        pg.locator(f'.gm-tchart rect.tap[data-turn="{turn}"]').dispatch_event("click")
        pg.wait_for_selector(".gm-ttip")
        pg.wait_for_selector(".gm-tend", timeout=30000)
        shot(pg, "turn-selected")
        pg.locator(".gm-trow.sel").scroll_into_view_if_needed()
        pg.evaluate("document.querySelector('.gm-trow.sel').scrollIntoView({block: 'start'})")
        shot(pg, "turn-open")
        if pg.locator(".gm-tmrow").count():
            pg.locator(".gm-tmrow").first.tap()
            pg.wait_for_selector("#watch .w-dec", timeout=60000)
            shot(pg, "watch-decision")
            nxt = pg.locator('#watch [data-w="mnext"]')
            if nxt.is_enabled():
                nxt.tap()
                pg.wait_for_timeout(800)
            pg.tap('#watch [data-w="close"]')
            pg.wait_for_timeout(300)
        else:
            problems.append(f"turn {turn} opened without a marked decision row")
        pg.tap('[data-act="games:traw"]')
        pg.wait_for_selector("#ganturn", timeout=30000)
        pg.evaluate("document.querySelector('.gm-traw').scrollIntoView({block: 'start'})")
        shot(pg, "raw")
        b.close()
finally:
    srv.terminate()
    srv.wait(timeout=10)
print("problems", problems)
sys.exit(1 if problems else 0)
