"""The Games screen (Play > Games, web/features/games/) in the real app against the real Rust server: the list with
its stats and the sample games, a game's page (game card, a turn's play sequence, its decisions), a decision's page
(the bot's view, all the options) and Check my decisions. No AI provider is used. The games come from
`writes_demo_games` (rust/crates/decklight-server/src/ask/replay.rs):

    ASK_DEMO_DIR=<dir> cargo test --release -p decklight-server writes_demo_games -- --ignored
    uv run --no-project --with playwright==1.57.0 --with websockets python -u scripts/app/games_check.py <dir>/records <out_dir> [server]

The server binary is the third argument (default rust/target/release/decklight-serve); G4 passes the built test
binary explicitly (R6-05), never a default target path built here.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from playwright.sync_api import sync_playwright
from storage_gate_fixtures import GateDiagnostics, copy_records

ROOT = Path(__file__).resolve().parents[2]
records = Path(sys.argv[1])
out = Path(sys.argv[2])
srv_bin = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else ROOT / "rust/target/release/decklight-serve"
out.mkdir(parents=True, exist_ok=True)
if not (records / "index.sqlite").is_file():
    sys.exit(f"no saved games in {records}: run writes_demo_games first (see this script's docstring)")
# Keep the upgraded SQLite index, install id and settlement files on the isolated copy.
shutil.rmtree(out / "demo", ignore_errors=True)
records = copy_records(records, out / "demo" / "records")
# The bot's view runs the bot's model: the laptop's ONNX Runtime is the venv's.
env = dict(os.environ)
if "ORT_DYLIB_PATH" not in env:
    libs = sorted(ROOT.glob(".venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so.*"))
    if not libs:
        sys.exit("no ONNX Runtime for the bot's view: set ORT_DYLIB_PATH or `uv sync` (onnxruntime)")
    env["ORT_DYLIB_PATH"] = str(libs[-1])
log = (out / "server.log").open("wb")
srv = subprocess.Popen([str(srv_bin), "--port", "8814", "--token", "smoke",
                        "--ask-dir", str(out / "ask"), "--records", str(records)], cwd=ROOT, env=env, stdout=log, stderr=log)
errs: list[str] = []
problems: list[str] = []
diagnostics = GateDiagnostics(out)


def game_files(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.glob("*.match.json.gz")}


def index_paths() -> dict[str, str]:
    with closing(sqlite3.connect((records / "index.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        return dict(db.execute("SELECT id, path FROM matches"))


async def legacy_delete(id_: str) -> dict:
    import websockets

    async with websockets.connect("ws://127.0.0.1:8814/ws?t=smoke") as ws:
        await ws.send(json.dumps({"t": "ask_data", "what": "delete", "key": "storage-legacy", "args": {"ids": [id_]}}))
        async with asyncio.timeout(10):
            async for message in ws:
                frame = json.loads(message)
                if frame.get("t") == "ask_data" and frame.get("key") == "storage-legacy":
                    return frame
    raise RuntimeError("The server closed before rejecting the legacy delete command")


def shot(pg, name: str) -> None:
    pg.screenshot(path=str(out / f"{name}.png"), full_page=True)
    print("shot", name, flush=True)


def need(pg, sel: str, what: str, timeout: int = 30000) -> bool:
    try:
        pg.wait_for_selector(sel, timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        fail = pg.locator(".ab-fail").all_inner_texts()
        problems.append(f"{what}: {sel} did not appear" + (f" | {fail}" if fail else ""))
        return False


try:
    time.sleep(3)
    files_before = game_files(records)
    rows_before = index_paths()
    trash_before = game_files(records / "trash")
    legacy = asyncio.run(legacy_delete(next(iter(rows_before))))
    if not legacy.get("error") or game_files(records) != files_before or index_paths() != rows_before \
            or game_files(records / "trash") != trash_before:
        problems.append(f"legacy delete was accepted or mutated saved games: {legacy}")
    with sync_playwright() as p, diagnostics.live():
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 412, "height": 915}, device_scale_factor=2)
        pg.add_init_script("localStorage.setItem('ygo-lang', 'en');")
        diagnostics.watch(pg)
        replies = []
        sent = []
        pg.on("websocket", lambda ws: ws.on("framereceived", lambda raw: replies.append(json.loads(raw))))
        pg.on("websocket", lambda ws: ws.on("framesent", lambda raw: sent.append(json.loads(raw))))
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" and "Failed to load resource" not in m.text else None)
        pg.on("response", lambda r: errs.append(f"{r.status} {r.url}") if r.status >= 400 and not r.url.endswith("/__ready") else None)
        pg.goto("http://127.0.0.1:8814/?t=smoke")
        pg.wait_for_selector(".bbar svg", timeout=60000)
        pg.click('.lsub button[data-tab="games"]')
        if need(pg, ".gm-row", "the list"):
            rows = pg.locator('.gm-row').count()
            samples = pg.locator('.gm-res.gm-s').count()
            print("rows", rows, "samples", samples, "stat:", pg.inner_text(".gm-big"), flush=True)
            if samples < 3:
                problems.append(f"{samples} sample games listed")
            if rows - samples < 3:
                problems.append(f"{rows - samples} of the 3 saved games listed")
            if not pg.locator(".gm-row svg").count():
                problems.append("no LP chart on the rows")
            shot(pg, "games-list")
            pg.click('.gm-chips [data-f="practice"]')
            need(pg, ".gm-stat", "the practice filter")
            practice = next(r["result"] for r in reversed(replies)
                            if r.get("t") == "ask_data" and (r.get("result") or {}).get("filter") == "practice")
            shown = pg.locator('.gm-row:not(:has(.gm-s))').evaluate_all("(rows) => rows.map(row => row.dataset.id)")
            if not shown or shown != [g["id"] for g in practice["games"]] or any(
                g["kind"] != "practice" for g in practice["games"]
            ):
                problems.append("the Practice filter did not show the practice games")
            pg.click('.gm-chips [data-f="all"]')
            need(pg, ".gm-row", "the list again")
            pg.click('.gm-hide')
            if pg.locator('.gm-res.gm-s').count():
                problems.append("Hide sample games left them listed")
            pg.click('.gm-show')
        # A game: its card, a turn's sequence, the turn's decisions.
        pg.locator('.gm-row:not(:has(.gm-s))').first.click()
        if need(pg, ".gm-turn", "the game page"):
            if not pg.locator(".ab-spark").count():
                problems.append("no game card on the game page")
            turn = pg.locator('.gm-turn:has-text("You")').filter(has_text="decision").first
            turn.click()
            if need(pg, ".ab-scrub", "the turn's sequence"):
                cap1 = pg.inner_text(".ab-cap")
                pg.click('[data-act="games:seq"][data-do="next"]')
                pg.wait_for_timeout(300)
                if pg.inner_text(".ab-cap") == cap1:
                    problems.append("Next did not change the play")
            shot(pg, "games-game")
            if pg.locator(".gm-dec").count():
                pg.locator(".gm-dec").first.click()
                if need(pg, ".ab-opts", "the bot's view", 90000):
                    if not pg.locator(".gm-opt.you").count():
                        problems.append("the options list does not mark your pick")
                    # The board is the play screen's still (bf61c9f): it says "Drawing the board…" until the image is there.
                    try:
                        pg.wait_for_selector(".ab-still img", timeout=30000)
                    except Exception:  # noqa: BLE001
                        problems.append("the decision page's board was not drawn in 30 s")
                    shot(pg, "games-decision")
                    nxt = pg.locator('.gm-nav [data-act="games:decision"]').last
                    if nxt.count():
                        nxt.click()
                        need(pg, ".gm-ht h2", "the next decision")
                pg.click('[data-act="games:backgame"]')
            else:
                problems.append("no decisions under the open turn")
        # Check my decisions on the game (progress, then marks).
        if pg.locator('[data-act="games:check"]').count():
            pg.click('[data-act="games:check"]')
            t0 = time.time()
            saw = False
            while time.time() - t0 < 300 and not pg.locator('.gm-note[role="status"]').count():
                saw = saw or pg.locator('button:has-text("Checking")').count() > 0
                if pg.locator('.ab-fail').count():
                    problems.append("the check failed: " + pg.inner_text(".ab-fail"))
                    break
                pg.wait_for_timeout(500)
            print("check:", round(time.time() - t0, 1), "s; progress seen", saw, "|",
                  pg.locator('.gm-note[role="status"]').all_inner_texts(), flush=True)
            if not pg.locator('.gm-note[role="status"]').count():
                problems.append("Check my decisions did not finish")
            shot(pg, "games-checked")
        else:
            problems.append("no Check my decisions button")
        # Search and delete (mocks games-search, games-select, games-delete).
        pg.click('[data-act="games:back"]')
        if need(pg, "#gsearch", "the search box"):
            before = pg.locator('.gm-row:not(:has(.gm-s))').count()
            deck = pg.locator('.gm-row:not(:has(.gm-s)) .gm-ti').first.inner_text().split(" vs ")[0]
            pg.fill("#gsearch", deck[1:-1].upper())
            pg.wait_for_selector('.gm-note[role="status"]:has-text("match")', timeout=10000)
            print("search:", pg.inner_text('.gm-note[role="status"]'), flush=True)
            if pg.locator(".gm-stat").count():
                problems.append("the stat card stayed while searching")
            shot(pg, "games-search")
            pg.fill("#gsearch", "")
            pg.wait_for_selector(".gm-stat", timeout=10000)
            if not pg.locator('.gm-lblrow [data-act="games:select"]').count():
                problems.append("no Select button on the Your games row")
            # A long press on a row starts Select mode with that row ticked (and does not open the game).
            pg.locator('.gm-row[data-hold]').first.hover()
            pg.mouse.down()
            pg.wait_for_timeout(800)
            pg.mouse.up()
            if not pg.locator(".gm-selt").count() or "1 selected" not in pg.inner_text(".gm-selt"):
                problems.append("a long press did not start Select mode with the row ticked")
            if pg.locator(".gm-turn").count():
                problems.append("the long press also opened the game")
            pg.click('[data-act="games:selcancel"]')
            pg.click('[data-act="games:select"]')
            pg.locator('[data-act="games:tick"]').first.click()
            if "1 selected" not in pg.inner_text(".gm-selt"):
                problems.append("ticking a row did not select it")
            shot(pg, "games-select")
            deleted_id = pg.locator('[data-act="games:tick"]').first.get_attribute("data-id")
            deleted_path = Path(rows_before[deleted_id])
            if deleted_path != records / f"{deleted_id}.match.json.gz" or not deleted_path.is_file():
                problems.append(f"reviewed index row did not name an active record: {deleted_path}")
            pg.click('[data-act="games:delask"]')
            if need(pg, '.st-sheet[role="alertdialog"]', "the reviewed delete sheet"):
                pg.keyboard.press("Escape")
                pg.locator('.st-sheet[role="alertdialog"]').wait_for(state="hidden")
                if game_files(records) != files_before or index_paths() != rows_before:
                    problems.append("cancelling the preview changed saved games or their index rows")
            pg.click('[data-act="games:delask"]')
            need(pg, '.st-sheet[role="alertdialog"]', "the delete review again")
            shot(pg, "games-delete")
            pg.click('[data-act="games:confirm"]')
            if need(pg, '.gm-done:has-text("Removed 1 game")', "the cleanup report"):
                pg.wait_for_selector(".gm-row", timeout=30000)
                after = pg.locator('.gm-row:not(:has(.gm-s))').count()
                print("rows before/after delete:", before, after, flush=True)
                if after != before - 1:
                    problems.append(f"the delete left {after} of {before} games listed")
                # R7: permanent deletion. The record and its index row are gone and no Trash copy appears.
                if game_files(records) != {name: raw for name, raw in files_before.items() if name != deleted_path.name}:
                    problems.append("confirming the review did not remove exactly the reviewed file")
                if index_paths() != {id_: path for id_, path in rows_before.items() if id_ != deleted_id}:
                    problems.append("confirming the review did not remove exactly the reviewed index row")
                if game_files(records / "trash") != trash_before:
                    problems.append("confirming the review changed the Trash files")
        # Ask about this game: the Ask tab with the question in the composer, nothing sent.
        pg.locator('.gm-row:not(:has(.gm-s))').first.click()
        need(pg, '[data-act="games:askgame"]', "the game page again")
        pg.click('[data-act="games:askgame"]')
        need(pg, "#akin", "the Ask composer")
        question = json.loads((ROOT / "web/i18n/en/games.json").read_text())["games.ask_game_question"]
        if pg.locator("#akin").count() and pg.input_value("#akin").strip() != question:
            problems.append("Ask about this game did not fill the composer")
        if any(frame.get("t") == "ask_send" for frame in sent):
            problems.append("Ask about this game sent the question before the user submitted it")
        if problems or errs:
            diagnostics.snapshot()
        b.close()
except Exception as e:  # noqa: BLE001
    problems.append(f"driver: {e}")
finally:
    srv.kill()
    srv.wait(timeout=10)

if problems or errs:
    diagnostics.write_failure("\n".join(problems + errs))
print("page errors:", errs)
print("problems:", problems)
sys.exit(1 if errs or problems else 0)
