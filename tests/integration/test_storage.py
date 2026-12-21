"""Storage rev 7 acceptance gates. The vast runner stages all inputs explicitly."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.app.room_gate import _stop, read_record, start_server, storage_request
from scripts.app.storage_gate_fixtures import GateDiagnostics, copy_records, write_record

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.slow


def gate_path(name: str, kind: str = "file") -> Path:
    value = os.environ.get(name)
    assert value, f"missing required storage gate environment variable {name}"
    path = Path(value).resolve()
    if kind == "output":
        assert path.is_relative_to(ROOT / "runs"), f"{name} must be under {ROOT / 'runs'}"
    elif kind == "directory":
        assert path.is_dir(), f"{name} is not a directory: {path}"
    else:
        assert path.is_file() and path.stat().st_size, f"{name} is not a nonempty file: {path}"
        if kind == "executable":
            assert os.access(path, os.X_OK), f"{name} is not executable: {path}"
    return path


def runtime_paths() -> tuple[Path, Path, Path]:
    server = gate_path("STORAGE_GATE_SERVER", "executable")
    out = gate_path("STORAGE_GATE_OUT", "output")
    runtime = gate_path("STORAGE_GATE_RUNTIME", "directory")
    core = gate_path("STORAGE_GATE_CORE")
    assert runtime == ROOT, f"the room drivers use the staged checkout as their runtime root: {ROOT}"
    built_core = runtime / "build/core/libocgcore.so"
    assert built_core.is_file() and core.samefile(built_core), f"the staged core must match {built_core}"
    for path in (
        "third_party/BabelCDB/cards.cdb",
        "third_party/CardScripts/constant.lua",
        "data/cards/emb/qwen3-0.6b-d512.npz",
        "web/index.html",
    ):
        assert (runtime / path).is_file(), f"missing storage gate runtime asset: {runtime / path}"
    return server, out, runtime


def run_logged(cmd: list[str], log: Path, timeout: int) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as output:
        result = subprocess.run(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=timeout, check=False)
    if result.returncode:
        with log.open(errors="replace") as output:
            tail = output.readlines()[-30:]
        raise AssertionError(f"{cmd[0]} exited {result.returncode}; see {log}\n{''.join(tail)}")


def live4_sizes() -> dict:
    fixture = gate_path("STORAGE_LIVE4_FIXTURE", "directory")
    g0_log = gate_path("STORAGE_GATE_G0_LOG").read_text()
    ((full, slim, trace),) = re.findall(
        r"PROGRESS G0 full (\d+) B, slim (\d+) B, saved [\d.]+%, (\d+) B exact trace", g0_log
    )
    manifest = json.loads((fixture / "manifest.json").read_text())
    compared = re.findall(r"PROGRESS G0 duel (\d+) equal:", g0_log)
    assert (
        [int(ordinal) for ordinal in compared]
        == list(range(3))
        == [pin["duel"] for pin in manifest["records"]]
    )
    assert int(full) == (fixture / manifest["journal"]["file"]).stat().st_size
    assert 0 < int(slim) <= int(full) / 2 and int(trace) > 0
    assert "self-consistent changed trace kept full: record re-derivation failed for duel " in g0_log, (
        "live4 did not exercise the retained-full re-derivation failure"
    )
    return {"full_bytes": int(full), "slim_bytes": int(slim), "compared_duels": len(compared)}


def test_storage_multirole_journal():
    server, out, _runtime = runtime_paths()
    peer = gate_path("STORAGE_GATE_PEER", "executable")
    helper = gate_path("STORAGE_GATE_HELPER", "executable")
    gate_path("STORAGE_GATE_FAULT")
    assert peer == (server.parent / "edopro-join").resolve(), "stage edopro-join beside the server"
    assert (server.parent / "examples/lflist_gate").is_file(), "missing the staged lflist gate"
    live4 = live4_sizes()
    log = out.with_name(out.name + ".log")
    run_logged(
        [
            "uv",
            "run",
            "python",
            "scripts/app/room_gate.py",
            "--vs",
            "multirole",
            "--best-of",
            "3",
            "--rust-bin",
            str(server),
            "--out",
            str(out),
            "--match-timeout",
            "600",
            "--slim-gate-only-full-snapshot",
        ],
        log,
        timeout=2240,
    )
    summary = json.loads((out / "summary.json").read_text())
    arms = {row["arm"]: row["ok"] for row in summary["arms"]}
    required = {
        "storage-slim",
        "storage-rederivation-failure",
        "journal-rebuild",
        "storage-kill-mid",
        "storage-kill-between",
        "storage-disconnect",
        "password",
        "records",
    }
    assert summary["ok"] and all(arms.get(arm) for arm in required), f"missing or failed room arm: {arms}"
    sizes = {"live4": live4, "multirole": summary["main"]["slimming"]}
    assert sizes["multirole"]["compared_duels"] == summary["main"]["duels"] > 0
    for index in (1, 2):
        recovery = summary["rebuild"][f"recovery{index}"]
        assert recovery["first_count"] == len(recovery["first_new_ids"]) == summary["main"]["duels"]
        assert recovery["second_new_count"] == 0
        sizes[f"full-copy-{index}"] = recovery
    for mode in ("mid", "between"):
        recovery = summary[f"kill-{mode}"]["recovery"]
        assert recovery["first_count"] == 1 and recovery["second_new_count"] == 0
        sizes[f"kill-{mode}"] = recovery
    sizes["disconnect"] = {key: summary["kill-disconnect"][key] for key in ("full_bytes", "retention")}
    full = Path(summary["main"]["full_snapshot"])
    published = Path(summary["main"]["journal"])
    records = out / "main/records_a"
    pins = []
    with gzip.open(full, "rt") as capture:
        for row in map(json.loads, capture):
            if row.get("ev") != "saved":
                continue
            record = records / f"{row['id']}.match.json.gz"
            assert hashlib.sha256(record.read_bytes()).hexdigest() == row["sha256"]
            pins.append({
                "id": row["id"], "duel": row["duel"], "sha256": row["sha256"],
                "messages": len(read_record(record)["messages"]),
            })
    assert [pin["duel"] for pin in pins] == list(range(summary["main"]["duels"]))
    pin_file = out / "published-pins.json"
    pin_file.write_text(json.dumps(pins))
    expansion_log = out / "published-expansion.log"
    run_logged([str(helper), "expand", str(published), str(full), str(records), str(pin_file)], expansion_log, 120)
    match = re.search(r"expanded (\d+) duels and (\d+) exact trace bytes", expansion_log.read_text())
    assert match and int(match[1]) == len(pins) and int(match[2]) > 0
    sizes["multirole"]["post_publication_trace_bytes"] = int(match[2])
    sizes["rederivation-failure"] = summary["failed_verification"]["retained_full"]
    (out / "sizes.json").write_text(json.dumps(sizes, indent=2) + "\n")


def run_socket(coro):
    """Playwright's synchronous driver already runs an event loop on this thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


def storage_result(port: int, token: str, command: str, args: dict) -> dict:
    reply = run_socket(storage_request(port, token, command, args))
    assert not reply.get("error"), f"{command}: {reply}"
    return reply["result"]


def isolated_install(runtime: Path, root: Path) -> None:
    """Share the shipped read-only inputs while isolating user data and reports."""
    root.mkdir(parents=True)
    for relative in ("web", "third_party", "build", "config", "src"):
        (root / relative).symlink_to(runtime / relative, target_is_directory=True)
    (root / "decks").mkdir()
    for entry in (runtime / "decks").iterdir():
        if entry.name != "user":
            (root / "decks" / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (root / "data/cache").mkdir(parents=True)
    for relative in ("data/cards", "data/cache/onnx"):
        (root / relative).symlink_to(runtime / relative, target_is_directory=True)


def read_locale(locale: str) -> dict:
    return json.loads((ROOT / f"web/i18n/{locale}/storage.json").read_text())


def open_storage(page, port: int, token: str):
    page.goto(f"http://127.0.0.1:{port}/?t={token}")
    page.locator('[data-act="opensettings"]:visible').first.click()
    page.locator('[data-act="storageopen"]').click()
    page.locator(".st-used").wait_for()


def open_games(page, port: int, token: str):
    page.goto(f"http://127.0.0.1:{port}/?t={token}")
    page.locator('.lsub button[data-tab="games"]').click()


def see_storage_frames(page) -> list[dict]:
    frames = []

    def attach(socket):
        socket.on("framereceived", lambda payload: frames.append(json.loads(payload)))

    page.on("websocket", attach)
    return frames


def preview_game(page, id_: str, *, timeout: int | None = None):
    page.locator('[data-act="games:select"]').click()
    page.locator(f'[data-act="games:tick"][data-id="{id_}"]').click()
    page.locator('[data-act="games:delask"]').click()
    page.locator('[data-act="games:confirm"]').wait_for(timeout=timeout)


def close_process(process) -> None:
    if process is not None:
        _stop(process)


def storage_settings(server: Path, runtime: Path, source: Path, out: Path, prepared: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    for relative in ("data/primers", "user", ".assets"):
        shutil.copytree(prepared / relative, root / relative)
    shutil.copyfile(prepared / ".assets_id", root / ".assets_id")
    records = copy_records(source, root / "runs/app/records")
    proc, port, token = start_server(
        server, out, "settings", records, root=root, pics=runtime / "data/cache/pics"
    )
    try:
        usage = storage_result(port, token, "storage_usage", {})["owned"]
        primer_bytes = sum(path.stat().st_size for path in (root / "user/primers/studied").rglob("*") if path.is_file())
        deck_bytes = sum(path.stat().st_size for path in (root / "decks/user").rglob("*") if path.is_file())
        assert primer_bytes > 0 and usage["user_data"]["bytes"] == primer_bytes + deck_bytes
        assert usage["protected"]["bytes"] >= (root / "data/primers/studied/primers.json").stat().st_size
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            for locale, large in (("en", False), ("pt-BR", False), ("pt-BR", True)):
                page = browser.new_page(viewport={"width": 412, "height": 915}, locale=locale)
                page.add_init_script(f"localStorage.setItem('ygo-lang', {json.dumps(locale)});")
                open_storage(page, port, token)
                strings = read_locale(locale)
                expect(page.get_by_role("heading", name=strings["storage.title"], exact=True)).to_be_visible()
                for kind in ("games", "logs", "art", "models", "analysis", "trash"):
                    row = page.locator(f'[data-act="storage:open"][data-kind="{kind}"]')
                    expect(row).to_contain_text(strings[f"storage.kind.{kind}"])
                external = json.loads((runtime / f"web/i18n/{locale}/server.json").read_text())[
                    "server.storage.external"
                ]
                expect(page.locator('[data-act="storage:open"][data-kind="art"]')).to_contain_text(external)
                expect(page.locator('[data-act="storage:capopen"]')).to_contain_text(
                    strings["storage.limit.off"]
                )
                page.locator('[data-act="storage:capopen"]').click()
                expect(page.get_by_role("heading", name=strings["storage.cap.title"])).to_be_visible()
                page.keyboard.press("Escape")
                expect(page.get_by_role("heading", name=strings["storage.cap.title"])).to_have_count(0)
                if large:
                    scaled = page.evaluate("""() => {
                        const nodes = [...document.querySelectorAll('#settings .st-body *')]
                          .filter(node => [...node.childNodes].some(n => n.nodeType === Node.TEXT_NODE));
                        const sizes = nodes.map(node => parseFloat(getComputedStyle(node).fontSize));
                        nodes.forEach((node, i) => { node.style.fontSize = (sizes[i] * 1.5) + 'px'; });
                        return nodes.length;
                    }""")
                    assert scaled and page.evaluate(
                        "document.documentElement.scrollWidth === window.innerWidth"
                    )
                page.screenshot(
                    path=out / f"settings-{locale}{'-large' if large else ''}.png", full_page=True
                )
                page.close()
            browser.close()
    finally:
        _stop(proc)


def fixture_jpeg(color: tuple[int, int, int]) -> bytes:
    from PIL import Image

    # Production rejects JPEG bodies below 1 KiB. Use a real, decodable image.
    image = io.BytesIO()
    Image.new("RGB", (240, 320), color).save(image, "JPEG")
    assert len(image.getvalue()) >= 1024
    return image.getvalue()


def owned_assets(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    pics = root / "data/cache/pics"
    small = pics / "small"
    small.mkdir(parents=True)
    removed, changed, new = (small / f"{code}.jpg" for code in (89631139, 46986414, 24094653))
    jpeg = fixture_jpeg((52, 63, 74))
    removed.write_bytes(jpeg)
    changed.write_bytes(jpeg)
    removed_bytes = removed.stat().st_size
    partial = root / "models/qwen3-embed-0.6b-fp16/model.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial model")
    records = copy_records(source, root / "runs/app/records")
    owner = borrower = None
    try:
        owner, port, token = start_server(server, out, "owner", records, root=root, pics=pics)
        borrower, other_port, other_token = start_server(
            server,
            out,
            "borrower",
            out / "other/records",
            root=root,
            pics=pics,
        )
        assert storage_result(port, token, "storage_usage", {})["asset_status"] == {
            "art": True,
            "models": True,
            "locked": True,
        }
        assert storage_result(other_port, other_token, "storage_usage", {})["asset_status"] == {
            "art": True,
            "models": True,
            "locked": False,
        }
        for kind in ("art", "models"):
            refusal = asyncio.run(
                storage_request(other_port, other_token, "storage_delete_preview", {"kind": kind})
            )
            assert refusal["error"]["msg"] == "server.storage.asset_locked"
        assert "art/model fetches are off" in (out / "server_borrower.log").read_text()

        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page, "borrower")
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            open_storage(page, other_port, other_token)
            expect(page.locator(".st-body")).to_contain_text("managed by another running copy")
            served = page.request.get(f"http://127.0.0.1:{other_port}/img/89631139.jpg?t={other_token}")
            assert served.ok and served.body() == removed.read_bytes()
            page.close()

            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page, "owner")
            page.add_init_script("""
                localStorage.setItem('ygo-lang', 'en');
                localStorage.setItem('ygo-card-art', '0');
            """)
            frames = see_storage_frames(page)
            open_storage(page, port, token)
            user_before = (
                storage_result(port, token, "storage_usage", {})["owned"].get("user_data", {}).get("bytes", 0)
            )
            page.locator('[data-act="storage:back"]').click()
            page.locator('[data-act="closesettings"]').click()
            page.locator('.lsub [data-tab="people"]').click()
            page.locator('[data-act="online:tab"][data-tab="online"]').click()
            page.locator('[data-act="online:openservers"]').click()
            page.locator('[data-act="online:addserver"]').click()
            page.locator("#onsrvname").fill("Storage gate server")
            page.locator("#onsrvaddr").fill("127.0.0.1")
            page.locator("#onsrvduel").fill("7911")
            page.locator("#onsrvroom").fill("127.0.0.1")
            page.locator("#onsrvlist").fill("7922")
            page.locator('[data-act="online:saveserver"]').click()
            expect(page.locator("#onsrvname")).to_have_count(0)
            custom = root / "runs/app/online/servers.json"
            custom_bytes = custom.read_bytes()
            assert b"Storage gate server" in custom_bytes
            open_storage(page, port, token)
            user_after = storage_result(port, token, "storage_usage", {})["owned"]["user_data"]["bytes"]
            assert user_after - user_before == len(custom_bytes)

            page.locator('[data-act="storage:open"][data-kind="art"]').click()
            page.locator('[data-act="storage:select"]').click()
            for asset in (removed, changed):
                page.locator(f'[data-act="storage:tick"][data-id="small/{asset.name}"]').click()
            page.locator('[data-act="storage:review"]').click()
            confirm = page.locator('[data-act="storage:confirm"]')
            expect(confirm).to_be_enabled()
            changed.write_bytes(fixture_jpeg((20, 30, 40)))
            new.write_bytes(jpeg)
            expected_kept = changed.read_bytes(), new.read_bytes()
            confirm.click()
            expect(confirm).to_have_count(0)
            replies = [
                frame["result"]
                for frame in frames
                if frame.get("t") == "storage_delete_confirm" and frame.get("result") is not None
            ]
            [report] = replies
            assert report["removed_count"] == 1 and report["reclaimed_bytes"] == removed_bytes
            assert report["kept_changed_or_new"] == 1 and report["error_count"] == 0, report
            assert not removed.exists() and (changed.read_bytes(), new.read_bytes()) == expected_kept
            assert report["remaining_bytes"] == sum(map(len, expected_kept))
            assert partial.read_bytes() == b"partial model"
            assert custom.read_bytes() == custom_bytes
            diagnostics.snapshot()
            page.close()
            browser.close()

        _stop(owner)
        owner, port, token = start_server(server, out, "asset-restart", records, root=root, pics=pics)
        assert custom.read_bytes() == custom_bytes
        assert storage_result(port, token, "storage_usage", {})["owned"]["user_data"]["bytes"] == user_after
    finally:
        close_process(borrower)
        close_process(owner)


async def save_fast_game(port: int, token: str, diagnostics: GateDiagnostics) -> None:
    import websockets

    deck = (ROOT / "decks/pool/blue-eyes.ydk").read_text()
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
        # The server replays the prior duel on reconnect, including its terminal state.
        # A tagged status reply marks the end of that replay before we start a new duel.
        req = "storage-gate-before-new-game"
        await ws.send(json.dumps({"t": "describe_status", "req": req}))
        async with asyncio.timeout(30):
            while True:
                raw = await ws.recv()
                diagnostics.reply("fast-game", raw)
                frame = json.loads(raw)
                if frame.get("t") == "describe_status" and frame.get("req") == req:
                    break
        await ws.send(
            json.dumps(
                {
                    "t": "new_game",
                    "deck": {"ydk": deck},
                    "bot_deck": {"ydk": deck},
                    "first": "me",
                    "chain": "auto",
                    "mode": "fast",
                }
            )
        )
        chosen = None
        surrendered = False
        async with asyncio.timeout(90):
            async for raw in ws:
                diagnostics.reply("fast-game", raw)
                frame = json.loads(raw)
                assert frame.get("t") != "error", frame
                if frame.get("t") != "state":
                    continue
                if frame.get("result"):
                    assert surrendered and frame["result"] == {"winner": "bot", "reason": "surrender"}, frame["result"]
                    return
                prompt = frame.get("prompt")
                if not prompt or not prompt.get("options") or surrendered:
                    continue
                if chosen is None:
                    chosen = prompt["id"]
                    await ws.send(json.dumps({"t": "choose", "prompt": chosen, "index": 0}))
                elif prompt["id"] != chosen:
                    await ws.send('{"t":"surrender"}')
                    surrendered = True
    raise AssertionError("the ordinary match did not reach its save")


def cap_previews(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    process, port, token = start_server(server, out, "cap", records, root=root)
    try:
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            sent = see_requests(page)
            frames = see_storage_frames(page)
            open_storage(page, port, token)
            limit = page.locator('.st-limit [data-act="storage:capopen"]')
            limit.click()
            confirm = page.locator('[data-act="storage:confirm"]')
            back = page.locator('[data-act="storage:back"]')
            expect(confirm).to_be_enabled(timeout=30_000)

            def reviewed_cap(limit_mib: int) -> dict:
                expect(confirm).to_be_enabled(timeout=30_000)
                request = last_frame(sent, "storage_cap_preview")
                reply = last_frame(frames, "storage_cap_preview")
                assert request["args"]["limit_mib"] == limit_mib
                assert reply["req"] == request["req"] and reply["result"]["limit_mib"] == limit_mib
                return reply

            page.locator("#stcapcustom").fill("1")
            confirm.click()  # review the custom limit
            custom_reply = reviewed_cap(1)
            confirm.click()
            expect(page.locator("#st-cap-t")).to_have_count(0)
            first = last_frame(sent, "storage_cap_confirm")
            first_reply = last_frame(frames, "storage_cap_confirm")
            assert first["args"]["preview_id"] == custom_reply["result"]["preview_id"]
            assert first_reply["req"] == first["req"]
            assert storage_result(port, token, "storage_usage", {})["limit_mib"] == 1

            back.click()
            expect(limit).to_contain_text("1 MB")
            limit.click()
            reviewed_cap(1)
            page.locator('[data-act="storage:capset"][data-v="500"]').click()
            preset_reply = reviewed_cap(500)
            off = storage_result(port, token, "storage_cap_preview", {"limit_mib": None})
            storage_result(port, token, "storage_cap_confirm", {"preview_id": off["preview_id"]})
            confirm.click()
            expect(page.get_by_text("This preview expired. Review again.", exact=True)).to_be_visible()
            stale = last_frame(sent, "storage_cap_confirm")
            expired = last_frame(frames, "storage_cap_confirm")
            assert expired["req"] == stale["req"] and expired["error"]["msg"] == "server.storage.expired"
            assert stale["args"]["preview_id"] == preset_reply["result"]["preview_id"]

            page.get_by_role("button", name="Review again", exact=True).click()
            retry = reviewed_cap(500)
            assert retry["req"] != preset_reply["req"]
            assert retry["result"]["preview_id"] != stale["args"]["preview_id"]
            page.keyboard.press("Escape")
            expect(page.locator("#st-cap-t")).to_have_count(0)

            # Resend the consumed confirmation from an independent storage-only client.
            state = records / "state.json"
            off_state = state.read_bytes()
            replay = run_socket(storage_request(port, token, first["t"], first["args"]))
            diagnostics.reply("replay", replay)
            assert replay["result"] == first_reply["result"]
            assert state.read_bytes() == off_state
            open_storage(page, port, token)
            expect(limit).to_contain_text("Off")
            diagnostics.snapshot()
            browser.close()

        # Make the old policy binding before the next ordinary save. Off must keep every existing record.
        padding = base64.b64encode(random.Random(19).randbytes(1_100_000)).decode()
        template = read_record(records / "legacy-local-1.match.json.gz")
        write_record(records / "cap-off-binding.match.json.gz", dict(template, id="cap-off-binding", gate_padding=padding))
        assert storage_result(port, token, "storage_usage", {})["budget_bytes"] > 1024 * 1024
        before = set(records.glob("*.match.json.gz"))
        asyncio.run(save_fast_game(port, token, diagnostics))
        after = set(records.glob("*.match.json.gz"))
        assert before < after and len(after - before) == 1
        _stop(process)
        process, port, token = start_server(server, out, "cap-restart", records, root=root)
        assert storage_result(port, token, "storage_usage", {})["limit_mib"] is None
        replay = run_socket(storage_request(port, token, first["t"], first["args"]))
        assert replay["error"]["msg"] == "server.storage.expired"
        assert set(records.glob("*.match.json.gz")) == after
    finally:
        _stop(process)


def hosted_restore(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    hosted = []
    for path in sorted((records / "rooms").glob("*.match.json.gz")):
        record = read_record(path)
        if (
            record["app"].startswith("decklight-edopro-host/")
            and record["mode"] == "lan"
            and [seat["type"] for seat in record["seats"]] == ["remote", "remote"]
        ):
            hosted.append((record["id"], path))
    assert len(hosted) >= 2, "stage two unindexed two-remote-seat LAN files to review restore and deletion"
    (restored, nested), (deleted, marked) = hosted[:2]
    original = nested.read_bytes()
    for path in records.glob("index.sqlite*"):
        path.unlink()

    process, port, token = start_server(server, out, "hosted", records, root=root)
    try:
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915}, accept_downloads=True)
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            frames = see_storage_frames(page)
            open_storage(page, port, token)
            page.locator('[data-act="storage:openlan"]').click()
            page.locator(f'[data-act="storage:lantick"][data-id="{deleted}"]').click()
            page.locator('[data-act="storage:landelete"]').click()
            expect(page.locator('[data-act="storage:confirm"]')).to_be_enabled()
            page.keyboard.press("Escape")
            assert marked.is_file()
            if not page.locator(f'[data-act="storage:lantick"][data-id="{restored}"]').is_visible():
                page.locator('[data-act="storage:openlan"]').click()
            candidate = page.locator(f'[data-act="storage:lantick"][data-id="{deleted}"]')
            if candidate.get_attribute("aria-pressed") == "true":
                candidate.click()
            page.locator(f'[data-act="storage:lantick"][data-id="{restored}"]').click()
            page.locator('[data-act="storage:lanrestore"]').click()
            page.locator('[data-act="storage:confirm"]').click()
            expect(page.locator('[data-act="storage:confirm"]')).to_have_count(0)
            assert not nested.exists() and (records / nested.name).read_bytes() == original

            open_games(page, port, token)
            page.locator('.gm-chips [data-f="hosted"]').click()
            row = page.locator(f'[data-act="games:open"][data-id="{restored}"]')
            expect(row).to_contain_text("Hosted")
            page.locator('[data-act="games:select"]').click()
            page.locator(f'[data-act="games:tick"][data-id="{restored}"]').click()
            page.locator('[data-act="games:star"]').click()
            expect(page.locator('[data-act="games:star"]')).to_have_attribute("aria-pressed", "true")
            page.locator('[data-act="games:selcancel"]').click()
            expect(row.locator(".gm-keep")).to_be_visible()
            row.click()
            page.locator('[data-act="games:watch"]').click()
            expect(page.locator("#watch iframe")).to_be_visible()
            [watch] = [
                f["result"]
                for f in frames
                if f.get("t") == "ask_data"
                and f.get("result")
                and f["result"].get("frames")
                and f["result"].get("id") == restored
            ]
            assert watch["seat"] == 0
            for side in ("you", "bot"):
                hands = [frame["view"][side]["hand"] for frame in watch["frames"]]
                assert any(hands) and all(card is not None for hand in hands for card in hand)

            page.locator('#watch [data-w="export"]').click()
            page.locator('.gx [data-act="games:xpwhat"][data-v="moment"]').click()
            page.locator('.gx [data-act="games:xpas"][data-f="png"]').click()
            page.locator('.gx [data-act="games:xpmake"]').click()
            share = page.locator('.gx [data-act="games:xpshare"]')
            expect(share).to_be_visible(timeout=120_000)
            with page.expect_download() as exported:
                share.click()
            exported.value.save_as(out / "hosted-seat-0.png")
            assert (out / "hosted-seat-0.png").stat().st_size > 0
            diagnostics.snapshot()
            page.close()
            for locale in ("en", "pt-BR"):
                review_page = browser.new_page(locale=locale, viewport={"width": 412, "height": 915})
                diagnostics.watch(review_page, f"review-{locale}")
                review_frames = see_storage_frames(review_page)
                review_page.add_init_script(f"localStorage.setItem('ygo-lang', {json.dumps(locale)});")
                open_games(review_page, port, token)
                review_page.locator('.gm-chips [data-f="hosted"]').click()
                review_page.locator(f'[data-act="games:open"][data-id="{restored}"]').click()
                review_page.locator('[data-act="games:analysis"]').click()
                review_page.locator('[data-act="games:ansection"][data-view="review"]').click()
                strings = json.loads((runtime / f"web/i18n/{locale}/server.json").read_text())
                expect(review_page.locator(".gm-review [role=alert]")).to_contain_text(
                    strings["server.storage.hosted_review"],
                )
                [refusal] = [
                    frame for frame in review_frames
                    if frame.get("t") == "ask_data" and frame.get("key") == f"games:review:{restored}"
                ]
                assert refusal["error"]["msg"] == "server.storage.hosted_review"
                review_page.close()
            browser.close()
    finally:
        _stop(process)


def packaged_checks(log: Path) -> None:
    passed = set(re.findall(r"^test prep::tests::(\w+) \.\.\. ok$", log.read_text(), re.MULTILINE))
    required = {
        "interrupted_rename_recovery_happens_before_replacement_and_purge",
        "interrupted_unpack_recovers_on_the_next_run_before_purging",
        "suffixed_trash_collisions_all_recover",
        "live_tree_user_file_survives_replacement",
        "a_failed_recovery_keeps_the_trash_and_does_not_replace",
        "differing_shared_files_keep_both_versions",
    }
    assert not required - passed, f"missing or failed packaged preparation cases: {sorted(required - passed)}"


def over_limit_rebuild(server: Path, runtime: Path, source: Path, live4: Path, out: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    manifest = json.loads((live4 / "manifest.json").read_text())
    original = live4 / manifest["journal"]["file"]
    session = original.name.removesuffix(".journal.jsonl.gz")
    ids = [record["id"] for record in manifest["records"]]
    assert len(ids) == 3
    journals = records / "journals"
    journals.mkdir(exist_ok=True)
    journal = Path(shutil.copyfile(original, journals / original.name))
    (journals / f"{session}.settled").write_text(
        json.dumps(
            {"v": 1, "session": session, "reason": "recovered", "ids": ids},
        )
    )
    (records / "state.json").write_text('{"limit_mib":1}\n')
    local_files = sorted(records.glob("*.match.json.gz"))
    local = next((record for path in local_files if not (record := read_record(path)).get("journal")), None)
    assert local is not None, "the rebuild fixture needs one ordinary full record"
    # Full journals are outside the budget. Put the existing games just below
    # 1 MiB so the three real live4 records push the reviewed usage above it.
    remaining = 850 * 1024 - sum(path.stat().st_size for path in local_files)
    assert remaining > 0, "the rebuild fixture must start below its cap"
    local["id"] = "00000000-0000-7000-8000-000000000001"
    local["fixture_padding"] = base64.b64encode(random.Random(0).randbytes(remaining)).decode()
    padded = records / f"{local['id']}.match.json.gz"
    assert not padded.exists()
    padded.write_bytes(gzip.compress(json.dumps(local).encode(), mtime=0))
    before = {p.name: p.read_bytes() for p in records.glob("*.match.json.gz")}
    assert before and not any(f"{id_}.match.json.gz" in before for id_ in ids)

    proc, port, token = start_server(server, out, "rebuild", records, root=root)
    try:
        assert storage_result(port, token, "storage_usage", {})["over_limit_bytes"] == 0
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            frames = see_storage_frames(page)
            open_storage(page, port, token)
            expect(page.locator('[data-act="storage:rebuild"]')).to_be_visible()
            page.locator('[data-act="storage:rebuild"]').click()
            confirm = page.locator('[data-act="storage:confirm"]')
            expect(confirm).to_be_enabled()
            expect(page.locator(".st-sheet")).to_contain_text("Over your limit")
            page.keyboard.press("Escape")
            expect(confirm).to_have_count(0)
            assert {p.name: p.read_bytes() for p in records.glob("*.match.json.gz")} == before
            assert not any(f.get("t") == "storage_rebuild_confirm" for f in frames)

            page.locator('[data-act="storage:rebuild"]').click()
            confirm.click()
            expect(confirm).to_have_count(0, timeout=120_000)
            [report] = [f["result"] for f in frames if f.get("t") == "storage_rebuild_confirm"]
            assert sorted(report["rebuilt"]) == sorted(ids) and report["removed"] == []
            assert report["over_limit_bytes"] > 0
            surviving = {p.name: p.read_bytes() for p in records.glob("*.match.json.gz")}
            assert set(surviving) - set(before) == {f"{id_}.match.json.gz" for id_ in ids}
            assert all(surviving[name] == original_bytes for name, original_bytes in before.items())
            assert journal.read_bytes() == original.read_bytes()
            browser.close()
    finally:
        _stop(proc)


def orphan_log(server: Path, runtime: Path, source: Path, out: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    [journal] = (records / "journals").glob("*.journal.jsonl.gz")
    session = journal.name.removesuffix(".journal.jsonl.gz")
    marker = journal.with_name(f"{session}.settled")
    ids = json.loads(marker.read_text())["ids"]
    assert ids
    for id_ in ids:
        (records / f"{id_}.match.json.gz").unlink()
    proc, port, token = start_server(server, out, "orphan", records, root=root)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            open_storage(page, port, token)
            page.locator('[data-act="storage:open"][data-kind="logs"]').click()
            page.locator(f'[data-act="storage:log"][data-id="{session}"]').click()
            expect(page.locator(".st-orphan")).to_contain_text("Match log without saved games")
            page.locator(".st-orphan button").click()
            expect(page.locator(".st-sheet")).to_contain_text("Delete 1 match log permanently?")
            assert journal.is_file() and marker.is_file()
            confirm = page.locator('[data-act="storage:confirm"]')
            confirm.click()
            expect(confirm).to_have_count(0)
            assert not journal.exists() and not marker.exists()
            browser.close()
    finally:
        _stop(proc)


def protected_trash(server: Path, runtime: Path, source: Path, out: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    trash = records / "trash"
    trash.mkdir(exist_ok=True)
    active = next(
        (path for path in sorted(records.glob("*.match.json.gz")) if not read_record(path).get("journal")),
        None,
    )
    assert active is not None, "stage a full local record for the legacy Trash check"
    eligible = trash / active.name
    active.replace(eligible)
    disputed = trash / "disputed.match.json.gz"
    disputed.write_bytes(b"disputed legacy record")
    process, port, token = start_server(server, out, "trash", records, root=root)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            frames = see_storage_frames(page)
            open_storage(page, port, token)
            page.locator('[data-act="storage:open"][data-kind="trash"]').click()
            sheet = page.locator(".st-sheet")
            expect(sheet.locator(".st-lrow.miss")).to_contain_text("disputed")
            expect(sheet.locator(".st-lrow:not(.miss)")).to_contain_text(
                active.name.removesuffix(".match.json.gz")
            )
            page.locator('[data-act="storage:confirm"]').click()
            expect(sheet).to_have_count(0)
            [report] = [f["result"] for f in frames if f.get("t") == "storage_delete_confirm"]
            assert report["removed"] == [active.name.removesuffix(".match.json.gz")]
            assert not eligible.exists() and disputed.read_bytes() == b"disputed legacy record"
            browser.close()
    finally:
        _stop(process)


def slim_fixture(helper: Path, live4: Path, out: Path) -> tuple[Path, Path]:
    manifest = json.loads((live4 / "manifest.json").read_text())
    name = manifest["journal"]["file"]
    records = out / "fixture/records"
    journals = records / "journals"
    journals.mkdir(parents=True)
    full = live4 / name
    # Use the three real duels verified in G0. The separate G3 arm still
    # exercises automatic publication after a fresh Multirole match.
    assert [pin["duel"] for pin in manifest["records"]] == [0, 1, 2]
    run_logged([str(helper), "slim-fixture", str(live4), str(journals / name)], out / "slim-fixture.log", 120)
    shutil.copyfile(live4 / manifest["index"]["file"], records / "index.sqlite")
    ids = [pin["id"] for pin in manifest["records"]]
    for id_ in ids:
        file = f"{id_}.match.json.gz"
        shutil.copyfile(live4 / file, records / file)
    (records.parent / "install_id").write_text("a94cb12f333c49ff8146d7a84be57e779\n")
    session = name.removesuffix(".journal.jsonl.gz")
    (journals / f"{session}.settled").write_text(json.dumps(
        {"v": 1, "session": session, "reason": "recovered", "ids": ids},
    ))
    return records, full


def journal_page(
    server: Path, runtime: Path, source: Path, out: Path, *, full_fixture: Path | None,
    diagnostics: GateDiagnostics,
) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    (journal,) = (records / "journals").glob("*.journal.jsonl.gz")
    session = journal.name.removesuffix(".journal.jsonl.gz")
    slim = full_fixture is not None
    proc, port, token = start_server(server, out, "journals", records, root=root)
    try:
        details = storage_result(port, token, "storage_journal", {"id": session})
        assert details["slim"] is slim and details["settled"] and details["head"]["session"] == session
        duels = details["duels"]
        if slim:
            assert [entry["duel"] for entry in duels] == [0, 1, 2], f"need a three-duel slim fixture: {duels}"
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915}, locale="en")
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            frames = see_storage_frames(page)
            if slim:
                first, middle, last = (duel["id"] for duel in duels)
                open_games(page, port, token)
                preview_game(page, first)
                second = storage_result(
                    port, token, "storage_delete_preview", {"kind": "games", "ids": [middle]}
                )
                consumed = {"preview_id": second["preview_id"]}
                report = storage_result(port, token, "storage_delete_confirm", consumed)
                assert report["removed"] == [middle]
                page.locator('[data-act="games:confirm"]').click()
                expect(page.get_by_text("This preview expired. Review again.", exact=True)).to_be_visible()
                assert storage_result(port, token, "storage_delete_confirm", consumed) == report
                assert (records / f"{first}.match.json.gz").is_file() and (
                    records / f"{last}.match.json.gz"
                ).is_file()
                assert not (records / f"{middle}.match.json.gz").exists()
                page.keyboard.press("Escape")
                open_games(page, port, token)
                preview_game(page, first)
                # Emulate the journal publisher's atomic replacement with the captured
                # full bytes while keeping exactly the same saved-game membership.
                replacement = journal.with_suffix(".replacement")
                original = journal.read_bytes()
                replacement.write_bytes(full_fixture.read_bytes())
                replacement.replace(journal)
                page.locator('[data-act="games:confirm"]').click()
                expect(page.locator(".gm-done")).to_contain_text("The match log changed.")
                assert (records / f"{first}.match.json.gz").is_file()
                replacement.write_bytes(original)
                replacement.replace(journal)
                _stop(proc)
                proc, port, token = start_server(server, out, "journal-restart", records, root=root)
                previous = run_socket(storage_request(port, token, "storage_delete_confirm", consumed))
                assert previous["error"]["msg"] == "server.storage.expired"
                open_games(page, port, token)
                page.locator(f'[data-act="games:open"][data-id="{last}"]').click()
                page.locator('[data-act="games:askgame"]').click()
                question = json.loads((runtime / "web/i18n/en/games.json").read_text())["games.ask_game_question"]
                expect(page.locator("#akin")).to_have_value(re.compile(rf"^{re.escape(question)}\s*$"))
                assert any(
                    frame.get("t") == "ask_data" and (frame.get("result") or {}).get("id") == last
                    for frame in frames
                ), "the surviving record did not load"
            open_storage(page, port, token)
            page.locator('[data-act="storage:open"][data-kind="logs"]').click()
            page.locator(f'[data-act="storage:log"][data-id="{session}"]').click()
            expect(page.locator(".st-jsum")).to_contain_text("Slim match log" if slim else "Full match log")
            expect(page.locator(".stlist").filter(has_text=session)).to_be_visible()
            assert duels, "the journal has no duels"
            if slim:
                expect(page.locator(".st-lrow.ord.miss")).to_contain_text("Duel 2")
                for duel in (duels[0], duels[2]):
                    expect(
                        page.locator(f'[data-act="storage:watchgame"][data-id="{duel["id"]}"]')
                    ).to_be_visible()
                page.locator(f'[data-act="storage:watchgame"][data-id="{duels[2]["id"]}"]').click()
                expect(page.locator("#watch iframe")).to_be_visible()
            page.screenshot(path=out / "journal.png", full_page=True)
            browser.close()
    finally:
        _stop(proc)


def packaged_handoff(helper: Path, log: Path, out: Path) -> Path:
    packaged_checks(log)
    out.mkdir()
    archive = out / "primers.tar.gz"
    shipped = b'{"decks":{"shared":{"study":{"games":1}}},"negated_by":{}}'
    relative = "data/primers/studied/primers.json"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo(relative)
        member.size = len(shipped)
        tar.addfile(member, io.BytesIO(shipped))

    def seed(root: Path, name: str, data: bytes) -> Path:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    for phase in ("stale", "legacy"):
        root = out / phase
        seed(root, ".assets/primers.id" if phase == "stale" else ".assets_id", b"old")
        live = b'{"decks":{"shared":{"study":{"games":2}}},"negated_by":{}}'
        seed(root, relative, live)
        old = seed(root, ".trash/" + relative, b'{"decks":{"old":{}},"negated_by":{}}')
        deck = seed(root, ".trash/data/primers.1/studied/decks/recovered.ydk", b"#main\n89631139\n")
        summary = seed(root, ".trash/data/primers.1/studied/summary.md", b"Recovered study\n")
        preserved = {path: path.read_bytes() for path in (old, deck, summary)}
        block = seed(root, "user/primers", b"obstruct primer recovery")
        cmd = [str(helper), "prepare", str(root), str(archive)]
        failed = subprocess.run([*cmd, phase], cwd=ROOT, capture_output=True, text=True, timeout=30)
        (out / f"{phase}-blocked.log").write_text(failed.stdout + failed.stderr)
        assert failed.returncode and "is kept and asset replacement did not start" in failed.stderr
        assert all(path.read_bytes() == data for path, data in preserved.items())
        assert (root / relative).read_bytes() == live
        block.unlink()

        run_logged([*cmd, phase], out / f"{phase}-unpack.log", 30)
        assert (root / relative).read_bytes() == shipped
        assert (root / ".trash").is_dir(), "the first process must leave cleanup to the next startup step"
        run_logged([*cmd, "cleanup"], out / f"{phase}-cleanup.log", 30)
        assert not (root / ".trash").exists()
        user = root / "user/primers/studied"
        assert (user / "decks/recovered.ydk").read_bytes() == preserved[deck]
        assert (user / "summary.md").read_bytes() == preserved[summary]
        assert json.loads((user / "primers.json").read_bytes())["decks"] == {
            "shared": {"study": {"games": 2}}, "old": {},
        }
        assert preserved[old] in [path.read_bytes() for path in (user / ".conflicts").rglob("primers.json")]
    return out / "legacy"


def see_requests(page) -> list[dict]:
    sent = []
    page.on("websocket", lambda socket: socket.on("framesent", lambda raw: sent.append(json.loads(raw))))
    return sent


def last_frame(frames: list[dict], type_: str) -> dict:
    return next(frame for frame in reversed(frames) if frame.get("t") == type_)


def bounded_select_all(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    # Use the production byte allowance (4 MiB). Each of the long IDs
    # contributes its own reviewed path and record pin to the retained scope.
    template = read_record(runtime / "config/samples/games/sample-6.match.json.gz")
    identity = (records.parent / "install_id").read_text().strip()
    human, bot = template["seats"]
    assert human["type"] == "human" and bot["type"] == "bot"
    template.update(seats=[dict(human, player=identity), bot], sample=False)
    bulk = 12_000
    for index in range(bulk):
        id_ = f"bounded-{index:05d}-" + "x" * 100
        record = dict(template, id=id_, mode="practice", practice=True, created="2026-10-01T00:00:00Z")
        write_record(records / f"{id_}.match.json.gz", record)
    # This fixture reconciles 12,000 compressed records before opening the socket.
    proc, port, token = start_server(server, out, "bounded", records, root=root, startup_timeout=240)
    try:
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page()
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            sent = see_requests(page)
            frames = see_storage_frames(page)
            open_games(page, port, token)
            page.locator('.gm-chips [data-f="practice"]').click()
            page.locator('[data-act="games:select"]').click()
            select_all = page.locator('[data-act="games:selall"]')
            expect(select_all).to_contain_text("12,003", timeout=60_000)
            select_all.click()
            page.locator('[data-act="games:delask"]').click()
            expect(page.get_by_text("Select fewer games.", exact=False)).to_be_visible(timeout=60_000)
            request = last_frame(sent, "storage_delete_preview")
            assert request["args"] == {"kind": "games", "filter": "practice", "q": ""}
            rejection = last_frame(frames, "storage_delete_preview")
            assert rejection["req"] == request["req"] and rejection["error"]["msg"] == "server.storage.select_fewer"
            assert len(json.dumps(rejection)) < 1024
            assert len(list(records.glob("*.match.json.gz"))) == bulk + 4
            page.keyboard.press("Escape")
            page.locator('[data-act="games:selcancel"]').click()
            preview_game(page, "legacy-local-1", timeout=60_000)
            expect(page.locator(".st-sub")).to_contain_text("1 game")
            page.locator('[data-act="games:confirm"]').click()
            expect(page.locator(".gm-done")).to_contain_text("Removed 1 game", timeout=60_000)
            confirmation = last_frame(sent, "storage_delete_confirm")
            report = last_frame(frames, "storage_delete_confirm")
            assert report["req"] == confirmation["req"]
            assert report["result"]["removed"] == ["legacy-local-1"]
            assert len(list(records.glob("*.match.json.gz"))) == bulk + 3
            assert (records / "lan-indexed.match.json.gz").is_file()
            browser.close()
    finally:
        _stop(proc)


def busy_downloads(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    pics = root / "data/cache/pics"
    small = pics / "small"
    small.mkdir(parents=True)
    jpeg = fixture_jpeg((55, 65, 75))
    keep, unlink_error, remove, arrival = (small / f"{code}.jpg" for code in (89631139, 46986414, 24094653, 74677422))
    for path in (keep, unlink_error, remove):
        path.write_bytes(jpeg)
    partial = root / "models/qwen3-embed-0.6b-fp16/onnx/model_fp16.onnx.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial model")
    records = copy_records(source, root / "runs/app/records")
    started, release = threading.Event(), threading.Event()

    class Art(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != f"/images/cards_small/{arrival.stem}.jpg":
                self.send_error(404)
                return
            started.set()
            if not release.wait(120):
                self.send_error(504)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)

        def log_message(self, *_args):
            pass

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Art)
    worker = threading.Thread(target=upstream.serve_forever, daemon=True)
    worker.start()
    model_barrier = out / "model"
    owner = borrower = None
    env = {
        "LD_PRELOAD": os.environ["STORAGE_GATE_FAULT"],
        "STORAGE_GATE_MODEL_BARRIER": str(model_barrier),
        "STORAGE_GATE_UNLINK_FAILURE": str(unlink_error),
        "DECKLIGHT_IMG_BASE": f"http://127.0.0.1:{upstream.server_port}",
    }
    art_result = []
    fetch = None

    def fetch_art(port, token):
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/img/{arrival.name}?t={token}", timeout=125,
            ) as response:
                art_result.append(response.read())
        except OSError as error:
            art_result.append(str(error))

    try:
        owner, port, token = start_server(server, out, "busy-owner", records, root=root, pics=pics, env=env)
        borrower, other_port, other_token = start_server(
            server, out, "busy-borrower", out / "borrowed/records", root=root, pics=pics, env=env,
        )
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page, "owner")
            # Disable the automatic bulk sync. The loopback request below owns the only art fetch.
            page.add_init_script("""
                localStorage.setItem('ygo-lang', 'en');
                localStorage.setItem('ygo-card-art', '0');
            """)
            replies = see_storage_frames(page)
            open_storage(page, port, token)
            page.locator('[data-act="storage:back"]').click()
            # The optional model has a real partial file and uses its normal Resume action.
            page.locator('[data-act="dm:download"]').click()
            ready = model_barrier.with_suffix(".ready")
            deadline = time.monotonic() + 15
            while not ready.exists() and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            assert ready.is_file(), "the owner did not enter model resume"
            fetch = threading.Thread(target=fetch_art, args=(port, token), daemon=True)
            fetch.start()
            assert started.wait(15), "the owner did not start its on-demand art fetch"
            borrower_page = browser.new_page(locale="en-US")
            diagnostics.watch(borrower_page, "borrower")
            open_storage(borrower_page, other_port, other_token)
            expect(borrower_page.locator(".st-body")).to_contain_text("managed by another running copy")
            served = borrower_page.request.get(f"http://127.0.0.1:{other_port}/img/{keep.stem}.jpg?t={other_token}")
            assert served.ok and served.body() == jpeg
            borrower_page.locator('[data-act="storage:back"]').click()
            locked = "Art and models are managed by another running copy"
            for action, prefix in (("artdelete", "art"), ("dm:remove", "dm")):
                borrower_page.locator(f'[data-act="{action}"]').click()
                expect(borrower_page.locator(".st-sheet")).to_contain_text(locked)
                borrower_page.locator(f'[data-act="{prefix}:close"]').last.click()
                expect(borrower_page.locator(".st-sheet")).to_have_count(0)

            page.locator('[data-act="storageopen"]').click()
            for kind in ("art", "models"):
                page.locator(f'[data-act="storage:open"][data-kind="{kind}"]').click()
                page.locator('[data-act="storage:select"]').click()
                page.locator('[data-act="storage:tick"]').first.click()
                page.locator('[data-act="storage:review"]').click()
                confirm = page.locator('[data-act="storage:confirm"]')
                expect(confirm).to_be_enabled()
                scratch = root / ".storage-previews"
                manifests = {path.name: path.read_bytes() for path in scratch.glob("*.manifest")}
                assert manifests
                refused = run_socket(storage_request(other_port, other_token, "storage_delete_preview", {"kind": kind}))
                diagnostics.reply("borrower-storage", refused)
                assert refused["error"]["msg"] == "server.storage.asset_locked"
                assert {path.name: path.read_bytes() for path in scratch.glob("*.manifest")} == manifests
                confirm.click()
                expect(confirm).to_have_count(0)
                busy_report = last_frame(replies, "storage_delete_confirm")["result"]
                assert busy_report["error"]["msg"] == "server.storage.busy" and busy_report["removed_count"] == 0
                expect(page.get_by_text("Busy", exact=False).first).to_be_visible()
                assert keep.read_bytes() == jpeg and partial.read_bytes() == b"partial model"
                page.locator('[data-act="storage:back"]').click()

            # Keep a reviewed manifest open while the real pending fetch completes.
            page.locator('[data-act="storage:open"][data-kind="art"]').click()
            page.locator('[data-act="storage:select"]').click()
            for path in (keep, unlink_error, remove):
                page.locator(f'[data-act="storage:tick"][data-id="small/{path.name}"]').click()
            page.locator('[data-act="storage:review"]').click()
            expect(confirm).to_be_enabled()
            keep.write_bytes(jpeg + b"new bytes")
            # Both transfers are held while the peer attempts a write and still serves existing bytes.
            refused = run_socket(storage_request(other_port, other_token, "storage_delete_preview", {"kind": "art"}))
            diagnostics.reply("borrower-storage", refused)
            assert refused["error"]["msg"] == "server.storage.asset_locked"
            served = borrower_page.request.get(f"http://127.0.0.1:{other_port}/img/{keep.stem}.jpg?t={other_token}")
            assert served.ok and served.body() == keep.read_bytes()
            release.set()
            model_barrier.with_suffix(".release").touch()
            deadline = time.monotonic() + 15
            while not arrival.is_file() and time.monotonic() < deadline:
                page.wait_for_timeout(100)
            fetch.join(timeout=5)
            assert art_result == [jpeg] and arrival.read_bytes() == jpeg, art_result
            # Wait for the terminal status from the forced DNS failure. An earlier
            # idle status (from Settings before Resume) does not prove the transfer ended.
            deadline = time.monotonic() + 15
            while not any(
                frame.get("t") == "describe_status" and not frame["downloading"] and frame["error"]
                for frame in replies
            ):
                assert time.monotonic() < deadline, "model resume did not release its lease"
                page.wait_for_timeout(100)
            confirm.click()
            expect(confirm).to_have_count(0)
            result = last_frame(replies, "storage_delete_confirm")["result"]
            assert result["removed_count"] == 1 and result["error_count"] == 1, result
            assert result["kept_changed_or_new"] == 1 and result["reclaimed_bytes"] == len(jpeg), result
            assert not remove.exists()
            assert unlink_error.read_bytes() == arrival.read_bytes() == jpeg
            assert keep.read_bytes() == jpeg + b"new bytes"
            assert partial.read_bytes() == b"partial model"
            usage = storage_result(port, token, "storage_usage", {})
            assert usage["asset_status"]["locked"]
            assert usage["owned"]["art"]["bytes"] >= sum(path.stat().st_size for path in (keep, unlink_error, arrival))
            assert result["remaining_bytes"] == sum(path.stat().st_size for path in (keep, unlink_error, arrival))
            page.locator('[data-act="storage:back"]').click()
            page.locator('[data-act="storage:back"]').click()
            page.locator('[data-act="artdelete"]').click()
            page.locator('[data-act="art:confirm"]').click()
            expect(page.locator(".st-sheet")).to_have_count(0)
            art_report = last_frame(replies, "storage_delete_confirm")["result"]
            assert art_report["removed_count"] == 2 and art_report["error_count"] == 1, art_report
            assert not keep.exists() and not arrival.exists() and unlink_error.read_bytes() == jpeg
            page.locator('[data-act="dm:remove"]').click()
            page.locator('[data-act="dm:confirm"]').click()
            expect(page.locator(".st-sheet")).to_have_count(0)
            model_report = last_frame(replies, "storage_delete_confirm")["result"]
            assert model_report["removed_count"] == 1 and model_report["reclaimed_bytes"] == len(b"partial model")
            assert model_report["remaining_bytes"] == 0 and not partial.exists()
            expect(page.locator('[data-act="dm:remove"]')).to_have_count(0)
            assert last_frame(replies, "describe_status")["bytes"] == 0
            browser.close()
    finally:
        release.set()
        model_barrier.with_suffix(".release").touch()
        close_process(borrower)
        close_process(owner)
        if fetch is not None:
            fetch.join(timeout=5)
        upstream.shutdown()
        upstream.server_close()
        worker.join()


def app_reply(port: int, token: str, request: dict, response: str, diagnostics: GateDiagnostics) -> dict:
    async def exchange():
        import websockets
        from websockets.exceptions import ConnectionClosed

        label = request.get("what", request["t"])
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as socket:
                raw = json.dumps(request)
                await socket.send(raw)
                diagnostics.requests.append(diagnostics.frame(label, raw))
                async with asyncio.timeout(45):
                    async for message in socket:
                        diagnostics.reply(label, message)
                        frame = json.loads(message)
                        if frame.get("t") == response and (
                            request.get("key") is None or frame.get("key") == request["key"]
                        ) and frame.get("progress") is None:
                            return frame
        except ConnectionClosed as error:
            raise AssertionError(f"app WebSocket closed while waiting for {response} for {request}: {error}") from error
        raise AssertionError(f"no {response} reply to {request}")

    return run_socket(exchange())


def game_reader(port: int, token: str, what: str, record: str, *, diagnostics: GateDiagnostics, **args) -> dict:
    scope = {"ids": [record], "as": "txt"} if what == "export" else {"record": record}
    return app_reply(port, token, {
        "t": "ask_data", "what": what, "key": f"storage-gate:{what}:{record}",
        "args": scope | args,
    }, "ask_data", diagnostics)


def historical_analysis(
    server: Path, runtime: Path, source: Path, full_source: Path, out: Path, *, diagnostics: GateDiagnostics,
) -> None:
    from playwright.sync_api import expect, sync_playwright

    root = out / "install"
    isolated_install(runtime, root)
    records = copy_records(source, root / "runs/app/records")
    full_ids = ("legacy-local-1", "legacy-local-2")
    for id_ in full_ids:
        name = f"{id_}.match.json.gz"
        source_record = read_record(full_source / name)
        assert source_record["kind"] == "full"
        install_id = (records.parent / "install_id").read_text().strip()
        for seat in source_record["seats"]:
            if seat["type"] == "human":
                seat["player"] = install_id
        write_record(records / name, source_record)
    [marker] = (records / "journals").glob("*.settled")
    first, survivor, *_ = json.loads(marker.read_text())["ids"]
    first_path = records / f"{first}.match.json.gz"
    cache = records / f"{first}.review.json"
    cache.write_bytes(b'{"description":"review stored before deletion"}')
    orphan = records / "historical-alias.review.json"
    orphan.write_bytes(b'{"description":"orphan historical output"}')
    proc, port, token = start_server(server, out, "historical", records, root=root)
    try:
        result = {"block": {"kind": "analysis_metrics", "record": "game-1"},
                  "summary": {"record": "game-1", "turns": 2}}
        messages = [
            {"role": "user", "content": "Review this game"},
            {"role": "assistant", "content": "Historical analysis: turn two decided the duel.", "tool_calls": [
                {"id": "metrics-1", "type": "function", "function": {
                    "name": "game_metrics", "arguments": '{"record":"game-1"}',
                }},
            ]},
            {"role": "tool", "tool_call_id": "metrics-1", "content": json.dumps(result)},
        ]
        now = "2026-12-01T00:00:00Z"
        assert app_reply(port, token, {"t": "ask_list"}, "ask_chats", diagnostics)["chats"] == []
        with closing(sqlite3.connect(out / "ask/chats.sqlite")) as db:
            db.execute("INSERT INTO chats (id, created, updated, title, head, preset, model) VALUES (?,?,?,?,?,?,?)",
                       ("history", now, now, "Historical review", "m2", "auto", "fixture"))
            for i, message in enumerate(messages):
                db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)", (
                    f"m{i}", "history", f"m{i-1}" if i else None, now,
                    message["role"], json.dumps(message), "{}",
                ))
            db.commit()

        expected_bytes = cache.stat().st_size + orphan.stat().st_size
        assert storage_result(port, token, "storage_usage", {})["analysis"]["bytes"] == expected_bytes
        with sync_playwright() as playwright, diagnostics.live():
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            open_games(page, port, token)
            preview_game(page, first)
            page.locator('[data-act="games:confirm"]').click()
            expect(page.locator(".gm-done")).to_contain_text("Removed 1 game")
            assert not first_path.exists()
            open_games(page, port, token)
            preview_game(page, full_ids[0])
            page.locator('[data-act="games:confirm"]').click()
            expect(page.locator(".gm-done")).to_contain_text("Removed 1 game")
            diagnostics.snapshot()
            page.close()
            for reader in ("game", "watch", "export"):
                for id_ in (first, full_ids[0]):
                    missing = game_reader(port, token, reader, id_, diagnostics=diagnostics)
                    error = missing.get("error") or {}
                    if reader == "game":
                        assert f'no saved game "{id_}"' in error.get("text", ""), missing
                    else:
                        assert error.get("msg") == "server.storage.game_missing", missing
                for id_ in (survivor, full_ids[1], "sample-1"):
                    good = game_reader(port, token, reader, id_, diagnostics=diagnostics)
                    assert good.get("result"), good

            # The legacy chat predates persistent record links and carries only the model-facing alias.
            # The direct reader checks above used their own app sockets.
            page = browser.new_page(viewport={"width": 412, "height": 915})
            diagnostics.watch(page)
            page.add_init_script("localStorage.setItem('ygo-lang', 'en');")
            open_games(page, port, token)
            page.locator('.bbar button[data-tab="ask"]').click()
            page.locator('[data-act="ask:list"]').click()
            page.locator('[data-act="ask:open"][data-id="history"]').click()
            expect(page.get_by_text("Historical analysis: turn two decided the duel.")).to_be_visible()
            expect(page.locator(".ab-rb .ab-linkmiss")).to_contain_text("Unavailable")
            expect(page.locator('.ab-rb [data-act="games:analysis"]')).to_have_count(0)
            assert orphan.read_bytes() == b'{"description":"orphan historical output"}'

            open_storage(page, port, token)
            assert storage_result(port, token, "storage_usage", {})["analysis"]["bytes"] == expected_bytes
            page.locator('[data-act="storage:rebuild"]').click()
            expect(page.locator('[data-act="storage:confirm"]')).to_be_enabled()
            page.locator('[data-act="storage:confirm"]').click()
            expect(page.locator('[data-act="storage:confirm"]')).to_have_count(0)
            assert first_path.is_file() and not cache.exists()
            assert storage_result(port, token, "storage_usage", {})["analysis"]["bytes"] == orphan.stat().st_size
            diagnostics.snapshot()
            page.close()
            reply = game_reader(port, token, "review", first, cached=True, diagnostics=diagnostics)
            assert reply["result"] == {"cached": False}, reply
            browser.close()
    except Exception as error:
        raise AssertionError(f"historical analysis failed (server exit status {proc.poll()}): {error}") from error
    finally:
        _stop(proc)


def age_cleanup(server: Path, runtime: Path, source: Path, out: Path) -> None:
    from playwright.sync_api import expect, sync_playwright

    for locale in ("en", "pt-BR"):
        location = out / locale
        root = location / "install"
        isolated_install(runtime, root)
        records = copy_records(source, root / "runs/app/records")
        template = read_record(records / "legacy-local-1.match.json.gz")
        cutoff = "2026-01-15T00:00:00.000Z"
        dates = {"before": "2026-01-14T23:59:59.999Z", "boundary": cutoff,
                 "after": "2026-01-15T00:00:00.001Z", "unknown": None}
        for label, created in dates.items():
            write_record(records / f"age-{label}.match.json.gz", dict(template, id=f"age-{label}", created=created))
        proc, port, token = start_server(server, location, "age", records, root=root, env={"TZ": "UTC"})
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(locale=locale)
                page.add_init_script(f"localStorage.setItem('ygo-lang', {json.dumps(locale)});")
                sent = see_requests(page)
                frames = see_storage_frames(page)
                open_storage(page, port, token)
                page.locator('[data-act="storage:open"][data-kind="games"]').click()
                age = page.get_by_role("button", name=read_locale(locale)["storage.age"], exact=True)
                for cancel in (True, False):
                    age.click()
                    page.locator('input[type="date"]').fill(cutoff[:10])
                    page.locator('[data-act="storage:review"]').click()
                    confirm = page.locator('[data-act="storage:confirm"]')
                    expect(confirm).to_be_enabled()
                    assert last_frame(sent, "storage_delete_preview")["args"]["before"] == cutoff[:10]
                    preview = last_frame(frames, "storage_delete_preview")["result"]
                    reviewed = storage_result(port, token, "storage_items", {"preview_id": preview["preview_id"]})
                    assert reviewed["total"] == preview["count"] == 1
                    assert [item["id"] for item in reviewed["items"]] == ["age-before"]
                    if cancel:
                        page.keyboard.press("Escape")
                        expect(confirm).to_have_count(0)
                        assert (records / "age-before.match.json.gz").is_file()
                    else:
                        confirm.click()
                        expect(confirm).to_have_count(0)
                report = last_frame(frames, "storage_delete_confirm")["result"]
                assert report["removed"] == ["age-before"]
                assert {p.stem.split(".")[0] for p in records.glob("age-*.match.json.gz")} == {
                    "age-boundary", "age-after", "age-unknown",
                }
                browser.close()
        finally:
            _stop(proc)


def star_controls(server: Path, runtime: Path, source: Path, out: Path, *, diagnostics: GateDiagnostics) -> None:
    from playwright.sync_api import expect, sync_playwright

    for locale in ("en", "pt-BR"):
        location = out / locale
        root = location / "install"
        isolated_install(runtime, root)
        records = copy_records(source, root / "runs/app/records")
        targets = ["legacy-local-1", "legacy-local-2", "legacy-local-3", "star-batch", "star-watch"]
        template = read_record(records / "legacy-local-3.match.json.gz")
        for id_ in targets[3:]:
            write_record(records / f"{id_}.match.json.gz", dict(template, id=id_))
        # These two starred files will be larger than the cap by themselves.
        padding = base64.b64encode(random.Random(17).randbytes(550_000)).decode()
        for id_ in targets[:2]:
            path = records / f"{id_}.match.json.gz"
            write_record(path, dict(read_record(path), gate_padding=padding))
        proc, port, token = start_server(server, location, "star", records, root=root)
        try:
            with sync_playwright() as playwright, diagnostics.live():
                browser = playwright.chromium.launch()
                page = browser.new_page(locale=locale)
                diagnostics.watch(page, locale)
                page.add_init_script(f"localStorage.setItem('ygo-lang', {json.dumps(locale)});")
                sent = see_requests(page)
                strings = json.loads((runtime / f"web/i18n/{locale}/games.json").read_text())
                for selected, gesture in zip((targets[:2], targets[2:4]), ("long press", "Select button"), strict=True):
                    id_, other = selected
                    open_games(page, port, token)
                    if gesture == "long press":
                        page.locator(f'[data-act="games:open"][data-id="{id_}"]').hover()
                        page.mouse.down()
                        page.wait_for_timeout(800)
                        page.mouse.up()
                        expect(page.locator(f'[data-act="games:tick"][data-id="{id_}"]')).to_have_attribute("aria-pressed", "true")
                    else:
                        page.locator('[data-act="games:select"]').click()
                        page.locator(f'[data-act="games:tick"][data-id="{id_}"]').click()
                    page.locator(f'[data-act="games:tick"][data-id="{other}"]').click()
                    button = page.locator('[data-act="games:star"]')
                    expect(button).to_have_accessible_name(strings["games.star"])
                    button.click()
                    expect(button).to_have_attribute("aria-pressed", "true")
                    assert set(last_frame(sent, "game_keep")["args"]["ids"]) == set(selected)
                open_games(page, port, token)
                page.locator(f'[data-act="games:open"][data-id="{targets[-1]}"]').click()
                page.locator('[data-act="games:watch"]').click()
                expect(page.locator("#watch iframe")).to_be_visible()
                watch = page.locator("#watch").get_by_role("button", name=strings["games.star"], exact=True)
                watch.click()
                expect(page.locator('#watch [data-w="keep"]')).to_have_attribute("aria-pressed", "true")
                expect(page.locator("#watch iframe")).to_be_visible()
                diagnostics.snapshot()
                browser.close()
        finally:
            _stop(proc)

        proc, port, token = start_server(server, location, "star-restart", records, root=root)
        try:
            def starred_ids():
                data = storage_result(port, token, "storage_items", {"kind": "games"})
                return {row["id"] for row in data["items"] if row["starred"]}

            assert starred_ids() == set(targets)
            # Set the standing policy without a reviewed cap eviction, to make
            # the next ordinary save the first operation allowed to enforce it.
            _stop(proc)
            state = records / "state.json"
            settings = json.loads(state.read_text())
            settings["limit_mib"] = 1
            state.write_text(json.dumps(settings))
            proc, port, token = start_server(server, location, "star-binding-cap", records, root=root)
            asyncio.run(save_fast_game(port, token, diagnostics))
            assert starred_ids() == set(targets)
            assert all((records / f"{id_}.match.json.gz").is_file() for id_ in targets)
            assert not (records / "lan-indexed.match.json.gz").exists(), "the binding cap did not evict the unstarred oldest"
            storage_result(port, token, "game_keep", {"id": targets[0], "keep": False})
            asyncio.run(save_fast_game(port, token, diagnostics))
            assert not (records / f"{targets[0]}.match.json.gz").exists()
            assert starred_ids() == set(targets[1:])
        finally:
            _stop(proc)


def test_storage_settings_and_export():
    server, out, runtime = runtime_paths()
    source = gate_path("STORAGE_GATE_RECORDS", "directory")
    room = gate_path("STORAGE_GATE_ROOM_OUT", "directory")
    live4 = gate_path("STORAGE_LIVE4_FIXTURE", "directory")
    gate_path("ORT_DYLIB_PATH")
    gate_path("PLAYWRIGHT_BROWSERS_PATH", "directory")
    prep_log = gate_path("STORAGE_GATE_PREP_LOG")
    helper = gate_path("STORAGE_GATE_HELPER", "executable")
    gate_path("STORAGE_GATE_FAULT")
    assert (source / "index.sqlite").is_file(), f"missing original app index: {source}"
    assert (source.parent / "install_id").is_file(), f"missing install identity: {source.parent}"
    assert not server.is_relative_to(ROOT / "rust/target"), (
        "stage the G4 binary outside the default target path"
    )

    out.mkdir(parents=True, exist_ok=False)
    cases = {}
    prepared = out / "packaged/legacy"

    def check(name, function, *args, evidence=None):
        print(f"PROGRESS G4 {name} started", flush=True)
        diagnostics = GateDiagnostics(out / evidence) if evidence else None
        try:
            if diagnostics is None:
                function(*args)
            else:
                function(*args, diagnostics=diagnostics)
        except (Exception, SystemExit) as error:  # noqa: BLE001 - preserve the other independent UI cases
            cases[name] = f"FAIL {error}"
            if diagnostics is not None:
                diagnostics.write_failure(traceback.format_exc())
        else:
            cases[name] = "pass"
        (out / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")
        print(f"PROGRESS G4 {name} {'pass' if cases[name] == 'pass' else 'FAIL'}", flush=True)

    def upgrade_records():
        copy_records(source, upgraded)
        process, port, token = start_server(server, out / "upgrade", "upgrade", upgraded)
        try:
            usage = storage_result(port, token, "storage_usage", {})
            assert usage["games"]["count"] == 4 and usage["lan"]["count"] == 2
            assert (upgraded / "lan-indexed.match.json.gz").is_file()
            assert not (upgraded / "rooms/lan-indexed.match.json.gz").exists()
            assert (upgraded / "rooms/lan-nested.match.json.gz").is_file()
            assert (upgraded / "rooms/lan-unlisted.match.json.gz").is_file()
            with closing(sqlite3.connect(upgraded / "rooms/index.sqlite")) as nested:
                assert nested.execute("SELECT id FROM matches").fetchall() == [("lan-nested",)]
        finally:
            _stop(process)

    check("production-packaged-preparation", packaged_handoff, helper, prep_log, prepared.parent)
    upgraded = out / "upgraded" / "records"
    check("records-upgrade", upgrade_records)
    if cases["records-upgrade"] == "pass":
        for script in ("games_check", "export_check"):
            check(
                script,
                run_logged,
                [
                    sys.executable,
                    "-u",
                    f"scripts/app/{script}.py",
                    str(upgraded),
                    str(out / script),
                    str(server),
                ],
                out / f"{script}.log",
                680,
            )
        if cases["production-packaged-preparation"] == "pass":
            check("settings-en-pt-BR-large", storage_settings, server, runtime, upgraded, out / "settings", prepared)
        check("bounded-filtered-select-all", bounded_select_all, server, runtime, upgraded, out / "select-all",
              evidence="select-all")
        check("age-cleanup", age_cleanup, server, runtime, upgraded, out / "age")
        check("star-controls-persistence-and-cap", star_controls, server, runtime, upgraded, out / "stars",
              evidence="stars")
        check("busy-downloads-and-unlink-failure", busy_downloads, server, runtime, upgraded, out / "busy",
              evidence="busy")
        check("shared-asset-lock-and-custom-server", owned_assets, server, runtime, upgraded, out / "assets",
              evidence="assets")
        check(
            "cap-preview-invalidation-replay-and-restart",
            cap_previews,
            server,
            runtime,
            upgraded,
            out / "cap",
            evidence="cap",
        )
        check("hosted-restore-watch-and-export", hosted_restore, server, runtime, upgraded, out / "hosted",
              evidence="hosted")
        check("over-limit-rebuild", over_limit_rebuild, server, runtime, upgraded, live4, out / "rebuild")
        check("empty-trash-protected-remainder", protected_trash, server, runtime, upgraded, out / "trash")

    def slim_journal(*, diagnostics):
        records, full = slim_fixture(helper, live4, out / "slim")
        journal_page(server, runtime, records, out / "slim", full_fixture=full, diagnostics=diagnostics)

    check("slim-journal-ui-and-two-clients", slim_journal, evidence="slim")
    check(
        "full-journal-ui",
        lambda *, diagnostics: journal_page(
            server, runtime, room / "rebuild1/records", out / "full", full_fixture=None, diagnostics=diagnostics
        ),
        evidence="full",
    )
    check("orphan-log-deletion", orphan_log, server, runtime, room / "main/records_a", out / "orphan")
    if cases["records-upgrade"] == "pass":
        check("historical-analysis-links", historical_analysis, server, runtime,
              room / "rebuild1/records", upgraded, out / "history", evidence="history")
    check(
        "localization",
        run_logged,
        ["uv", "run", "--no-project", "python", "scripts/app/i18n_build.py", "--check"],
        out / "i18n.log",
        60,
    )
    failures = {name: result for name, result in cases.items() if result != "pass"}
    assert not failures, f"G4 did not meet rev 7; see {out / 'cases.json'}\n{failures}"
