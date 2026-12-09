"""A5 end-to-end check: build a card pack, serve it over local HTTP, install it through the app's update path
(`packs_update` against `config/app/pack_source.json`, pinned manifest sha256), restart the server, and start a
duel with the new card.

The server's update source is read from `<root>/config/app/pack_source.json`, so the check runs the server on a
temporary root: the repository through symlinks, except that one file (the repository's copy is never written).

Run with `uv run python scripts/app/pack_e2e.py [--bin rust/target/debug/decklight-serve]` (default: the release build).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import zipfile
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import websockets

ROOT = Path(__file__).resolve().parents[2]
CODE = 999999001
NAME = "Pack Test Dragon"


def make_source(dir: Path) -> Path:
    src = dir / "source"
    (src / "script").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(src / "pack-test.cdb")
    con.execute(
        "CREATE TABLE datas (id INT, ot INT, alias INT, setcode INT, type INT, atk INT, def INT, "
        "level INT, race INT, attribute INT, category INT)"
    )
    con.execute(
        "CREATE TABLE texts (id INT, name TEXT, desc TEXT, "
        + ", ".join(f"str{i} TEXT" for i in range(1, 17))
        + ")"
    )
    con.execute("INSERT INTO datas VALUES (?, 1, 0, 0, 1, 1800, 1200, 4, 1, 1, 0)", (CODE,))
    con.execute(
        "INSERT INTO texts VALUES (" + ", ".join("?" * 19) + ")",
        (CODE, NAME, "An effect monster used by the A5 end-to-end check.", *[""] * 16),
    )
    con.commit()
    con.close()
    (src / "script" / f"c{CODE}.lua").write_text(
        "local s,id=GetID()\n"
        "function s.initial_effect(c)\n"
        "\tlocal e1=Effect.CreateEffect(c)\n"
        "\te1:SetType(EFFECT_TYPE_ACTIVATE)\n"
        "\te1:SetCode(EVENT_FREE_CHAIN)\n"
        "\tc:RegisterEffect(e1)\n"
        "end\n"
    )
    return src


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def serve_dir(dir: Path, port: int) -> ThreadingHTTPServer:
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(dir), **kw)

        def log_message(self, *_a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def build_pack(work: Path) -> Path:
    src = make_source(work)
    www = work / "www"
    www.mkdir(exist_ok=True)
    zip_path = www / "pack-test.zip"
    cmd = [
        sys.executable, str(ROOT / "scripts/app/build_card_pack.py"),
        "--source-dir", str(src), "--codes", str(CODE), "--id", "pack-e2e",
        "--prior-dir", str(ROOT / "data/cache/wsp_prior/public"),
        "--fake-emb", "--verify", "--verify-games", "1", "--out", str(zip_path),
    ]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"ALERT pack_e2e: build failed\n{r.stdout}\n{r.stderr}")
    return zip_path


def manifest_sha256(zip_path: Path) -> str:
    """The pin the source file carries: `install_zip` checks the sha of `manifest.json`, not of the zip."""
    with zipfile.ZipFile(zip_path) as z:
        return hashlib.sha256(z.read("manifest.json")).hexdigest()


def make_root(work: Path, url: str, sha: str) -> Path:
    """A temporary server root: every top-level entry of the repository through a symlink, except
    `config/app/pack_source.json`, which gets the served URL and its manifest pin. Writing the repository's own
    copy would change the app's shipped default, so it is never touched."""
    root = work / "root"
    root.mkdir()
    for ent in ROOT.iterdir():
        if ent.name != "config":
            (root / ent.name).symlink_to(ent)
    cfg = root / "config"
    cfg.mkdir()
    for ent in (ROOT / "config").iterdir():
        if ent.name != "app":
            (cfg / ent.name).symlink_to(ent)
    app = cfg / "app"
    app.mkdir()
    for ent in (ROOT / "config/app").iterdir():
        if ent.name != "pack_source.json":
            (app / ent.name).symlink_to(ent)
    (app / "pack_source.json").write_text(json.dumps({"url": url, "manifest_sha256": sha}))
    return root


BIN = ROOT / "rust/target/release/decklight-serve"


def start_server(root: Path, work: Path, packs: Path, token: str) -> tuple[subprocess.Popen, int]:
    bin_path = BIN
    if not bin_path.is_file():
        raise SystemExit(f"ALERT pack_e2e: build {bin_path} first")
    port = free_port()
    env = dict(os.environ)
    env.pop("YGO_EMB", None)
    env.pop("YGO_EXTRA_CARDS", None)
    p = subprocess.Popen(
        [str(bin_path), "--root", str(root), "--port", str(port), "--token", token,
         "--packs-dir", str(packs), "--records", str(work / "records")],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    deadline = time.time() + 120
    while time.time() < deadline:
        line = p.stdout.readline() if p.stdout else ""
        if line.startswith("listening on"):
            return p, int(line.split()[-1])
        if p.poll() is not None:
            err = p.stderr.read() if p.stderr else ""
            raise SystemExit(f"ALERT pack_e2e: server exited ({p.returncode})\n{err}")
    p.kill()
    raise SystemExit("ALERT pack_e2e: server did not listen in 120 s")


def stop_server(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill()


async def update_pack(port: int, token: str, url: str, size: int) -> tuple[dict, list[dict]]:
    """The user's tap: send `packs_update`, collect the progress frames and the installed status."""
    uri = f"ws://127.0.0.1:{port}/ws?t={token}"
    async with websockets.connect(uri, open_timeout=10, max_size=2**24) as ws:
        lobby = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
        if lobby.get("t") != "lobby":
            raise SystemExit(f"ALERT pack_e2e: first frame is not the lobby: {lobby}")
        if lobby.get("pack_update_url") != url:
            raise SystemExit(
                "ALERT pack_e2e: server read the wrong pack source: "
                f"{lobby.get('pack_update_url')} != {url}"
            )
        if (lobby.get("packs") or {}).get("state") != "stock":
            raise SystemExit(f"ALERT pack_e2e: a pack was installed at startup: {lobby.get('packs')}")

        await ws.send(json.dumps({"t": "packs_update"}))
        frames: list[dict] = []
        deadline = time.time() + 120
        while time.time() < deadline:
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
            if msg.get("t") == "error":
                raise SystemExit(f"ALERT pack_e2e: pack update refused: {msg.get('text')}")
            if msg.get("t") != "packs":
                continue
            frames.append(msg)
            if msg.get("installed") is True:
                progress = [f["progress"] for f in frames if isinstance(f.get("progress"), dict)]
                if not progress:
                    raise SystemExit("ALERT pack_e2e: the update reported no progress frames")
                last = progress[-1]
                if last.get("bytes") != size:
                    raise SystemExit(
                        f"ALERT pack_e2e: last progress bytes {last.get('bytes')} != pack size {size}"
                    )
                if last.get("total") != size:
                    raise SystemExit(
                        f"ALERT pack_e2e: progress total {last.get('total')} != pack size {size}"
                    )
                return msg, progress
        raise SystemExit("ALERT pack_e2e: no install frame arrived in 120 s")


async def duel(port: int, token: str) -> dict:
    deck = "#main\n" + "\n".join([str(CODE)] * 40) + "\n#extra\n!side\n"
    uri = f"ws://127.0.0.1:{port}/ws?t={token}"
    async with websockets.connect(uri, open_timeout=10) as ws:
        await ws.send(json.dumps({
            "t": "new_game",
            "deck": {"ydk": deck},
            "bot_deck": {"ydk": deck},
            "mode": "random",
            "first": "me",
        }))
        first_state = None
        for _ in range(40):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            if msg.get("t") == "error":
                raise SystemExit(f"ALERT pack_e2e: duel refused: {msg.get('text')}")
            if msg.get("t") == "state" and msg.get("view"):
                first_state = msg
                break
        if first_state is None:
            raise SystemExit("ALERT pack_e2e: no duel state arrived")
        await ws.send(json.dumps({"t": "surrender"}))
        return first_state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true", help="keep the scratch dir")
    ap.add_argument("--bin", type=Path, default=None, help="decklight-serve binary to test (default: release)")
    a = ap.parse_args()
    global BIN
    if a.bin:
        BIN = a.bin if a.bin.is_absolute() else ROOT / a.bin
    work = ROOT / "data/cache/app/a5" / f"e2e-{time.strftime('%Y%m%d-%H%M%S')}"
    work.mkdir(parents=True, exist_ok=True)
    token = "pack-e2e"
    try:
        zip_path = build_pack(work)
        sha = manifest_sha256(zip_path)
        port = free_port()
        srv = serve_dir(zip_path.parent, port)
        url = f"http://127.0.0.1:{port}/{zip_path.name}"
        root = make_root(work, url, sha)
        packs = work / "packs"
        server, sport = start_server(root, work, packs, token)
        try:
            base = f"http://127.0.0.1:{sport}"
            installed, progress = asyncio.run(update_pack(sport, token, url, zip_path.stat().st_size))
            pack = installed.get("packs") or {}
            if pack.get("state") != "active" or pack.get("id") != "pack-e2e":
                raise SystemExit(f"ALERT pack_e2e: pack not installed: {installed}")
            if not pack.get("restart_required"):
                raise SystemExit(f"ALERT pack_e2e: installed pack does not ask for a restart: {installed}")
            with httpx.Client(timeout=20) as c:
                st = c.get(f"{base}/packs/status?t={token}").json()
                if (st.get("packs") or {}).get("id") != "pack-e2e":
                    raise SystemExit(f"ALERT pack_e2e: status lost the installed pack: {st}")
            # Nothing is installed at startup: the new pack only becomes the live one on the next start.
            stop_server(server)
            server, sport = start_server(root, work, packs, token)
            base = f"http://127.0.0.1:{sport}"
            with httpx.Client(timeout=20) as c:
                st = c.get(f"{base}/packs/status?t={token}").json()
                pack = st.get("packs") or {}
                if pack.get("state") != "active" or pack.get("id") != "pack-e2e":
                    raise SystemExit(f"ALERT pack_e2e: pack not active after restart: {st}")
                if pack.get("restart_required"):
                    raise SystemExit(f"ALERT pack_e2e: pack still asks for a restart: {st}")
                card = c.get(f"{base}/card/{CODE}?t={token}").json()
                if card.get("name") != NAME:
                    raise SystemExit(f"ALERT pack_e2e: card text not loaded: {card}")
            state = asyncio.run(duel(sport, token))
            if not state.get("view"):
                raise SystemExit("ALERT pack_e2e: duel had no view")
            print(json.dumps({
                "ok": True,
                "pack": {"id": pack.get("id"), "cards": pack.get("cards"), "scripts": pack.get("scripts"),
                         "embeddings": pack.get("embeddings")},
                "update": {"manifest_sha256": sha, "progress_frames": len(progress),
                           "bytes": progress[-1].get("bytes"), "total": progress[-1].get("total")},
                "card": card.get("name"),
                "duel": {"turn": state["view"].get("turn"), "phase": state["view"].get("phase")},
                "zip": str(zip_path),
            }))
        finally:
            stop_server(server)
            srv.shutdown()
    finally:
        if not a.keep:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
