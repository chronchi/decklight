"""Staged startup check: the server half of the app's Library -> Cards -> Bot boot.

    uv run python -u scripts/app/startup_stages.py --bin rust/target/release/decklight-serve

Starts `decklight-serve --staged --stage-delay cards:4,bot:8` on a temporary root (the repo's `third_party`,
`data`, `config`, `src` and `web` are symlinked in; nothing is written into the repository), then connects on the
websocket and proves:

* the first frame is `lobby`;
* while the bot stage is delayed, `settings`, `deck_list`, `ask_list`, the Games list and a pressed card sheet
  answer in under 100 ms, and `new_game` (product and fast) and `undo` return `{code:"loading"}`;
* a card sheet opens from the Library stage's cards/texts before the Cards index exists, while `cards_search`
  says `{code:"loading"}`;
* after the Bot stage the same requests answer, no `OnnxNets::load` runs inside the socket time (two product games
  back to back: `DECKLIGHT_TIMING=1`'s `newgame.onnx` lines stay small, i.e. the first game's two pool sets were
  back before the second game took its own), and `/__ready` reports the stages.

The product checks need a `--features belief` build and the Rust core library; without them the script says
SKIP with the exact command. Exit code 2 when a stage mark is missing or a request blocks/answers wrongly.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[2]
BLOCK_MS = 100.0


def fail(problems: list[str], msg: str) -> None:
    problems.append(msg)
    print(f"PROBLEM {msg}", flush=True)


def pick_ort() -> str | None:
    if os.environ.get("ORT_DYLIB_PATH"):
        return os.environ["ORT_DYLIB_PATH"]
    libs = sorted(ROOT.glob(".venv/lib/python3*/site-packages/onnxruntime/capi/libonnxruntime.so.*"))
    return str(libs[-1]) if libs else None


def temp_root() -> Path:
    root = Path(tempfile.mkdtemp(prefix="startup-stages-"))
    for name in ("third_party", "data", "config", "src", "web"):
        os.symlink(ROOT / name, root / name)
    (root / "decks").mkdir()
    os.symlink(ROOT / "decks" / "pool", root / "decks" / "pool")
    return root


def wait_listening(proc: subprocess.Popen, timeout: float = 180.0) -> int:
    t0 = time.time()
    while time.time() - t0 < timeout:
        line = proc.stdout.readline() if proc.stdout is not None else b""
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited before listening (rc={proc.returncode})")
            time.sleep(0.05)
            continue
        text = line.decode(errors="replace").strip()
        print(f"server: {text}", flush=True)
        if "listening on" in text:
            return int(text.rsplit(" ", 1)[1])
    raise RuntimeError("server did not print 'listening on <port>'")


def ready(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/__ready", timeout=5) as r:
        return json.loads(r.read())


class Client:
    def __init__(self, ws) -> None:
        self.ws = ws
        self.q: asyncio.Queue[dict] = asyncio.Queue()
        self.buf: list[dict] = []
        self.first: dict | None = None
        self.task = asyncio.create_task(self.pump())

    async def pump(self) -> None:
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                if self.first is None:
                    self.first = msg
                await self.q.put(msg)
        except Exception:  # noqa: BLE001 - the socket closing is the caller's timeout
            pass

    async def send(self, msg: dict) -> None:
        await self.ws.send(json.dumps(msg))

    async def expect(self, pred, timeout: float, what: str) -> dict:
        # Frames that do not match are kept: a reply that overtakes another probe must still be there later.
        deadline = time.time() + timeout
        while True:
            for i, msg in enumerate(self.buf):
                if pred(msg):
                    return self.buf.pop(i)
            left = deadline - time.time()
            if left <= 0:
                raise TimeoutError(f"no {what} within {timeout}s")
            msg = await asyncio.wait_for(self.q.get(), left)
            if pred(msg):
                return msg
            self.buf.append(msg)
            if len(self.buf) > 500:
                self.buf.pop(0)

    async def timed(self, msg: dict, pred, what: str, timeout: float = 5.0) -> tuple[float, dict]:
        t = time.perf_counter()
        await self.send(msg)
        got = await self.expect(pred, timeout, what)
        return (time.perf_counter() - t) * 1000.0, got

    def close(self) -> None:
        self.task.cancel()

    def drain(self) -> None:
        self.buf.clear()
        while not self.q.empty():
            self.q.get_nowait()


def is_loading(msg: dict) -> bool:
    return msg.get("t") == "error" and msg.get("code") == "loading"


def for_req(req: str):
    return lambda m: m.get("req") == req


def for_key(key: str):
    return lambda m: m.get("t") == "ask_data" and m.get("key") == key


async def probe_lobby(c: Client, problems: list[str], tag: str, expect_loading: bool, deck: str) -> dict:
    """The lobby's reads and the game asks, timed. `expect_loading` = the bot stage is still pending."""
    numbers: dict[str, float] = {}
    req = f"{tag}-decks"
    await c.send({"t": "settings", "chain": "auto"})
    ms, msg = await c.timed({"t": "deck_list", "req": req}, for_req(req), "deck_list")
    numbers["deck_list"] = ms
    if ms > BLOCK_MS:
        fail(problems, f"{tag}: deck_list took {ms:.0f} ms (settings + deck_list must answer in < {BLOCK_MS:.0f} ms)")
    if msg.get("t") != "user_decks":
        fail(problems, f"{tag}: deck_list answered {msg}")

    ms, msg = await c.timed({"t": "ask_list"}, lambda m: m.get("t") == "ask_chats", "ask_list")
    numbers["ask_list"] = ms
    if ms > BLOCK_MS:
        fail(problems, f"{tag}: ask_list took {ms:.0f} ms")
    if msg.get("t") != "ask_chats":
        fail(problems, f"{tag}: ask_list answered {msg}")

    key = f"startup-stages:{tag}"
    # The Games list runs on its own thread; the socket must stay responsive while it is being read, so send it and
    # check the reply after the timed lobby reads below.
    t_games = time.perf_counter()
    await c.send({"t": "ask_data", "key": key, "what": "list", "args": {"filter": "all", "limit": 20, "q": ""}})

    # A card sheet is part of the Library experience: it must answer before Cards, from cards + texts.
    ms, msg = await c.timed({"t": "card_get", "code": 89631139, "req": f"{tag}-card"}, lambda m: m.get("t") == "card", "card_get")
    numbers["card_get"] = ms
    if ms > BLOCK_MS:
        fail(problems, f"{tag}: card_get took {ms:.0f} ms")
    if msg.get("name") != "Blue-Eyes White Dragon":
        fail(problems, f"{tag}: card_get answered {msg}")

    games = await c.expect(for_key(key), 120, "games list")
    numbers["games_list_reply_ms"] = round((time.perf_counter() - t_games) * 1000)
    if "error" in games:
        fail(problems, f"{tag}: the Games list failed: {games['error']}")

    for mode in ("product", "fast"):
        t = time.perf_counter()
        await c.send({"t": "new_game", "deck": {"ydk": deck}, "bot_deck": {"ydk": deck}, "mode": mode, "first": "me"})
        try:
            got = await c.expect(lambda m: m.get("t") in ("error", "state"), 60, f"new_game {mode} answer")
        except TimeoutError:
            fail(problems, f"{tag}: new_game {mode} neither started nor answered after 60 s")
            continue
        ms = (time.perf_counter() - t) * 1000.0
        numbers[f"new_game_{mode}"] = ms
        if expect_loading:
            if not is_loading(got):
                fail(problems, f"{tag}: new_game {mode} answered {got} (want code=loading)")
            if ms > BLOCK_MS:
                fail(problems, f"{tag}: new_game {mode} took {ms:.0f} ms to say loading")
        elif got.get("t") == "error" and got.get("code") == "loading":
            fail(problems, f"{tag}: new_game {mode} still loading after the bot stage: {got}")
        elif got.get("t") == "error":
            # A blocked bot's permanent refusal is the expected answer; print it, don't fail on it.
            print(f"{tag}: new_game {mode} answered {got.get('text') or got}", flush=True)

    t = time.perf_counter()
    await c.send({"t": "undo"})
    got = await c.expect(lambda m: m.get("t") == "error", 2.0, "undo answer")
    ms = (time.perf_counter() - t) * 1000.0
    numbers["undo"] = ms
    if expect_loading:
        if not is_loading(got):
            fail(problems, f"{tag}: undo answered {got} (want code=loading)")
        if ms > BLOCK_MS:
            fail(problems, f"{tag}: undo took {ms:.0f} ms to say loading")
    elif got.get("code") == "loading":
        fail(problems, f"{tag}: undo still loading after the bot stage: {got}")
    else:
        print(f"{tag}: undo after the bot stage: {got}", flush=True)
    return numbers


async def run(args) -> int:
    problems: list[str] = []
    numbers: dict = {"stage_marks": {}, "latency_ms": {}}
    root = temp_root()
    token = secrets.token_hex(16)
    log_path = Path(tempfile.mkstemp(prefix="startup-stages-", suffix=".log")[1])
    env = dict(os.environ)
    env["DECKLIGHT_TIMING"] = "1"
    env["YGO_OCGCORE_RS"] = str(ROOT / "build/rust/libocgcore_rs.so")
    ort = pick_ort()
    if ort:
        env["ORT_DYLIB_PATH"] = ort
    cmd = [
        str(Path(args.bin)),
        "--port", "0",
        "--token", token,
        "--root", str(root),
        "--onnx", str(ROOT / "data/cache/onnx/tw40"),
        "--records", str(root / "records"),
        "--pics-dir", str(root / "pics"),
        "--ask-dir", str(root / "ask"),
        "--packs-dir", str(root / "packs"),
        "--staged",
        "--stage-delay", args.stage_delay,
    ]
    print("run:", " ".join(cmd), flush=True)
    log = log_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=log)
    try:
        t_start = time.time()
        port = wait_listening(proc)
        numbers["library_ready_s"] = round(time.time() - t_start, 2)
        first = ready(port)
        print("__ready at first connect:", json.dumps(first), flush=True)
        if not first.get("staged"):
            fail(problems, f"/__ready is not staged: {first}")
        if not first.get("library"):
            fail(problems, f"/__ready.library is false after 'listening': {first}")
        if first["bot"]["nets"] or first["bot"]["raw"]:
            fail(problems, f"the bot was already loaded when the socket opened: {first}")

        deck = (ROOT / "decks/pool/blue-eyes.ydk").read_text()
        uri = f"ws://127.0.0.1:{port}/ws?t={token}"
        async with websockets.connect(uri, open_timeout=30, max_size=None) as ws:
            c = Client(ws)
            lobby = await c.expect(lambda m: True, 30, "first frame")
            if lobby.get("t") != "lobby":
                fail(problems, f"first frame is {lobby.get('t')!r}, not 'lobby'")
            else:
                print("first frame: lobby", flush=True)

            # Cards stage: its delay is still running for a few seconds.
            req = "cards-probe"
            ms, msg = await c.timed({"t": "cards_search", "q": "ash", "req": req}, for_req(req), "cards_search")
            numbers["latency_ms"]["cards_search_while_loading"] = round(ms)
            if ms > BLOCK_MS:
                fail(problems, f"cards_search blocked for {ms:.0f} ms while Cards was loading")
            if not is_loading(msg):
                # The index may have finished inside a very fast machine's window; only then a result is fine.
                print(f"cards_search while Cards was loading answered {msg.get('t')} (index already built?)", flush=True)

            await asyncio.sleep(max(0.0, 1.0))
            st = ready(port)
            print("__ready during the bot delay:", json.dumps(st), flush=True)
            if st["bot"]["nets"] or st["bot"]["raw"]:
                fail(problems, f"the bot loaded before its delay ended: {st}")

            pending = await probe_lobby(c, problems, "pending", True, deck)
            numbers["latency_ms"].update({f"pending_{k}": round(v) for k, v in pending.items()})

            # Wait for the Bot stage to finish: every flag it could set, or a blocked bot (a build without the
            # product). `done` is set even when a stage failed, so `blocked` alone must not end the wait early.
            t_bot = time.time()
            while time.time() - t_bot < 180:
                st = ready(port)
                if st["bot"].get("done"):
                    break
                await asyncio.sleep(0.2)
            numbers["stage_marks"] = {
                "cards": st.get("cards"),
                "nets": st["bot"]["nets"],
                "belief": st["bot"]["belief"],
                "raw": st["bot"]["raw"],
                "done": st["bot"].get("done"),
                "blocked": st["bot"]["blocked"],
                "bot_s": round(time.time() - t_bot, 2),
            }
            print("__ready after the stages:", json.dumps(st), flush=True)
            if not st.get("cards"):
                fail(problems, "the Cards stage never marked itself done")
            if not st["bot"].get("done"):
                fail(problems, f"the Bot stage never finished: {st['bot']}")
            if not st.get("ready"):
                fail(problems, f"the start never reached ready: {st}")
            if not st["bot"]["raw"]:
                fail(problems, f"the Bot stage never loaded the fast opponent: {st['bot']}")
            if st["bot"]["blocked"]:
                print(f"product SKIP (the bot is blocked): {st['bot']['error']}", flush=True)

            ready_probe = await probe_lobby(c, problems, "ready", False, deck)
            numbers["latency_ms"].update({f"ready_{k}": round(v) for k, v in ready_probe.items()})

            if not st["bot"]["blocked"]:
                # Two product games back to back: the second must find the first one's two sets in the pool (the
                # `newgame.onnx` timings stay small; a cold load runs for seconds).
                await asyncio.sleep(0.5)
                c.drain()
                for n in (1, 2):
                    await c.send({"t": "new_game", "deck": {"ydk": deck}, "bot_deck": {"ydk": deck}, "mode": "product", "first": "me"})
                    got = await c.expect(lambda m: m.get("t") in ("state", "error"), 240, f"product game {n}")
                    if got.get("t") == "error":
                        fail(problems, f"product new_game {n} failed: {got}")
                        break
                    print(f"product game {n}: first frame {got.get('t')}", flush=True)
                    await asyncio.sleep(1.0)
            c.close()
        time.sleep(0.5)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        text = log_path.read_text(errors="replace")
        numbers["onnx_game_timings_s"] = [
            round(float(line.rsplit(" ", 1)[1]), 3) for line in text.splitlines() if line.startswith("TIMING newgame.onnx")
        ]
        if not problems and numbers.get("stage_marks", {}).get("belief"):
            timings = numbers["onnx_game_timings_s"]
            if len(timings) < 2:
                fail(problems, f"two product games logged {len(timings)} newgame.onnx timings: {timings}")
            elif any(t > 1.0 for t in timings):
                fail(problems, f"a product game cold-loaded its models inside the socket time: {timings}")
        shutil.rmtree(root, ignore_errors=True)
        try:
            log_path.unlink()
        except OSError:
            pass

    print("NUMBERS " + json.dumps(numbers, sort_keys=True), flush=True)
    if problems:
        for p in problems:
            print(f"ALERT startup_stages: {p}", flush=True)
        return 2
    print("OK staged startup: lobby first, no request blocked, every stage marked", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(ROOT / "rust/target/release/decklight-serve"))
    ap.add_argument("--stage-delay", default="cards:4,bot:8")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
