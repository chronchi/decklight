#!/usr/bin/env python3
"""A2b-3c room gate: two app servers, one hosts a room and one joins it, both played by script over WebSocket.

    room_gate.py --rust-bin rust/target/release/decklight-serve --pair A:B --seed S --out DIR [--duels N]

Steps (each must hold, else exit 1):
  1. app A sends `room_host`; its room frame lists the port, at least one address and its own seat.
  2. a third page (app C) joins with a wrong password -> "Wrong password"; A's room survives (back to waiting).
  3. app B joins with the right password; both see two seats; B readies; A starts.
  4. both answer rock-paper-scissors / turn order, then play random legal options until the duel ends:
     results must agree (one "you", one "opponent"), both sides must have made decisions.
  5. `room_back` on both, a second duel, which B surrenders after a few decisions.
Writes every frame to DIR/frames.jsonl.gz and a summary to DIR/summary.json.

  --vs edopro-join: app A hosts, our standalone EDOPro client (`edopro-join`, StreamBot) joins and plays; one duel.
  --vs multirole:   a local Multirole (scripts/dev/multirole_local.sh, already built) holds a room created by
                    `edopro-join --create`; app A joins it by `127.0.0.1:7911#<room id>` and plays; one duel.
  --vs multirole --best-of 3: the G4 gate (plan §13 G4). The app adds a custom server through `online_server_add`,
                    finds the room by its notes marker through `online_rooms`, joins it with the password, plays a
                    whole match with one side-deck swap, and every G4 assertion is checked from the app's match
                    journal, the peer's packet log and both sides' records. The error arms (an illegal side deck, a
                    forced client-version mismatch) and the journal arms (kill mid-duel, kill between duels, a
                    byte-identical rebuild, the password grep) run too. G2 checks lflist parity, unknown-hash
                    rewriting, and refusal before deck upload. Each arm prints `PROGRESS G2|G4 <arm> pass|FAIL`
                    and the run exits 1 if any arm fails.
  --vs live --server "EU Central (Casual)" --best-of 3: G4b runs the main match once in a locked public room
                    after a loopback legality check, then verifies that its marker disappears from the list.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import re
import secrets
import shutil
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIVE_SERVER = "EU Central (Casual)"
LIVE_PAIR = "blue-eyes:blue-eyes"
LIVE_LIST_NAME = "2026.10 TCG"
LIVE_LIST_HASH = 390338427
LIVE_LIST_FILE = ROOT / "config/app/lflists/0TCG.lflist.conf"
LIVE_RULE = 1  # TCG card pool


class SplitMix:
    def __init__(self, seed: int) -> None:
        self.s = seed & (2**64 - 1)

    def next(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & (2**64 - 1)
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
        return z ^ (z >> 31)


def deck_text(name: str) -> str:
    p = Path(name)
    if not p.is_file():
        p = ROOT / "decks/pool" / f"{name}.ydk"
    return p.read_text()


def start_server(
    rust_bin: Path, run_dir: Path, tag: str, records: Path | None = None, *,
    root: Path = ROOT, pics: Path | None = None, env: dict[str, str] | None = None,
    startup_timeout: float = 60,
) -> tuple[subprocess.Popen, int, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    log = run_dir / f"server_{tag}.log"
    cmd = [
        "taskset", "-c", "0-3", str(rust_bin.resolve()), "--port", "0", "--token", token,
        "--records", str(records or run_dir / f"records_{tag}"), "--pics-dir", str(pics or run_dir / "pics"),
        "--ask-dir", str(run_dir / "ask"), "--root", str(root),
    ]
    with log.open("wb") as output:
        proc = subprocess.Popen(cmd, cwd=root, stdout=output, stderr=subprocess.STDOUT,
                                env=os.environ | (env or {}))
    end = time.monotonic() + startup_timeout
    with log.open(errors="replace") as output:
        while time.monotonic() < end:
            line = output.readline()
            if line.startswith("listening on "):
                return proc, int(line.split()[-1]), token
            if not line:
                if proc.poll() is not None:
                    raise SystemExit(f"server {tag} exited (rc={proc.returncode}); see {log}")
                time.sleep(0.05)
    _stop(proc)
    raise SystemExit(f"server {tag} did not start within {startup_timeout:g}s; see {log}")


class Page:
    """One app page: a WebSocket plus the frames it received."""

    def __init__(self, tag: str, ws, sink) -> None:
        self.tag, self.ws, self.sink = tag, ws, sink
        self.room: dict = {}
        self.queue: list[dict] = []
        self.decisions = 0
        self.ticks = 0
        self.auto_passes = 0
        self.tick_secs: list[float] = []
        self.errors: list[str] = []

    async def send(self, msg: dict) -> None:
        self.sink({"page": self.tag, "sent": {k: v for k, v in msg.items() if k != "password"}})
        await self.ws.send(json.dumps(msg))

    async def recv(self, timeout: float = 120.0) -> dict:
        frame = json.loads(await asyncio.wait_for(self.ws.recv(), timeout))
        self.sink({"page": self.tag, "frame": frame})
        if frame.get("t") == "room":
            self.room = frame
        if frame.get("t") == "error":
            self.errors.append(frame.get("text", ""))
        return frame

    async def until(self, pred, what: str, timeout: float = 60.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            f = await self.recv(max(0.1, end - time.time()))
            if pred(f):
                return f
        raise SystemExit(f"{self.tag}: timed out waiting for {what}; last room={self.room}")


def fail(msg: str) -> None:
    print(f"ALERT room_gate: {msg}", file=sys.stderr)
    raise SystemExit(1)


def seats_taken(room: dict) -> int:
    return sum(1 for s in room.get("seats") or [] if s)


async def play(page: Page, rng: SplitMix, surrender_after: int | None, slow: int = 0) -> dict:
    """Answer asks and prompts until this page's duel has a result; returns the final state frame."""
    while True:
        f = await page.recv(300)
        t = f.get("t")
        if t == "room":
            ask = f.get("ask")
            if ask == "rps":
                await page.send({"t": "room_rps", "hand": 1 + rng.next() % 3})
            elif ask == "first":
                await page.send({"t": "room_first", "first": True})
            elif f.get("state") == "ended" and f.get("error"):
                fail(f"{page.tag}: room ended early: {f['error']}")
            continue
        if t == "error":
            fail(f"{page.tag}: server error {f}")
        if t != "state":
            continue
        if f.get("thinking") is not None:
            page.ticks += 1
            secs = f["thinking"].get("seconds", 0)
            if page.tick_secs and secs < page.tick_secs[-1] and secs > 1.5:
                pass  # a new wait restarts the count
            page.tick_secs.append(secs)
            if not f["thinking"].get("who"):
                fail(f"{page.tag}: thinking frame without who: {f['thinking']}")
            continue
        page.auto_passes += sum(1 for e in f.get("log") or [] if e.get("kind") == "auto_pass")
        if f.get("result") is not None:
            return f
        if f.get("prompt") is not None:
            if surrender_after is not None and page.decisions >= surrender_after:
                await page.send({"t": "surrender"})
                surrender_after = None
                continue
            n = len(f["prompt"]["options"])
            if page.decisions < slow:
                await asyncio.sleep(2.5)
            page.decisions += 1
            await page.send({"t": "choose", "prompt": f["prompt"]["id"], "index": rng.next() % n})


async def gate(args) -> dict:
    import websockets

    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    out = gzip.open(run / "frames.jsonl.gz", "wt")
    n_lines = 0

    def sink(rec: dict) -> None:
        nonlocal n_lines
        out.write(json.dumps(rec, separators=(",", ":")) + "\n")
        n_lines += 1

    a_name, b_name = args.pair.split(":")
    deck_a, deck_b = deck_text(a_name), deck_text(b_name)
    procs = []
    summary: dict = {"pair": args.pair, "seed": args.seed}
    t0 = time.time()
    try:
        pa, port_a, tok_a = start_server(args.rust_bin, run, "a")
        procs.append(pa)
        pb, port_b, tok_b = start_server(args.rust_bin, run, "b")
        procs.append(pb)
        url = "ws://127.0.0.1:{}/ws?t={}"
        async with websockets.connect(url.format(port_a, tok_a), max_size=None) as wa, websockets.connect(
            url.format(port_b, tok_b), max_size=None
        ) as wb:
            A, B = Page("A", wa, sink), Page("B", wb, sink)
            await A.recv()  # lobby
            await B.recv()

            # 1. host
            await A.send({"t": "room_host", "deck": {"ydk": deck_a}, "name": "Kai", "password": "pw1"})
            r = await A.until(lambda f: f.get("t") == "room" and any(s and s.get("you") for s in f.get("seats") or []), "host seat")
            server = r["server"]
            port = int(server.rsplit(":", 1)[1])
            if r["role"] != "host" or not r.get("addresses") or r["note"] != "Games may be shared anonymously for research":
                fail(f"host room frame incomplete: {r}")
            summary["room_port"] = port
            summary["addresses"] = r["addresses"]

            # LAN discovery finds the room
            await B.send({"t": "room_scan"})
            r = await B.until(lambda f: f.get("t") == "rooms", "scan result", 15)
            summary["scan"] = r["rooms"]
            if not any(x.get("name") == "Kai's room" and x["address"].endswith(f":{port}") for x in r["rooms"]):
                fail(f"LAN scan did not find Kai's room: {r}")

            # 2. wrong password from a second page of app B (then B's real page joins)
            await B.send({"t": "room_join", "address": f"127.0.0.1:{port}", "password": "nope", "deck": {"ydk": deck_b}, "name": "Ren"})
            r = await B.until(lambda f: f.get("t") == "room" and f.get("state") == "ended", "wrong-password end")
            if r.get("error") != "Wrong password":
                fail(f"wrong password gave {r.get('error')!r}")
            await B.send({"t": "room_leave"})
            await B.until(lambda f: f.get("t") == "lobby", "lobby after leave")
            # The host rejoins its own room after the failed lobby.
            await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 1
                          and any(s and s.get("you") for s in f["seats"]), "host back to waiting", 20)
            await asyncio.sleep(0.5)

            # invalid address is a field error
            await B.send({"t": "room_join", "address": "a b", "deck": {"ydk": deck_b}})
            r = await B.until(lambda f: f.get("t") == "room", "address error")
            if r.get("field") != "address":
                fail(f"bad address gave {r}")

            for duel in range(args.duels):
                # 3. join, ready, start
                if duel == 0:
                    await B.send({"t": "room_join", "address": f"127.0.0.1:{port}", "password": "pw1", "deck": {"ydk": deck_b}, "name": "Ren"})
                await B.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 2 and f.get("name") == "Kai's room", "guest sees two seats", 30)
                await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 2, "host sees the guest", 30)
                await B.send({"t": "room_ready", "ready": True})
                await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and any(s and not s["you"] and s["ready"] for s in f["seats"]), "guest ready", 30)
                await A.send({"t": "room_start"})

                # 4. duel
                rng_a, rng_b = SplitMix(args.seed ^ duel), SplitMix(args.seed ^ 0xA5A5 ^ duel)
                surrender = 30 if duel == 1 else None
                slow = 2 if duel == 1 else 0
                fa, fb = await asyncio.gather(play(A, rng_a, None, slow), play(B, rng_b, surrender))
                wa_, wb_ = fa["result"]["winner"], fb["result"]["winner"]
                rec = {"duel": duel, "a": fa["result"], "b": fb["result"], "a_decisions": A.decisions, "b_decisions": B.decisions,
                       "a_ticks": A.ticks, "b_ticks": B.ticks, "a_auto_passes": A.auto_passes, "b_auto_passes": B.auto_passes}
                summary.setdefault("duels", []).append(rec)
                print(json.dumps(rec), file=sys.stderr, flush=True)
                if {wa_, wb_} != {"you", "opponent"}:
                    fail(f"duel {duel}: results disagree {fa['result']} vs {fb['result']}")
                if A.decisions == 0 or B.decisions == 0:
                    fail(f"duel {duel}: a side made no decision")
                if duel == 1 and (B.ticks < 2 or max(B.tick_secs) < 2.0):
                    fail(f"duel {duel}: B saw {B.ticks} thinking frames {B.tick_secs} while A waited 2.5 s twice")
                if duel == 1 and fb["result"].get("reason") != "surrender":
                    fail(f"duel {duel}: B surrendered but the reason is {fb['result']}")
                if duel == 1 and wb_ != "opponent":
                    fail(f"duel {duel}: B surrendered but result is {fb['result']}")
                if fa["view"] is None or fb["view"] is None:
                    fail("state frame without a view")
                await A.until(lambda f: f.get("t") == "room" and f.get("state") == "ended", "host room ended", 30)
                await B.until(lambda f: f.get("t") == "room" and f.get("state") == "ended", "guest room ended", 30)
                rec["b_tick_secs"] = B.tick_secs[:20]
                A.decisions = B.decisions = A.ticks = B.ticks = A.auto_passes = B.auto_passes = 0
                A.tick_secs, B.tick_secs = [], []
                if duel + 1 < args.duels:
                    # 5. back to the room
                    await A.send({"t": "room_back"})
                    await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and any(s and s.get("you") for s in f.get("seats") or []), "host back", 30)
                    await B.send({"t": "room_back"})
            for p in (A, B):
                # stale-prompt/"not your turn" errors are expected noise from racing clicks; nothing else is
                bad = [e for e in p.errors if e not in ("it is not your turn to choose",)]
                if bad:
                    fail(f"{p.tag} errors: {bad}")
            await A.send({"t": "room_leave"})
            await B.send({"t": "room_leave"})
    finally:
        out.close()
        for p in procs:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    summary["frames"] = n_lines
    summary["wall_s"] = round(time.time() - t0, 1)
    (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def edopro_join_cmd(args, deck: str, run: Path, extra: list[str]) -> list[str]:
    deck_path = Path(deck) if Path(deck).is_file() else ROOT / "decks/pool" / f"{deck}.ydk"
    return ["taskset", "-c", "0-3", str(args.rust_bin.parent / "edopro-join"), "--deck", str(deck_path),
            "--agent-seed", str(args.seed ^ 0x5BD1), "--record-dir", str(run / "client"), "--timeout", "60",  # not the app script's stream: equal throws tie forever
            "--packet-log", str(run / "client_packets.jsonl.gz"), *extra]


async def gate_vs_client(args) -> dict:
    """App A against a non-app EDOPro peer: `edopro-join` joining A's room, or A joining a Multirole room."""
    import urllib.request

    import websockets

    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    out = gzip.open(run / "frames.jsonl.gz", "wt")
    n_lines = 0

    def sink(rec: dict) -> None:
        nonlocal n_lines
        out.write(json.dumps(rec, separators=(",", ":")) + "\n")
        n_lines += 1

    shutil.rmtree(run / "client", ignore_errors=True)  # the result check reads the newest client record
    a_name, b_name = args.pair.split(":")
    procs: list[subprocess.Popen] = []
    summary: dict = {"pair": args.pair, "seed": args.seed, "vs": args.vs}
    t0 = time.time()
    client = None
    try:
        pa, port_a, tok_a = start_server(args.rust_bin, run, "a")
        procs.append(pa)
        async with websockets.connect(f"ws://127.0.0.1:{port_a}/ws?t={tok_a}", max_size=None) as wa:
            A = Page("A", wa, sink)
            await A.recv()
            clog = (run / "client.log").open("wb")
            if args.vs == "edopro-join":
                await A.send({"t": "room_host", "deck": {"ydk": deck_text(a_name)}, "name": "Kai", "password": "pw2"})
                r = await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting", "room open")
                port = int(r["server"].rsplit(":", 1)[1])
                client = subprocess.Popen(edopro_join_cmd(args, b_name, run, ["--host", "127.0.0.1", "--port", str(port),
                                          "--password", "pw2", "--name", "Ren"]), cwd=str(ROOT), stdout=clog, stderr=clog)
                await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and
                              any(s and not s["you"] and s["ready"] for s in f.get("seats") or []), "edopro-join ready", 60)
                await A.send({"t": "room_start"})
            else:
                client = subprocess.Popen(edopro_join_cmd(args, b_name, run, ["--host", "127.0.0.1", "--port", "7911",
                                          "--create", "--name", "Ren", "--password", "pw3"]),
                                          cwd=str(ROOT), stdout=clog, stderr=clog)
                room_id = None
                for _ in range(100):
                    await asyncio.sleep(0.2)
                    try:
                        listing = json.loads(urllib.request.urlopen("http://127.0.0.1:7922/api/getrooms", timeout=2).read())
                    except OSError:
                        continue
                    rooms = listing.get("rooms") or []
                    if rooms:
                        room_id = rooms[0]["roomid"]
                        summary["listing"] = rooms[0]
                        break
                if room_id is None:
                    fail("Multirole lists no room created by edopro-join")
                await A.send({"t": "room_join", "address": f"127.0.0.1:7911#{room_id}", "password": "pw3",
                              "deck": {"ydk": deck_text(a_name)}, "name": "Kai"})
                await A.until(lambda f: f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 2, "two seats", 60)
                await A.send({"t": "room_ready", "ready": True})
            fa = await play(A, SplitMix(args.seed), None)
            summary["result"] = fa["result"]
            summary["decisions"] = A.decisions
            summary["auto_passes"] = A.auto_passes
            summary["ticks"] = A.ticks
            print(json.dumps({k: summary[k] for k in ("result", "decisions", "auto_passes", "ticks")}), file=sys.stderr)
            if A.decisions == 0:
                fail("the app made no decision")
            rc = client.wait(timeout=120)
            recs = sorted((run / "client").glob("*.json"))
            crec = json.loads(recs[-1].read_text()) if recs else {}
            summary["client_rc"] = rc
            summary["client_winner"] = crec.get("winner")
            summary["client_retries"] = crec.get("retries")
            if rc != 0 or crec.get("retries"):
                fail(f"edopro-join rc={rc} retries={crec.get('retries')} alerts={crec.get('alerts')}")
            cw = crec.get("winner")
            cseat = crec.get("seat")
            if cw is None or cseat is None:
                fail(f"edopro-join record has no winner/seat: {crec}")
            client_won = cw[0] == cseat
            if client_won != (fa["result"]["winner"] == "opponent"):
                fail(f"results disagree: app {fa['result']} vs client winner {cw} seat {cseat}")
            bad = [e for e in A.errors if e != "it is not your turn to choose"]
            if bad:
                fail(f"app errors: {bad}")
            await A.send({"t": "room_leave"})
    finally:
        out.close()
        if client is not None and client.poll() is None:
            client.kill()
        for p in procs:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    summary["frames"] = n_lines
    summary["wall_s"] = round(time.time() - t0, 1)
    (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


# ---------------------------------------------------------------- G4 (plan §13): journals, packet logs, arms
#
# Everything below reads the two artifacts the G4 arm needs and are pure functions (the unit test in
# `tests/app/test_room_gate_g4.py` runs them on a synthetic journal): the app's match journal (§8.1) and the peer's
# packet log (`decklight-edopro/src/log.rs`). The gate itself drives the app over its WebSocket and never speaks the
# EDOPro wire.

CTOS_UPDATE_DECK = 0x2
CTOS_JOIN_GAME = 0x12
CTOS_LEAVE_GAME = 0x13
STOC_GAME_MSG = 0x1
STOC_ERROR_MSG = 0x2
STOC_CHANGE_SIDE = 0x7
STOC_WAITING_SIDE = 0x8
STOC_JOIN_GAME = 0x12
STOC_DUEL_START = 0x15
STOC_REMATCH = 0xF1
MSG_START = 0x4
MSG_WIN = 0x5
WIN_REASON_CONNECTION_LOST = 0x04  # Multirole's YGOPro/Constants.hpp
MSG_NEW_TURN = 0x28

#: EDOPro's lflist seed (`gframe/deck_manager.cpp:57`, `decklight-rooms/src/lflist.rs`).
LFLIST_SEED = 0x7DFCEE6A


def lflist_hash(text: str) -> int:
    """EDOPro's hash of the *first* list in an lflist file (`LoadLFListSingle`), the value `--lflist` takes.

    A port of `decklight-rooms/src/lflist.rs::parse_impl`; the counts outside EDOPro's shift range are skipped, as
    that function does when it is hashing (the parser refuses them, the hash cannot).
    """
    h = 0
    started = False
    for raw in text.splitlines():
        line = raw.split("\r", 1)[0]
        if not line or line.startswith("#"):
            continue
        if line.startswith("!"):
            if started:
                break  # the hash covers the first list only
            started, h = True, LFLIST_SEED
            continue
        if not started or line.startswith("$whitelist"):
            continue
        space = line.find(" ")
        if space < 0:
            continue
        after = line[space + 1 :]
        end = 0
        while end < len(after) and (after[end].isdigit() or after[end] == "-"):
            end += 1
        try:
            code, count = int(line[:space]), int(after[:end])
        except ValueError:
            continue
        if code == 0 or not -26 <= count <= 4:
            continue
        code &= 0xFFFFFFFF
        left = ((code << 18) & 0xFFFFFFFF) | (code >> 14)
        right = ((code << (27 + count)) & 0xFFFFFFFF) | (code >> (5 - count))
        h ^= left ^ right
        h &= 0xFFFFFFFF
    return h


def multirole_lflist_hash(text: str) -> int:
    """The hash Multirole registers for the first list in a file, which is what `--lflist` must carry.

    Multirole's `BanlistParser` skips a list whose hash is still `BANLIST_HASH_MAGIC` (`ConditionallyAdd`,
    `Service/BanlistProvider.cpp`), so a file whose first list has no entries registers no banlist and a room created
    with it echoes `banlist_hash: 0`; EDOPro's own `LoadLFListSingle` would keep the seed. The gate sends what
    Multirole knows, and asserts the echo.
    """
    entries = 0
    started = False
    for raw in text.splitlines():
        line = raw.split("\r", 1)[0]
        if not line or line.startswith("#"):
            continue
        if line.startswith("!"):
            if started:
                break
            started = True
            continue
        if not started or line.startswith("$whitelist") or " " not in line:
            continue
        code, _, rest = line.partition(" ")
        end = 0
        while end < len(rest) and (rest[end].isdigit() or rest[end] == "-"):
            end += 1
        try:
            c, n = int(code), int(rest[:end])
        except ValueError:
            continue
        if c and -26 <= n <= 4:
            entries += 1
    return lflist_hash(text) if entries else 0


def gunzip_prefix(raw: bytes) -> tuple[bytes, bool]:
    """The uncompressed prefix of a gzip member and whether it ended abruptly (no readable footer).

    A killed writer leaves no footer and may leave a torn last line; `decompressobj` hands back everything it could
    decode and `eof` stays false, which is the "journal ended abruptly" of plan §8.1, never an error.
    """
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        text = d.decompress(raw)
    except zlib.error:
        text = b""
    return text, not bool(d.eof)


@dataclass
class Journal:
    """One decoded match journal: its head and every complete JSON line after it."""

    head: dict
    lines: list[dict] = field(default_factory=list)
    abrupt: bool = False
    text: bytes = b""
    torn: bytes = b""


def decode_journal(raw: bytes) -> Journal:
    """Decode a journal file leniently: complete lines only, a torn tail dropped and reported (plan §8.1, U10)."""
    text, abrupt = gunzip_prefix(raw)
    cut = text.rfind(b"\n")
    complete, torn = (text[: cut + 1], text[cut + 1 :]) if cut >= 0 else (b"", text)
    if torn:
        abrupt = True
    lines: list[dict] = []
    for chunk in complete.split(b"\n"):
        if not chunk:
            continue
        try:
            value = json.loads(chunk)
        except json.JSONDecodeError:
            abrupt = True
            continue
        if isinstance(value, dict):
            lines.append(value)
        else:
            abrupt = True
    if not lines:
        raise ValueError("no journal head")
    head = lines.pop(0)
    if head.get("v") != 1:
        raise ValueError(f"not a v1 match journal (head {head})")
    return Journal(head=head, lines=lines, abrupt=abrupt, text=text, torn=torn)


def read_journal(path: Path) -> Journal:
    return decode_journal(Path(path).read_bytes())


def read_packet_log(path: Path) -> list[dict]:
    """The peer's `.jsonl.gz` packet log: `{"dir":"s"|"r","p":proto,"x":hex}` lines."""
    text, _ = gunzip_prefix(Path(path).read_bytes())
    out: list[dict] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            v = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(v, dict):
            out.append(v)
    return out


def journal_frames(j: Journal, direction: str | None = None, proto: int | None = None) -> list[dict]:
    out = []
    for line in j.lines:
        if "dir" not in line or "hex" not in line:
            continue
        if direction is not None and line.get("dir") != direction:
            continue
        if proto is not None and line.get("proto") != proto:
            continue
        out.append(line)
    return out


def journal_decks(j: Journal) -> list[dict]:
    return [line for line in j.lines if line.get("ev") == "deck"]


def journal_events(j: Journal, ev: str) -> list[dict]:
    return [line for line in j.lines if line.get("ev") == ev]


def duel_starts(j: Journal) -> list[int]:
    """Line indices of the duel segments' `MSG_START` frames (one per duel)."""
    out = []
    for i, line in enumerate(j.lines):
        if line.get("dir") != "in" or line.get("proto") != STOC_GAME_MSG:
            continue
        try:
            payload = bytes.fromhex(line.get("hex") or "")
        except ValueError:
            continue
        if payload[:1] == bytes([MSG_START]):
            out.append(i)
    return out


def deck_in_force(j: Journal, before: int) -> dict:
    """The full deck version in force at a line index (`ev:"deck"` before it, else the head's version 0)."""
    for line in reversed(j.lines[:before]):
        if line.get("ev") == "deck":
            return {"v": line.get("v"), "main": line.get("main"), "extra": line.get("extra"), "side": line.get("side")}
    d = j.head.get("decks", [{}])[0]
    return {"v": d.get("v", 0), "main": d.get("main"), "extra": d.get("extra"), "side": d.get("side")}


def decode_update_deck(payload: bytes) -> tuple[list[int], list[int]]:
    """`CTOS_UPDATE_DECK` -> (main + extra codes, side codes); the wire joins main and extra."""
    if len(payload) < 8:
        raise ValueError("deck packet too short")
    mainc, sidec = struct.unpack_from("<II", payload)
    if 8 + 4 * (mainc + sidec) > len(payload):
        raise ValueError(f"deck packet claims {mainc}+{sidec} cards in {len(payload)} bytes")
    codes = list(struct.unpack_from(f"<{mainc + sidec}I", payload, 8)) if mainc + sidec else []
    return codes[:mainc], codes[mainc:]


def journal_deck_sends(j: Journal) -> list[dict]:
    """The app's side-deck sends: every `CTOS_UPDATE_DECK` after the join's own deck (the first one)."""
    out = []
    seen = 0
    for line in j.lines:
        if line.get("dir") != "out" or line.get("proto") != CTOS_UPDATE_DECK:
            continue
        seen += 1
        if seen == 1:
            continue  # the deck sent on `STOC_JOIN_GAME`
        try:
            main_extra, side = decode_update_deck(bytes.fromhex(line.get("hex") or ""))
        except ValueError:
            out.append({"main_extra": None, "side": None})
            continue
        out.append({"main_extra": main_extra, "side": side})
    return out


def peer_deck_sends(log: list[dict]) -> list[dict]:
    """The peer's own deck uploads, including its lobby upload first."""
    sent = [line for line in log if line.get("p") == CTOS_UPDATE_DECK and line.get("dir") == "s"]
    out = []
    for line in sent:
        try:
            main_extra, side = decode_update_deck(bytes.fromhex(line.get("x") or ""))
        except ValueError:
            out.append({"main_extra": None, "side": None})
            continue
        out.append({"main_extra": main_extra, "side": side})
    return out


def side_ack_problems(j: Journal) -> list[str]:
    # Multirole Sidedecking.cpp:111-117 installs the upload and acknowledges only its sender
    # with STOC_DUEL_START. It starts the next duel once both players have submitted.
    change = ("in", STOC_CHANGE_SIDE)
    upload = ("out", CTOS_UPDATE_DECK)
    ack = ("in", STOC_DUEL_START)
    starts = duel_starts(j)
    problems = []
    for duel, (start, end) in enumerate(zip(starts, starts[1:]), 1):
        packets = [
            (line.get("dir"), line.get("proto"))
            for line in j.lines[start:end]
            if (line.get("dir"), line.get("proto")) in (change, upload, ack)
        ]
        if packets != [change, upload, ack]:
            problems.append(f"after duel {duel}, expected CHANGE_SIDE, one upload and its DUEL_START acknowledgement; got {packets}")
    return problems


def payload_problems(got: dict, want: dict, what: str) -> list[str]:
    """Compare one side-deck payload with the deck the gate sent; counts and the card multiset both matter."""
    if got.get("main_extra") is None or got.get("side") is None:
        return [f"{what}: undecodable CTOS_UPDATE_DECK"]
    want_main_extra = list(want["main"]) + list(want["extra"])
    problems = []
    if len(got["main_extra"]) != len(want_main_extra):
        problems.append(f"{what}: main+extra {len(got['main_extra'])} cards, expected {len(want_main_extra)}")
    if len(got["side"]) != len(want["side"]):
        problems.append(f"{what}: side {len(got['side'])} cards, expected {len(want['side'])}")
    if Counter(got["main_extra"]) != Counter(want_main_extra) or Counter(got["side"]) != Counter(want["side"]):
        problems.append(f"{what}: main+extra or side card multiset differs")
    return problems


def change_side_problems(j: Journal, expected: int) -> list[str]:
    n = len(journal_frames(j, "in", STOC_CHANGE_SIDE))
    return [] if n == expected else [f"{n} STOC_CHANGE_SIDE frames, expected {expected} (one per inter-duel gap)"]


def rematch_problems(j: Journal) -> list[str]:
    n = len(journal_frames(j, "in", STOC_REMATCH))
    return [] if n == 0 else [f"{n} STOC_REMATCH frames; a decided match must not ask for a rematch"]


def live_disconnect_problems(j: Journal, result: dict | None) -> list[str]:
    """A wire-reported disconnect ends the room and fails the live Bo3 gate at any score."""
    for line in reversed(journal_frames(j, "in", STOC_GAME_MSG)):
        try:
            payload = bytes.fromhex(line["hex"])
        except ValueError:
            continue
        if len(payload) < 3 or payload[0] != MSG_WIN or payload[2] != WIN_REASON_CONNECTION_LOST:
            continue
        problems = [f"the opponent disconnected (MSG_WIN reason 4, winning seat {payload[1]})"]
        if (result or {}).get("reason") != "disconnect":
            problems.append(f"the app did not report the disconnect in its final result: {result!r}")
        return problems
    return []


def match_end_problems(j: Journal, info: dict) -> list[str]:
    problems = rematch_problems(j)
    ended = info["ended"] or {}
    match = ended.get("match") or {}
    needed = match.get("needed")
    you, opponent = match.get("you"), match.get("opponent")
    if ended.get("state") != "ended":
        problems.append("the room never reached the ended state")
    if match.get("phase") != "match_over":
        problems.append(f"the final room frame's match phase is {match.get('phase')!r}")
    if not all(isinstance(n, int) for n in (you, opponent, needed)):
        problems.append(f"the final score is incomplete: {match}")
    elif max(you, opponent) != needed:
        problems.append(f"the final score {you}-{opponent} does not reach {needed} wins")
    started, finished = match.get("duel"), match.get("duels")
    if finished != info["duels"] or started != info["duels"]:
        problems.append(f"the final score counts {finished}/{started} duels, {info['duels']} started")
    if info["early_result_frames"]:
        problems.append(f"a state frame carried a result before the match was over: {info['early_result_frames'][:2]}")
    gaps = max(0, info["duels"] - 1)
    if info["siding_steps"] != gaps:
        problems.append(f"{info['siding_steps']} siding step(s) for {gaps} gap(s)")
    return problems


def password_problems(j: Journal, password: str) -> list[str]:
    """The journal never carries the room password (plan §8.1, A2-3/B2-3): plain, UTF-8 hex and UTF-16 hex."""
    if not password:
        return []
    raw = j.text
    problems = []
    checks = {
        "the password string": password.encode(),
        "the password's UTF-8 hex": password.encode().hex().encode(),
        "the password's UTF-16 hex": password.encode("utf-16-le").hex().encode(),
    }
    for what, needle in checks.items():
        if needle and needle in raw:
            problems.append(f"the decompressed journal contains {what}")
    joins = [line for line in journal_frames(j, "out", CTOS_JOIN_GAME)]
    if not joins:
        problems.append("no CTOS_JOIN_GAME in the journal")
    elif not any(line.get("redacted") == ["password"] for line in joins):
        problems.append("the CTOS_JOIN_GAME line does not say redacted:[\"password\"]")
    return problems


def kill_tail_problems(before: Journal, after: Journal) -> list[str]:
    """U10: after `kill -9` every flushed line is still decodable and the last logged line is the last one."""
    problems = []
    if len(after.lines) < len(before.lines):
        problems.append(f"the journal lost lines: {len(before.lines)} before the kill, {len(after.lines)} after")
    elif after.lines[: len(before.lines)] != before.lines:
        problems.append("the lines written before the kill changed")
    if not after.abrupt:
        problems.append("the journal has a gzip footer after SIGKILL (the writer was not the last thing to run)")
    for i, line in enumerate(after.lines):
        if "ev" in line:
            continue
        if not (isinstance(line.get("hex"), str) and len(line["hex"]) % 2 == 0):
            problems.append(f"line {i} is not a complete frame line: {line}")
            break
    else:
        if after.lines and "dir" not in after.lines[-1] and "ev" not in after.lines[-1]:
            problems.append(f"the last journal line has no dir or ev: {after.lines[-1]}")
    # A torn tail (a line whose write the SIGKILL cut) is legal: it was never a logged line. The reader drops it;
    # `summary.journal_torn_tail` records how many bytes it was.
    return problems


def record_problems(rec: dict, *, incomplete: bool | None = None) -> list[str]:
    """The G4 record assertions: a seat record, its duel, and (incomplete) its reason and last turn."""
    problems = []
    if rec.get("kind") != "seat":
        problems.append(f"kind is {rec.get('kind')!r}, not seat")
    if rec.get("source") != "stream":
        problems.append(f"source is {rec.get('source')!r}, not stream")
    if not isinstance(rec.get("id"), str) or not rec.get("id"):
        problems.append("no id")
    if not isinstance(rec.get("journal"), dict):
        problems.append("no journal link")
    if not rec.get("table"):
        problems.append("the record has no decision table (it does not open)")
    end = rec.get("end") or {}
    result = rec.get("result") or {}
    if incomplete is True:
        if end.get("kind") != "incomplete":
            problems.append(f"end.kind is {end.get('kind')!r}, not incomplete")
        if result.get("winner") is not None or end.get("winner") is not None:
            problems.append(f"an incomplete duel invented a winner: {result.get('winner')!r}")
        inc = rec.get("incomplete") or {}
        if not inc.get("reason"):
            problems.append("no incomplete.reason")
        if inc.get("last_turn") != result.get("turns") or inc.get("last_turn") != end.get("turn"):
            problems.append(
                f"incomplete.last_turn {inc.get('last_turn')!r} != result.turns {result.get('turns')!r} / end.turn {end.get('turn')!r}"
            )
        if not isinstance(result.get("turns"), int) or result.get("turns") <= 0:
            problems.append(f"incomplete record has no last turn: {result.get('turns')!r}")
    elif incomplete is False:
        if end.get("kind") == "incomplete":
            problems.append("a finished duel derived as incomplete")
        if result.get("winner") not in (0, 1):
            problems.append(f"a finished duel has no winner: {result.get('winner')!r}")
        if end.get("winner") != result.get("winner") or end.get("turn") != result.get("turns"):
            problems.append("end and result disagree on the winner/turn")
    return problems


def peer_game_score(games: list[dict]) -> tuple[int, int, list[str]]:
    wins = draws = 0
    problems = []
    for i, game in enumerate(games, 1):
        seat, winner = game.get("seat"), game.get("winner")
        if seat not in (0, 1) or winner not in (0, 1, 2):
            problems.append(f"peer duel {i} has invalid seat {seat!r} or winner {winner!r}")
        else:
            wins += seat == winner
            draws += winner == 2
    return wins, draws, problems


class Report:
    """Emit one progress line per assertion and an ALERT per failure."""

    def __init__(self, *, gate: str = "G4", password: str = "") -> None:
        self.rows: list[dict] = []
        self.gate = gate
        self.password = password

    def redact(self, text: str) -> str:
        if self.password:
            for secret in (self.password, self.password.encode().hex(), self.password.encode("utf-16-le").hex()):
                text = text.replace(secret, "<redacted>")
        return text

    def add(self, arm: str, ok: bool, why: str = "", *, gate: str | None = None) -> None:
        gate = gate or self.gate
        why = self.redact(why)
        print(f"PROGRESS {gate} {arm} {'pass' if ok else 'FAIL'}{(' ' + why) if why else ''}", flush=True)
        if not ok:
            print(f"ALERT room_gate: {gate} {arm} failed: {why}", file=sys.stderr, flush=True)
        self.rows.append({"arm": arm, "ok": bool(ok), "why": why})

    def check(self, arm: str, problems: list[str], ok_why: str = "", *, gate: str | None = None) -> None:
        self.add(arm, not problems, "; ".join(problems) if problems else ok_why, gate=gate)

    def app_errors(self, errors: list[str], side_refusal: str) -> None:
        unexpected = [e for e in errors if e and e not in ("it is not your turn to choose", side_refusal)]
        self.check("app-errors", [f"unexpected app error: {e}" for e in unexpected], "no unexpected app errors")

    def failed(self) -> bool:
        return any(not row["ok"] for row in self.rows)


def ydk_sections(text: str) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {"main": [], "extra": [], "side": []}
    cur = "main"
    for raw in text.splitlines():
        line = raw.strip()
        if line in ("#main", "!main"):
            cur = "main"
        elif line in ("#extra", "!extra"):
            cur = "extra"
        elif line in ("!side", "#!side"):
            cur = "side"
        elif line.isdigit() and int(line) > 0:
            out[cur].append(int(line))
    return out


def with_side_deck(text: str) -> tuple[str, int, int]:
    """The gate's app deck: the pool deck plus a one-card side deck, and the swap it will make.

    The side card is a main card the deck plays fewer than three copies of, so the join deck stays legal; the card
    swapped out is a different main card. The multiset and the main/extra counts are unchanged, which is Multirole's
    own side-deck rule (§7.2).
    """
    sec = ydk_sections(text)
    counts = Counter(sec["main"] + sec["extra"] + sec["side"])
    side_card = next((c for c in sec["main"] if counts[c] < 3), None)
    if side_card is None:
        raise SystemExit("room_gate: the app's deck has no main card with room for a side copy")
    removed = next((c for c in reversed(sec["main"]) if c != side_card), None)
    if removed is None:
        raise SystemExit("room_gate: the app's deck has only one distinct main card; no swap to make")
    return text.rstrip("\n") + f"\n!side\n{side_card}\n", side_card, removed


def swapped_deck(original: dict, side_card: int, removed: int) -> dict:
    main = [int(c) for c in original["main"]]
    side = codes_of(original, "side")
    main.remove(removed)
    main.append(side_card)
    side[side.index(side_card)] = removed
    return {"main": main, "extra": codes_of(original, "extra"), "side": side}


def codes_of(deck: dict, key: str) -> list[int]:
    return [int(c) for c in deck.get(key) or []]


class G4Page(Page):
    """A page with the G4 waits: a timeout is an exception here, never a silent loop."""

    async def wait(self, pred, what: str, timeout: float = 60.0) -> dict:
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError(f"{self.tag}: timed out waiting for {what}")
            try:
                f = await self.recv(left)
            except TimeoutError:
                raise TimeoutError(f"{self.tag}: timed out waiting for {what}") from None
            if pred(f):
                return f


async def start_online_server(page: G4Page) -> str:
    """Remove a previous run's gate entry, add 127.0.0.1 (7911/7922), and return the entry's id."""
    await page.send({"t": "online_servers"})
    frame = await page.wait(lambda f: f.get("type") == "online_servers", "the server list")
    for row in frame.get("servers") or []:
        if row.get("custom") and row.get("name") == "G4 Multirole":
            await page.send({"t": "online_server_remove", "id": row["id"]})
            await page.wait(lambda f: f.get("type") == "online_servers", "the list after removing the old entry")
    await page.send(
        {
            "t": "online_server_add",
            "name": "G4 Multirole",
            "kind": "edopro",
            "address": "127.0.0.1",
            "duelport": 7911,
            "roomaddress": "127.0.0.1",
            "roomlistport": 7922,
            "roomlistprotocol": "http",
        }
    )
    frame = await page.wait(lambda f: f.get("type") == "online_servers", "the list after adding the server")
    row = next((s for s in frame.get("servers") or [] if s.get("custom") and s.get("name") == "G4 Multirole"), None)
    if row is None:
        raise SystemExit(f"room_gate: online_server_add did not list the entry: {frame}")
    return row["id"]


async def find_marker_room(page: G4Page, server_id: str, marker: str, timeout: float) -> tuple[dict, dict]:
    """Poll `online_rooms` until the room carrying the notes marker is listed; returns (frame, row)."""
    end = time.time() + timeout
    last_error = None
    while time.time() < end:
        await page.send({"t": "online_rooms", "server": server_id})
        try:
            frame = await page.wait(
                lambda f: f.get("type") == "online_rooms" and f.get("server") == server_id,
                "online_rooms", min(15, end - time.time()),
            )
        except TimeoutError:
            continue
        last_error = frame.get("error")
        if frame.get("error"):
            await asyncio.sleep(0.3)
            continue
        matched = [row for row in frame.get("rooms") or [] if row.get("notes") == marker]
        if len(matched) > 1:
            raise ValueError(f"multiple listed rooms carry notes {marker!r}")
        if matched:
            return frame, matched[0]
        await asyncio.sleep(0.3)
    raise TimeoutError(f"online_rooms never listed notes {marker!r}; last list error: {last_error}")


def raw_listing(url: str = "http://127.0.0.1:7922/api/getrooms") -> dict | None:
    """Fetch the raw fields the app's normalized room row does not carry."""
    import urllib.request

    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(request, timeout=3) as resp:
            limit = 3 * 1024 * 1024
            raw = resp.read(limit + 1)
            if len(raw) > limit:
                return None
            body = json.loads(raw)
            rooms = body.get("rooms") if isinstance(body, dict) else None
            if isinstance(rooms, list) and all(isinstance(row, dict) for row in rooms):
                return body
            return None
    except (OSError, ValueError):
        return None


def raw_room(listing: dict | None, marker: str) -> dict | None:
    for room in (listing or {}).get("rooms") or []:
        if room.get("roomnotes") == marker:
            return room
    return None


async def find_raw_marker_room(marker: str) -> dict | None:
    for _ in range(20):
        room = raw_room(raw_listing(), marker)
        if room is not None:
            return room
        await asyncio.sleep(0.25)
    return None


def live_server(name: str) -> dict:
    servers = json.loads((ROOT / "config/app/online_servers.json").read_text())["servers"]
    return next(row for row in servers if row["name"] == name and row["kind"] == "edopro" and not row["custom"])


def live_list_url(server: dict) -> str:
    return f"{server['roomlistprotocol']}://{server['roomaddress']}:{server['roomlistport']}/api/getrooms"


async def check_live_cleanup(server: dict, marker: str, room_id: int | None, report: Report) -> None:
    """Allow the public list to settle after the host exits, then require a successful marker-free fetch."""
    await asyncio.sleep(3)
    end = time.monotonic() + 10
    while True:
        listing = raw_listing(live_list_url(server))
        room = raw_room(listing, marker)
        if room is not None:
            room_id = room.get("roomid", room_id)
        elif listing is not None:
            report.add("cleanup", True, f"marker {marker} gone from the room list")
            return
        if time.monotonic() >= end:
            problem = "room is still listed" if room else "could not verify removal (room list fetch failed)"
            report.add("cleanup", False, f"{problem}, room id={room_id}, marker={marker}")
            return
        await asyncio.sleep(0.5)


async def leave_main_room(page: G4Page) -> None:
    await page.send({"t": "room_leave"})
    await page.wait(lambda f: f.get("t") == "lobby", "leave", 15)


async def probe_live_deck(page: G4Page, ydk: str, host_info, protocol) -> tuple[dict, dict | None]:
    """Exercise the app's join-time banlist check against an offline STOC_JOIN_GAME."""
    upload = None
    wire_closed = asyncio.Event()
    connected = False

    async def handle(reader, writer):
        nonlocal upload, connected
        connected = True
        try:
            while True:
                size = struct.unpack("<H", await reader.readexactly(2))[0]
                frame = await reader.readexactly(size)
                if frame[0] == protocol.CTOS_JOIN_GAME:
                    writer.write(protocol.pack_frame(protocol.STOC_JOIN_GAME, host_info.pack()))
                    await writer.drain()
                elif frame[0] == protocol.CTOS_UPDATE_DECK:
                    main_extra, side = decode_update_deck(frame[1:])
                    upload = {"main_extra": main_extra, "side": side}
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            wire_closed.set()

    async with await asyncio.start_server(handle, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        try:
            await page.send({"t": "room_join", "address": f"127.0.0.1:{port}#1", "deck": {"ydk": ydk}, "name": "Kai"})
            frame = await page.wait(
                lambda f: f.get("t") == "error" or (
                    f.get("t") == "room" and (f.get("error") or (f.get("rules") or {}).get("lflist") == LIVE_LIST_HASH)
                ),
                "the loopback deck verdict",
                15,
            )
        finally:
            await leave_main_room(page)
            if connected:
                await asyncio.wait_for(wire_closed.wait(), 5)
    return frame, upload


def live_deck_problems(deck: dict, limits: dict[int, int]) -> list[str]:
    """Check the TCG scope and alias copy counts that the app's raw-passcode banlist check omits."""
    import sqlite3
    from contextlib import closing

    problems = []
    counts = Counter(deck["main"] + deck["extra"] + deck["side"])
    aliases = {}
    path = ROOT / "third_party/BabelCDB/cards.cdb"
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        for code in counts:
            row = db.execute("SELECT ot, alias FROM datas WHERE id = ?", (code,)).fetchone()
            if row is None or row[0] not in (2, 3):
                problems.append(f"card {code} is outside the TCG card pool")
            else:
                aliases[code] = row[1] or code
    canonical = Counter()
    for code, alias in aliases.items():
        canonical[alias] += counts[code]
    for code, alias in aliases.items():
        limit = limits.get(code, limits.get(alias, 3))
        if canonical[alias] > min(3, limit):
            problems.append(f"card {code} has {canonical[alias]} copies including aliases, limit {limit}")
    if len(deck["side"]) > 15:
        problems.append(f"side deck has {len(deck['side'])} cards, limit 15")
    return problems


async def preflight_live_decks(args, run: Path, report: Report, decks: tuple[str, str]) -> bool:
    import websockets

    # The launcher uses uv --no-project. Load the in-tree wire codec without installing the app.
    sys.path.insert(0, str(ROOT / "src"))
    from decklight.edopro import protocol

    list_text = LIVE_LIST_FILE.read_text()
    if lflist_hash(list_text) != LIVE_LIST_HASH:
        raise ValueError(f"vendored {LIVE_LIST_NAME} hash does not match {LIVE_LIST_HASH}")
    limits = {int(parts[0]): int(parts[1]) for line in list_text.splitlines()
              if (parts := line.split()) and parts[0].isdigit()}
    host_info = protocol.HostInfo(
        lflist=LIVE_LIST_HASH, rule=LIVE_RULE, best_of=3, duel_flag_low=0x2E800, duel_flag_high=1,
    )
    server, port, token = start_server(args.rust_bin, run, "preflight")
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
            page = G4Page("preflight", ws, lambda _: None)
            await page.recv()
            # Confirm the running binary actually loaded the vendored list before trusting accepted uploads.
            frame, upload = await probe_live_deck(page, deck_text("blackwing"), host_info, protocol)
            error = frame.get("error") or frame
            if (error.get("msg") != "online.why.banlist_illegal"
                    or (error.get("args") or {}).get("list") != LIVE_LIST_NAME or upload is not None):
                report.add("deck-legality", False, f"loopback did not refuse blackwing on {LIVE_LIST_NAME}: {error}")
                return False
            report.add("deck-legality-control", True, f"blackwing refused on {LIVE_LIST_NAME}, no deck upload")
            for seat, name, ydk in zip(("app", "peer"), args.pair.split(":"), decks, strict=True):
                deck = ydk_sections(ydk)
                frame, upload = await probe_live_deck(page, ydk, host_info, protocol)
                problems = payload_problems(upload or {}, deck, f"{seat} {name}") + live_deck_problems(deck, limits)
                if frame.get("error") or frame.get("t") == "error":
                    problems.append(str(frame.get("error") or frame.get("text")))
                report.check(f"deck-legality-{seat}", problems,
                             f"{name} accepted on {LIVE_LIST_NAME} ({LIVE_LIST_HASH}), "
                             f"{len(deck['main'])}/{len(deck['extra'])}/{len(deck['side'])}")
                if problems:
                    return False
    finally:
        _stop(server)
    return True


def banlist_refusal_problems(error: dict, journal: Journal | None, name: str, expected_hash: int) -> list[str]:
    problems = []
    if (error.get("msg") != "online.why.banlist_illegal"
            or (error.get("args") or {}).get("list") != name
            or name not in (error.get("text") or "")):
        problems.append(f"expected a local refusal naming {name!r}, got {error}")
    if journal is None or journal.abrupt or journal_events(journal, "journal_capped"):
        return problems + ["the app left no complete wire journal"]
    if len(journal_frames(journal, "out", CTOS_JOIN_GAME)) != 1:
        problems.append("expected one CTOS_JOIN_GAME from the app")
    acknowledgements = journal_frames(journal, "in", STOC_JOIN_GAME)
    # HostInfo starts with its little-endian lflist hash.
    if (len(acknowledgements) != 1
            or bytes.fromhex(acknowledgements[0]["hex"])[:4] != struct.pack("<I", expected_hash)):
        problems.append(f"expected one STOC_JOIN_GAME acknowledging lflist {expected_hash}")
    if journal_frames(journal, "out", CTOS_UPDATE_DECK):
        problems.append("the app sent CTOS_UPDATE_DECK")
    if journal_frames(journal, "in", STOC_ERROR_MSG):
        problems.append("Multirole sent STOC_ERROR_MSG before the app disconnected")
    return problems


async def g2_room(args, out_dir: Path, page: G4Page, server_id: str, requested: int, expected: int, *,
                  refusal_list: str | None, report: Report, arm: str) -> dict:
    """Create a password-locked room, read both listings, and optionally try a known-illegal deck."""
    _fresh_side(out_dir)
    marker = f"g2-{secrets.token_hex(6)}"
    password = f"g2pw-{secrets.token_hex(6)}"
    with (out_dir / "client.log").open("wb") as log:
        peer = subprocess.Popen(
            peer_create_cmd(args, "blue-eyes", out_dir, password, marker,
                            extra=["--agent", "random"], best_of=1, lflist=requested),
            cwd=ROOT, stdout=log, stderr=log,
        )
        try:
            _, row = await find_marker_room(page, server_id, marker, args.list_timeout)
            raw = await find_raw_marker_room(marker) or {}
            echoed = raw.get("banlist_hash")
            problems = []
            if type(echoed) is not int or echoed != expected or raw.get("roomid") != row.get("id"):
                problems.append(f"Multirole listed hash {echoed!r} for {marker}, expected {expected}")
            if expected == 0 and (row.get("banlist") is not None or (row.get("join") or {}).get("kind") != "joinable"):
                problems.append(f"the app did not list the rewritten room as joinable with no banlist: {row}")
            report.check(arm, problems, f"requested {requested}, echoed {echoed}", gate="G2")
            summary = {"requested": requested, "echoed": echoed, "room": row}
            if refusal_list is not None:
                if problems:
                    report.add("banlist-refusal", False, "the known-list room failed parity", gate="G2")
                    return summary
                browser_list = row.get("banlist")
                await page.send({
                    "t": "room_join",
                    "address": f"127.0.0.1:7911#{row['id']}",
                    "password": password,
                    "deck": {"ydk": deck_text("blackwing")},
                    "name": "Kai",
                })
                frame = await page.wait(
                    lambda f: f.get("t") == "error" or (f.get("t") == "room" and f.get("error")),
                    "the local lflist refusal", 15,
                )
                await page.send({"t": "room_leave"})
                await page.wait(lambda f: f.get("t") == "room" and f.get("state") == "closed", "leave", 15)
                path = only_journal(out_dir.parent / "records_a")
                journal = read_journal(path) if path is not None else None
                error = frame if frame.get("t") == "error" else frame["error"]
                problems = banlist_refusal_problems(error, journal, refusal_list, expected)
                if browser_list != {"known": True, "name": refusal_list}:
                    problems.append(f"the browser did not recognize {refusal_list!r}: {browser_list}")
                report.check("banlist-refusal", problems, f"{refusal_list} refused before deck upload", gate="G2")
                summary["refusal"] = {"error": error, "journal": str(path) if path is not None else None}
            return summary
        finally:
            _stop(peer)


async def arm_banlists(args, run: Path, report: Report) -> dict:
    """Use the Rust parser's hashes as create requests and Multirole's listing as the oracle."""
    import websockets

    tool = args.rust_bin.parent / "examples/lflist_gate"
    lists = []
    for path in sorted((ROOT / "config/app/lflists").glob("*.conf")):
        output = subprocess.check_output([str(tool.resolve()), str(path)], cwd=ROOT, text=True, timeout=10)
        for index, (name, hash_) in enumerate(json.loads(output), 1):
            if not 0 < hash_ <= 0xFFFFFFFF:
                raise ValueError(f"{path.name}: {name} has invalid room hash {hash_}")
            lists.append((path.name, index, name, hash_))
    if not lists or not any(file == "0TCG.lflist.conf" and index == 1 for file, index, _, _ in lists):
        raise ValueError("the vendored lflists must include the 0TCG refusal fixture")
    known_hashes = {hash_ for _, _, _, hash_ in lists}
    unknown_hash = 0xFFFFFFFF
    while unknown_hash in known_hashes:
        unknown_hash -= 1

    out_dir = run / "g2"
    _fresh_side(out_dir)
    server, port, token = start_server(args.rust_bin, out_dir, "a")
    sink = Sink(out_dir)
    summary = {}
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
            page = G4Page("G2", ws, sink)
            await page.recv()
            server_id = await start_online_server(page)
            cases = [
                (f"banlist-hash-{file}-{index}", hash_, hash_,
                 name if file == "0TCG.lflist.conf" and index == 1 else None)
                for file, index, name, hash_ in lists
            ] + [("banlist-unknown", unknown_hash, 0, None)]
            for arm, requested, expected, refusal_list in cases:
                try:
                    summary[arm] = await g2_room(args, out_dir / arm, page, server_id, requested, expected,
                                                 refusal_list=refusal_list, report=report, arm=arm)
                except (SystemExit, Exception) as e:  # match the G4 arm failure handling
                    failed_arm = "banlist-refusal" if refusal_list and any(row["arm"] == arm for row in report.rows) else arm
                    report.add(failed_arm, False, str(e), gate="G2")
                    summary[arm] = {"error": str(e)}
    finally:
        sink.close()
        _stop(server)
    return summary


async def drive_match(
    page: G4Page,
    args,
    *,
    swap: tuple[int, int] | None = None,
    illegal: dict | None = None,
    stop_at_siding: int | None = None,
    stop_at_turn: int | None = None,
    deadline: float = 600.0,
) -> dict:
    """Answer asks and prompts, do the siding steps, and return when the match ends or a stop point is reached."""
    info: dict = {
        "duels": 0,
        "siding_steps": 0,
        "sends": [],
        "ended": None,
        "duel2_view": None,
        "duel2_deck_counts": None,
        "early_result_frames": [],
        "errors": [],
        "stopped_at_siding": None,
        "stopped_at_turn": None,
        "side_refusal": None,
    }
    rng = SplitMix(args.seed ^ 0x6A4B)
    answered: set[int] = set()
    first_choice_turn = None
    end = time.time() + deadline
    while True:
        left = end - time.time()
        if left <= 0:
            raise SystemExit(f"room_gate: the match did not end in {deadline:.0f} s (duels {info['duels']})")
        try:
            f = await page.recv(min(60.0, left))
        except TimeoutError:
            continue
        t = f.get("t")
        if t == "error":
            info["errors"].append(f.get("text", ""))
            continue
        if t == "room":
            match = f.get("match") or {}
            if isinstance(match.get("duel"), int):
                info["duels"] = max(info["duels"], match["duel"])
            # Every `STOC_SELECT_HAND` is a fresh throw (a tie re-asks), so the ask is answered whenever it shows
            # in a room frame; the app ignores a throw that arrives after the step moved on.
            if f.get("ask") == "rps":
                await page.send({"t": "room_rps", "hand": 1 + rng.next() % 3})
            elif f.get("ask") == "first":
                await page.send({"t": "room_first", "first": bool(rng.next() % 2)})
            if f.get("state") == "siding" and f.get("siding"):
                step = int((f.get("siding") or {}).get("after") or 0)
                if step not in answered:
                    answered.add(step)
                    info["siding_steps"] = max(info["siding_steps"], step + 1)
                    if stop_at_siding is not None and step == stop_at_siding:
                        info["stopped_at_siding"] = f
                        return info
                    original = f["siding"].get("original") or {}
                    if illegal is not None and step == 0 and not info["side_refusal"]:
                        await page.send({"t": "room_side", **illegal})
                        try:
                            info["side_refusal"] = await page.wait(
                                lambda x: x.get("t") == "error", "the side-deck refusal", 30
                            )
                        except TimeoutError:
                            info["side_refusal"] = None  # the arm reports it; the match still goes on
                    if swap is not None and step == 0:
                        deck = swapped_deck(original, *swap)
                    else:
                        deck = {
                            "main": codes_of(f["siding"].get("deck") or {}, "main"),
                            "extra": codes_of(f["siding"].get("deck") or {}, "extra"),
                            "side": codes_of(f["siding"].get("deck") or {}, "side"),
                        }
                    info["sends"].append(deck)
                    await page.send({"t": "room_side", **deck})
            elif f.get("state") == "ended":
                info["ended"] = f
                return info
            continue
        if t != "state":
            continue
        match = f.get("match") or {}
        if isinstance(match.get("duel"), int):
            info["duels"] = max(info["duels"], match["duel"])
        view = f.get("view") or {}
        turn = view.get("turn")
        # A later turn confirms the server consumed the branching choice, including any
        # multi-step prompt. Forced responses alone do not populate a seat decision table.
        if (stop_at_turn is not None and isinstance(turn, int) and turn >= stop_at_turn
                and first_choice_turn is not None and turn > first_choice_turn
                and match.get("phase") == "duel"):
            info["stopped_at_turn"] = view
            return info
        if f.get("result") is not None:
            if match.get("phase") != "match_over":
                info["early_result_frames"].append({"match": match, "result": f.get("result")})
            else:
                info["last_result"] = f.get("result")
        elif f.get("prompt") is not None and f.get("thinking") is None:
            prompt_id = f["prompt"].get("id")
            key = (match.get("duel"), prompt_id)
            options = f["prompt"].get("options") or []
            if options and key != info.get("last_prompt"):
                info["last_prompt"] = key
                await page.send({"t": "choose", "prompt": prompt_id, "index": rng.next() % len(options)})
                if first_choice_turn is None and len(options) > 1:
                    first_choice_turn = view.get("turn")
        # Multirole sends MSG_START, then its private extra-deck query, then processes turn 1
        # (Dueling.cpp:173-233). MSG_START alone can reach the UI before the query.
        if match.get("duel") == 2 and info["duel2_view"] is None and isinstance(turn, int) and turn >= 1:
            info["duel2_view"] = view
            you = view.get("you") or {}
            info["duel2_deck_counts"] = {
                "deck": you.get("deck"),
                "hand": len(you.get("hand") or []),
                "extra": you.get("extra_count"),
            }


async def arm_main(args, run: Path, report: Report, summary: dict, *,
                   live: dict | None = None, fault: bool = False) -> None:
    """The shared G4/G4b match, siding and journal assertions."""
    import websockets

    out_dir = run / "main"
    records = out_dir / "records_a"
    peer = None
    server = None
    clog = None
    sink = None
    deck_a, deck_b = args.pair.split(":")
    deck_a_text, side_card, removed = with_side_deck(deck_text(deck_a))
    password = report.password if live else f"g4pw-{secrets.token_hex(6)}"
    marker = f"dl-g4b-{time.time_ns()}" if live else f"g4-marker-{secrets.token_hex(6)}"
    room_id = None
    full_snapshot = None
    try:
        summary.update({"marker": marker, "side_card": side_card, "removed": removed})
        if live and not await preflight_live_decks(args, run / "preflight", report, (deck_a_text, deck_text(deck_b))):
            return
        env = None
        if fault:
            out_dir.mkdir(parents=True)
            alternate = out_dir / "rederived-mismatch.gz"
            alternate.write_bytes(gzip.compress(b"deliberate re-derived record mismatch", mtime=0))
            env = {
                "LD_PRELOAD": os.environ["STORAGE_GATE_FAULT"],
                "STORAGE_GATE_REDERIVED_GZIP": str(alternate),
            }
        server, port, token = start_server(args.rust_bin, out_dir, "a", env=env)
        clog = (out_dir / "client.log").open("wb")
        sink = Sink(out_dir, marker=marker if live else None, redact=report.redact)
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
            page = G4Page("A", ws, sink)
            await page.recv()
            if live:
                server_id = live["id"]
                address = f"{live['address']}:{live['duelport']}"
                await page.send({"t": "online_servers"})
                frame = await page.wait(lambda f: f.get("type") == "online_servers", "the shipped server list", 15)
                if frame.get("error") or not any(
                    all(row.get(k) == live[k] for k in ("id", "kind", "address", "duelport", "custom"))
                    for row in frame.get("servers") or []
                ):
                    raise ValueError(f"the app did not return the shipped {live['name']} entry")
            else:
                server_id = await start_online_server(page)
                address = "127.0.0.1:7911"
            peer = subprocess.Popen(
                peer_create_cmd(
                    args, deck_b, out_dir, password, marker, extra=[], endpoint=live,
                    timeout=args.match_timeout + 60 if args.slim_gate_only_full_snapshot else 300,
                ),
                cwd=str(ROOT),
                stdout=clog,
                stderr=clog,
            )
            listing, row = await find_marker_room(page, server_id, marker, args.list_timeout)
            room_id = row.get("id")
            summary["room"] = row
            problems = []
            if row.get("best_of") != args.best_of:
                problems.append(f"best_of is {row.get('best_of')!r}")
            if row.get("needpass") is not True:
                problems.append("needpass is not true")
            if len(row.get("players") or []) != 1:
                problems.append(f"the room lists {len(row.get('players') or [])} players, not 1")
            if row.get("state") != "waiting":
                problems.append(f"istart is {row.get('state')!r}, not waiting")
            if live:
                raw = raw_room(raw_listing(live_list_url(live)), marker)
                if type(room_id) is not int or room_id <= 0 or (raw or {}).get("roomid") != room_id:
                    problems.append("the public listings do not agree on the marked room id")
                if row.get("players") != ["Ren"]:
                    problems.append("the marked room does not list Ren as the only player")
                if row.get("banlist") != {"known": True, "name": LIVE_LIST_NAME}:
                    problems.append(f"the app did not recognize {LIVE_LIST_NAME}")
                if (raw or {}).get("rule") != LIVE_RULE or (raw or {}).get("no_check") is not False:
                    problems.append("the marked room does not enforce the TCG card pool and deck checks")
            else:
                raw = await find_raw_marker_room(marker)
            listing_hash = (raw or {}).get("banlist_hash")
            summary["lflist"] = {"hash": args.lflist, "edopro_hash": getattr(args, "lflist_edopro_hash", None),
                                 "room_listing_hash": listing_hash}
            if raw is None:
                problems.append("the raw listing does not carry the marker room")
            elif listing_hash != args.lflist:
                problems.append(f"the room's banlist_hash is {listing_hash!r}, the gate's lflist hashes to {args.lflist}")
            report.check("list", problems, f"room {row.get('id')} found by marker, {len(listing.get('rooms') or [])} room(s)")
            if live and problems:
                return
            page.errors.clear()
            try:
                await page.send({
                    "t": "room_join", "address": f"{address}#{room_id}", "password": password,
                    "deck": {"ydk": deck_a_text}, "name": "Kai",
                })
                ready = await page.wait(
                    lambda f: (f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 2)
                    or (live and (f.get("t") == "error" or (f.get("t") == "room" and f.get("error")))),
                    "two seats",
                    60,
                )
                if live and (ready.get("t") == "error" or ready.get("error")):
                    raise RuntimeError(f"app join failed: {ready.get('error') or ready.get('text')}")
                if args.slim_gate_only_full_snapshot:
                    journal = only_journal(records)
                    if journal is None:
                        raise RuntimeError("no full journal to snapshot before play")
                    snapshot_dir = out_dir / "full-snapshot"
                    snapshot_dir.mkdir()
                    full_snapshot = snapshot_dir / journal.name
                    # The writer closes this inode. The production publisher renames a
                    # different inode over the live path, leaving this closed copy intact.
                    os.link(journal, full_snapshot)
                    summary["full_snapshot"] = str(full_snapshot)
                await page.send({"t": "room_ready", "ready": True})
                info = await drive_match(
                    page, args, swap=(side_card, removed),
                    illegal=None if live else _illegal_deck(deck_a_text), deadline=args.match_timeout,
                )
                # The game-over box can follow the score's room frame.
                if info.get("last_result") is None:
                    try:
                        final = await page.wait(
                            lambda f: f.get("t") == "state" and f.get("result") is not None, "the game-over frame", 30
                        )
                        info["last_result"] = final.get("result")
                    except TimeoutError:
                        info["last_result"] = None
            finally:
                if live:
                    try:
                        await leave_main_room(page)
                    except Exception as exc:
                        report.add("app-leave", False, str(exc))
                else:
                    await page.send({"t": "room_leave"})
                    try:
                        await page.wait(lambda f: f.get("t") == "lobby" or f.get("state") == "closed", "leave", 15)
                    except TimeoutError:
                        pass
                    await page.send({"t": "online_server_remove", "id": server_id})
            if live:
                info["errors"] = page.errors

        summary["duels"] = info["duels"]
        summary["siding_steps"] = info["siding_steps"]
        summary["sends"] = info["sends"]
        summary["duel2_deck_counts"] = info["duel2_deck_counts"]
        summary["ended_match"] = (info["ended"] or {}).get("match")
        summary["side_refusal"] = (info["side_refusal"] or {}).get("text")
        summary["errors"] = info["errors"]
        summary["last_result"] = info.get("last_result")

        # ---- the app's match journal
        journal_path = only_journal(records)
        summary["journal"] = str(journal_path) if journal_path else None
        if journal_path is None:
            report.add("journal", False, f"no journal under {records / 'journals'}")
            return
        if fault:
            summary["retained_full"] = await check_slim_failure(
                out_dir / "server_a.log", full_snapshot, journal_path, info["duels"], port, token,
            )
            report.add("storage-rederivation-failure", True, str(summary["retained_full"]), gate="G3")
        elif full_snapshot is not None:
            try:
                summary["slimming"] = await check_slim_publication(
                    out_dir / "server_a.log", full_snapshot, journal_path, info["duels"],
                )
                session = journal_path.name.removesuffix(".journal.jsonl.gz")
                opened = await storage_request(port, token, "storage_journal", {"id": session})
                details = opened.get("result") or {}
                if not details.get("slim") or not details.get("settled") or not all(
                    duel["available"] for duel in details.get("duels", ())
                ) or len(details.get("duels", ())) != info["duels"]:
                    raise ValueError(f"the published journal did not open with all original links: {opened}")
                report.add("storage-slim", True, str(summary["slimming"]), gate="G3")
            except (OSError, ValueError, TimeoutError) as error:
                report.add("storage-slim", False, str(error), gate="G3")
        j = read_journal(full_snapshot or journal_path)
        if live:
            disconnect = live_disconnect_problems(j, summary["last_result"])
            summary["opponent_disconnected"] = bool(disconnect)
            if disconnect:
                report.check("opponent-disconnect", disconnect)
            sent_leave = bool(journal_frames(j, "out", CTOS_LEAVE_GAME))
            report.add("app-leave", sent_leave,
                       "CTOS_LEAVE_GAME in app journal" if sent_leave else "no CTOS_LEAVE_GAME in app journal")

        peer_rc = peer.wait(timeout=min(60, args.match_timeout) if live else args.match_timeout)
        summary["peer_rc"] = peer_rc

        # One CHANGE_SIDE per gap, and both players' uploads accepted by Multirole.
        gaps = max(0, info["duels"] - 1)
        report.check("journal-side-change", change_side_problems(j, gaps), f"{gaps} gap(s), one CHANGE_SIDE each")
        summary["change_side"] = len(journal_frames(j, "in", STOC_CHANGE_SIDE))

        sends = journal_deck_sends(j)
        packet_log = read_packet_log(out_dir / "client_packets.jsonl.gz")
        peer_decks = peer_deck_sends(packet_log)
        peer_sends = peer_decks[1:]
        problems = side_ack_problems(j)
        if len(sends) != len(info["sends"]):
            problems.append(f"the journal has {len(sends)} side-deck sends, the gate made {len(info['sends'])}")
        if not peer_decks or peer_decks[0]["main_extra"] is None:
            problems.append("the peer log has no decodable lobby deck upload")
        else:
            original = {"main": peer_decks[0]["main_extra"], "extra": [], "side": peer_decks[0]["side"]}
            for i, sent in enumerate(peer_sends, 1):
                problems += payload_problems(sent, original, f"peer send {i}")
        if len(peer_sends) != gaps:
            problems.append(f"the peer sent {len(peer_sends)} side decks for {gaps} gaps")
        if len(info["sends"]) != gaps:
            problems.append(f"the gate submitted {len(info['sends'])} side decks for {gaps} gaps")
        for i, want in enumerate(info["sends"]):
            if i < len(sends):
                problems += payload_problems(sends[i], want, f"journal send {i}")
        report.check("journal-update-deck", problems, f"{gaps} accepted guest upload(s) and {gaps} peer upload(s)")
        summary["journal_updates"] = len(sends)
        summary["peer_updates"] = len(peer_sends)

        # the swap is the deck in force at duel 2, and duel 2's view starts from it (plan §7.3, E10)
        starts = duel_starts(j)
        problems = []
        if len(starts) < 2:
            problems.append(f"the journal has {len(starts)} duel segment(s), no duel 2")
        else:
            head_deck = j.head.get("decks", [{}])[0]
            want = swapped_deck(
                {"main": head_deck.get("main"), "extra": head_deck.get("extra"), "side": head_deck.get("side")},
                side_card,
                removed,
            )
            in_force = deck_in_force(j, starts[1])
            if Counter(codes_of(in_force, "main") + codes_of(in_force, "extra")) != Counter(want["main"] + want["extra"]) or Counter(
                codes_of(in_force, "side")
            ) != Counter(want["side"]):
                problems.append(f"the deck in force at duel 2 is v{in_force.get('v')}, not the gate's swap")
            counts = info["duel2_deck_counts"] or {}
            if counts.get("deck") is None:
                problems.append("no duel-2 state frame")
            else:
                total = counts["deck"] + counts["hand"]
                if total != len(want["main"]):
                    problems.append(
                        f"duel 2 starts with {total} main-deck cards visible, the swapped deck has {len(want['main'])}"
                    )
                if counts.get("extra") != len(want["extra"]):
                    problems.append(f"duel 2's extra count is {counts.get('extra')!r}, the swapped deck has {len(want['extra'])}")
        report.check("journal-deck-version", problems, "the deck in force at duel 2 is the swap; duel 2 starts from it")

        # no game-over frame between duels; the final score after the deciding duel; no REMATCH
        ended = info["ended"] or {}
        match = ended.get("match") or {}
        you, opponent = match.get("you"), match.get("opponent")
        report.check("journal-match-end", match_end_problems(j, info),
                     f"{you}-{opponent} after {info['duels']} duel(s), no rematch")

        side_refusal = (info["side_refusal"] or {}).get("text") or ""
        if not live:
            problems = []
            if not side_refusal:
                problems.append("the illegal side deck was not refused")
            elif "not sent" not in side_refusal or "main must stay" not in side_refusal:
                problems.append(f"the refusal does not name the rule: {side_refusal!r}")
            if info["sends"]:
                after = len(sends)
                if after != len(info["sends"]):
                    problems.append(f"the journal has {after} side-deck sends, {len(info['sends'])} legal ones were made")
            report.check("side-error", problems, "the illegal deck was not sent; the room stayed in siding")

        report.app_errors(info["errors"], side_refusal)

        # both sides' results agree, and the peer exits 0 only when its duel count is the score's
        problems = []
        rec = newest_client_record(out_dir)
        summary["client_record"] = rec
        if rec is None:
            problems.append("edopro-join wrote no record")
        else:
            games = rec.get("games") or []
            peer_wins, draws, game_problems = peer_game_score(games)
            problems += game_problems
            if len(games) != info["duels"]:
                problems.append(f"the peer recorded {len(games)} duel(s), the app started {info['duels']}")
            if not (isinstance(you, int) and isinstance(opponent, int)) or len(games) != you + opponent + draws:
                problems.append(
                    f"the peer's {len(games)} game(s) ({draws} draw) do not match the app's score {you}-{opponent}"
                )
            if peer_wins != opponent:
                problems.append(f"the peer won {peer_wins} duel(s), the app counts the opponent at {opponent}")
            expect = "you" if (you or 0) > (opponent or 0) else "opponent" if (opponent or 0) > (you or 0) else None
            result = summary.get("last_result") or {}
            if result.get("winner") != expect:
                problems.append(f"the app's final result is {result!r}, the score implies {expect!r}")
        if args.expect_duels:
            if peer_rc != 0:
                problems.append(f"edopro-join exited {peer_rc} with --expect-duels {args.expect_duels}")
        elif peer_rc != 0:
            problems.append(f"edopro-join exited {peer_rc}")
        summary["client_alerts"] = (rec or {}).get("alerts") or []
        report.check("results", problems, f"peer rc 0, {len((rec or {}).get('games') or [])} game(s), score agrees")

        # the journal never carries the password
        report.check("password", password_problems(j, password), "no password string or hex in the journal")

        # the live records for every duel
        problems = []
        recs = await _wait_records(records, info["duels"], 60.0)
        summary["records"] = [p.name for p in recs]
        if len(recs) != info["duels"]:
            problems.append(f"{len(recs)} derived record(s) for {info['duels']} duel(s)")
        for path in recs:
            problems += [f"{path.name}: {p}" for p in record_problems(read_record(path), incomplete=False)]
        report.check("records", problems, f"{len(recs)} complete seat record(s)")
    finally:
        try:
            if peer is not None and peer.poll() is None:
                peer.kill()
                peer.wait(timeout=10)
        finally:
            try:
                if live and peer is not None:
                    await check_live_cleanup(live, marker, room_id, report)
            finally:
                if sink is not None:
                    sink.close()
                if clog is not None:
                    clog.close()
                if server is not None:
                    _stop(server)


def _illegal_deck(deck_a_text: str) -> dict:
    """A side deck the app must refuse before it reaches the server: the main count changed (one card dropped)."""
    sec = ydk_sections(deck_a_text)
    return {"main": sec["main"][:-1], "extra": sec["extra"], "side": sec["side"]}


async def _wait_records(records: Path, expected: int, timeout: float) -> list[Path]:
    """Poll for the derived records (the live path writes them as each duel's segment closes)."""
    end = time.time() + timeout
    while time.time() < end:
        found = sorted(records.glob("*.match.json.gz"))
        if len(found) >= expected:
            return found
        await asyncio.sleep(0.3)
    return sorted(records.glob("*.match.json.gz"))


class Sink:
    """One run's `frames.jsonl.gz`: every message the gate sent and every frame the app sent back."""

    def __init__(self, run: Path, *, marker: str | None = None, redact=None) -> None:
        run.mkdir(parents=True, exist_ok=True)
        self.path = run / "frames.jsonl.gz"
        self.out = gzip.open(self.path, "wt")
        self.n = 0
        self.marker = marker
        self.redact = redact

    def __call__(self, rec: dict) -> None:
        frame = rec.get("frame") or {}
        if self.marker and frame.get("type") == "online_rooms":
            rooms = [row for row in frame.get("rooms") or [] if row.get("notes") == self.marker]
            rec = {**rec, "frame": {**frame, "rooms": rooms}}
        line = json.dumps(rec, separators=(",", ":"))
        self.out.write((self.redact(line) if self.redact else line) + "\n")
        self.n += 1

    def close(self) -> None:
        self.out.close()


def only_journal(records: Path) -> Path | None:
    paths = sorted((records / "journals").glob("*.journal.jsonl.gz"))
    return paths[-1] if paths else None


async def check_slim_failure(log: Path, full: Path, journal: Path, duels: int, port: int, token: str) -> dict:
    session = journal.name.removesuffix(".journal.jsonl.gz")
    retention = journal.with_name(f"{session}.retention")
    deadline = time.monotonic() + 120
    while not retention.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"no retained-full reason for {session}; see {log}")
        await asyncio.sleep(0.25)
    messages = log.read_text(errors="replace")
    if retention.read_text() != "verification_failed" or not re.search(
        rf"match log {re.escape(session)} verification failed: record re-derivation failed for duel 0: byte mismatch",
        messages,
    ):
        raise ValueError(f"the live room did not reach the re-derivation mismatch; see {log}")
    if not full.samefile(journal) or read_journal(journal).abrupt:
        raise ValueError(f"the verifier did not retain the original closed journal: {journal}")
    opened = await storage_request(port, token, "storage_journal", {"id": session})
    details = opened.get("result") or {}
    links = details.get("duels") or []
    if (details.get("slim") is not False or not details.get("settled")
            or details.get("retention", {}).get("msg") != "server.storage.verify_failed"
            or len(links) != duels or not duels or not all(row["available"] for row in links)):
        raise ValueError(f"the retained full journal or its saved records did not open: {opened}")
    return {"full_bytes": journal.stat().st_size, "available_duels": len(links), "failed_duel": 0}


async def check_slim_publication(log: Path, full: Path, slim: Path, duels: int) -> dict:
    """Require the production verifier's re-derivation, exact expansion and publication."""
    session = full.name.removesuffix(".journal.jsonl.gz")
    published = re.compile(rf"^PROGRESS storage slim {re.escape(session)}: (\d+) -> (\d+) bytes$", re.M)
    end = time.monotonic() + 120
    while time.monotonic() < end:
        messages = log.read_text(errors="replace")
        event = published.search(messages)
        if event:
            break
        retention = slim.with_name(f"{session}.retention")
        if retention.is_file():
            raise ValueError(f"the journal was retained as full ({retention.read_text()}); see {log}")
        await asyncio.sleep(0.25)
    else:
        raise TimeoutError(f"no positive slimming event for {session}; see {log}")
    full_bytes, slim_bytes = map(int, event.groups())
    compared = re.findall(r"^PROGRESS G0 duel (\d+) equal:", messages, re.M)
    if (
        not duels or [int(duel) for duel in compared] != list(range(duels))
        or full_bytes != full.stat().st_size or slim_bytes != slim.stat().st_size
        or not 0 < slim_bytes < full_bytes or full.samefile(slim)
    ):
        raise ValueError(f"inconsistent slimming result for {session}: {event[0]}, compared duels {compared}")
    if read_journal(full).abrupt:
        raise ValueError(f"full snapshot has no complete gzip/footer: {full}")
    return {"full_bytes": full_bytes, "slim_bytes": slim_bytes, "compared_duels": duels}


def read_record(path: Path) -> dict:
    text, _ = gunzip_prefix(Path(path).read_bytes())
    return json.loads(text)


def newest_client_record(run: Path) -> dict | None:
    paths = sorted((run / "client").glob("*.json"))
    return json.loads(paths[-1].read_text()) if paths else None


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def _fresh_side(run: Path) -> None:
    shutil.rmtree(run, ignore_errors=True)
    run.mkdir(parents=True, exist_ok=True)


async def trigger_rebuild(page: G4Page, records: Path, expected: int, timeout: float = 120.0) -> list[Path]:
    """Startup reconciliation through the Games list (§8.3): the list is read, the killed session is derived."""
    await page.send({"t": "ask_data", "what": "list", "key": "g4", "args": {"filter": "all"}})
    await page.wait(lambda f: f.get("t") == "ask_data" and f.get("key") == "g4", "the games list", timeout)
    end = time.time() + timeout
    while time.time() < end:
        found = sorted(records.glob("*.match.json.gz"))
        if len(found) >= expected:
            return found
        await asyncio.sleep(0.3)
    return sorted(records.glob("*.match.json.gz"))


async def storage_request(port: int, token: str, command: str, args: dict) -> dict:
    import websockets

    async with websockets.connect(f"ws://127.0.0.1:{port}/ws?storage=1&t={token}", max_size=None) as ws:
        await ws.send(json.dumps({"t": command, "req": 1, "args": args}))
        answer = json.loads(await asyncio.wait_for(ws.recv(), 30))
    if answer.get("req") != 1 or answer.get("t") != command:
        raise ValueError(f"unexpected reply to {command}: {answer}")
    return answer


def recovery_marker(journal: Path) -> Path:
    return journal.with_name(journal.name.removesuffix(".journal.jsonl.gz") + ".settled")


async def recover_twice(args, out: Path, records: Path, journal: Path, expected: int) -> tuple[dict[str, bytes], dict]:
    """Check startup recovery and the next restart using the same records root."""
    def files():
        return {p.name.removesuffix(".match.json.gz"): p.read_bytes() for p in records.glob("*.match.json.gz")}

    marker = recovery_marker(journal)
    if marker.exists():
        raise ValueError(f"the recovery arm must begin unsettled: {marker}")
    full = journal.read_bytes()
    before = files()
    first = {}
    first_marker = None
    new_ids = []
    for restart in (1, 2):
        server, port, token = start_server(args.rust_bin, out, f"recover{restart}", records=records)
        try:
            usage = await storage_request(port, token, "storage_usage", {})
            if usage.get("error") or "result" not in usage:
                raise ValueError(f"startup storage usage failed: {usage}")
            current = files()
            marker_bytes = marker.read_bytes()
            settled = json.loads(marker_bytes)
            if (settled["reason"] != "recovered" or sorted(settled["ids"]) != sorted(current)
                    or len(current) != expected or usage["result"]["games"]["count"] != expected):
                raise ValueError(f"restart {restart}: {len(current)} records, expected {expected}; marker {settled}")
            notices = [sorted(n["ids"]) for n in usage["result"]["notices"] if n.get("msg") == "server.storage.recovered"]
            created = sorted(set(current) - set(before)) if restart == 1 else []
            if notices != ([created] if created else []):
                raise ValueError(f"restart {restart}: recovery notices {notices}, expected IDs {created}")
            if journal.read_bytes() != full:
                raise ValueError(f"restart {restart} replaced the retained full journal")
            if restart == 1:
                if any(current.get(id) != contents for id, contents in before.items()):
                    raise ValueError("the first restart rewrote a pre-existing record")
                first = current
                first_marker = marker_bytes
                new_ids = created
            elif current != first or marker_bytes != first_marker:
                raise ValueError("the second restart changed the saved records or recovered marker")
        finally:
            _stop(server)
    return first, {"first_count": expected, "first_new_ids": new_ids, "second_new_count": 0, "full_bytes": len(full)}


async def arm_version(args, run: Path, report: Report) -> dict:
    """Force a client-version mismatch: the peer prints all four components and Multirole closes the connection.

    `edopro-join --create` packs `HostInfo::default()`, so a wrong `--client-version` cannot reach the CREATE path;
    the mismatch is on the JOIN (the reference server compares the whole 4-byte tuple there too). A good host opens
    a room; a second client joins it announcing 41.0.10.0, gets `VERERROR2{41.0.11.0}`, prints all four components
    and the server closes that connection. The room and the server stay up.
    """
    out_dir = run / "version"
    _fresh_side(out_dir)
    marker = f"g4-ver-{secrets.token_hex(6)}"
    password = f"g4pw-{secrets.token_hex(4)}"
    summary: dict = {"marker": marker}
    host = joiner = None
    hlog = jlog = None
    try:
        hlog = (out_dir / "host.log").open("wb")
        host = subprocess.Popen(
            peer_create_cmd(args, args.pair.split(":")[1], out_dir, password, marker, extra=[], timeout=60,
                            best_of=1, lflist=0),
            cwd=str(ROOT),
            stdout=hlog,
            stderr=hlog,
        )
        room = None
        end = time.time() + args.list_timeout
        while time.time() < end and room is None:
            room = raw_room(raw_listing(), marker)
            if room is None:
                await asyncio.sleep(0.3)
        if room is None:
            report.add("version", False, "the host's room never appeared in the list")
            return summary
        summary["roomid"] = room.get("roomid")
        deck_path = ROOT / "decks/pool" / f"{args.pair.split(':')[1]}.ydk"
        jlog = (out_dir / "joiner.log").open("wb")
        joiner = subprocess.Popen(
            [
                "taskset", "-c", "0-3", str(args.rust_bin.parent / "edopro-join"),
                "--deck", str(deck_path), "--agent", "stream", "--agent-seed", str(args.seed),
                "--record-dir", str(out_dir / "joiner"), "--timeout", "30",
                "--host", "127.0.0.1", "--port", "7911", "--roomid", str(room.get("roomid")),
                "--password", password, "--name", "VersionProbe", "--client-version", "41.0.10.0",
            ],
            cwd=str(ROOT),
            stdout=jlog,
            stderr=jlog,
        )
        rc = joiner.wait(timeout=90)
        jlog.close()
        text = (out_dir / "joiner.log").read_text(errors="replace")
        summary.update({"rc": rc, "log": text[-2000:]})
        problems = []
        if rc == 0:
            problems.append("the mismatched client exited 0; Multirole accepted the wrong version")
        if "version error" not in text:
            problems.append("no version error in the joiner's log")
        if "41.0.11.0" not in text:
            problems.append("the four components the server wants (41.0.11.0) are not printed")
        again = raw_room(raw_listing(), marker)
        if again is None:
            problems.append("the host's room is gone after the version error")
        elif len(again.get("users") or []) != 1:
            problems.append(f"the mismatched client is in the room: {again.get('users')}")
        report.check("version", problems, f"rc {rc}, 41.0.11.0 printed, the room and the server survive")
    finally:
        for proc, log in ((joiner, jlog), (host, hlog)):
            if log is not None and not log.closed:
                log.close()
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    return summary


async def arm_kill(args, run: Path, report: Report, mode: str) -> dict:
    """Drop a peer mid-duel, or kill the app mid-duel/between duels and recover on startup."""
    import websockets

    out_dir = run / f"kill-{mode}"
    _fresh_side(out_dir)
    records = out_dir / "records_a"
    marker = f"g4-kill-{mode}-{secrets.token_hex(5)}"
    password = f"g4pw-{secrets.token_hex(5)}"
    summary: dict = {"marker": marker, "mode": mode}
    server = peer = clog = sink = sink2 = None
    before = after = None
    try:
        deck_a_text, _, _ = with_side_deck(deck_text(args.pair.split(":")[0]))
        server, port, token = start_server(args.rust_bin, out_dir, "a")
        clog = (out_dir / "client.log").open("wb")
        peer = subprocess.Popen(
            peer_create_cmd(args, args.pair.split(":")[1], out_dir, password, marker, extra=[], timeout=120),
            cwd=str(ROOT),
            stdout=clog,
            stderr=clog,
        )
        sink = Sink(out_dir)
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
            page = G4Page("A", ws, sink)
            await page.recv()
            server_id = await start_online_server(page)
            _, row = await find_marker_room(page, server_id, marker, args.list_timeout)
            await page.send(
                {
                    "t": "room_join",
                    "address": f"127.0.0.1:7911#{row['id']}",
                    "password": password,
                    "deck": {"ydk": deck_a_text},
                    "name": "Kai",
                }
            )
            await page.wait(
                lambda f: f.get("t") == "room" and f.get("state") == "waiting" and seats_taken(f) == 2, "two seats", 60
            )
            page.errors.clear()
            await page.send({"t": "room_ready", "ready": True})
            if mode in ("mid", "disconnect"):
                info = await drive_match(page, args, stop_at_turn=2, deadline=args.match_timeout)
                if not info.get("stopped_at_turn"):
                    raise RuntimeError("the match ended before the gate could kill it after a recorded choice")
            else:
                info = await drive_match(page, args, stop_at_siding=0, deadline=args.match_timeout)
                if not info.get("stopped_at_siding"):
                    raise RuntimeError("the match ended before the first siding gap")
            journal_path = only_journal(records)
            if journal_path is None:
                raise RuntimeError(f"no journal after the {mode} match")
            summary["journal"] = str(journal_path)
            if mode == "disconnect":
                _stop(peer)
                peer = None
                frame = await page.wait(
                    lambda f: (f.get("result") or {}).get("reason") == "disconnect", "the peer disconnect", 45,
                )
                sidecar = journal_path.with_name(journal_path.name.removesuffix(".journal.jsonl.gz") + ".retention")
                end = time.monotonic() + 45
                while not sidecar.is_file() and time.monotonic() < end:
                    await asyncio.sleep(0.25)
                if not sidecar.is_file():
                    raise ValueError("the disconnect did not leave a positive full-retention reason")
                full = read_journal(journal_path)
                if full.abrupt or not live_disconnect_problems(full, frame["result"]):
                    raise ValueError("the retained full journal is missing the complete disconnect trace")
                summary["retention"] = sidecar.read_text()
                summary["full_bytes"] = journal_path.stat().st_size
                report.add("storage-disconnect", True, str(summary["retention"]), gate="G3")
                return summary
            before = read_journal(journal_path) if mode == "mid" else None
            # Kill with the socket still open, so the room cannot handle a graceful leave first.
            server.kill()
            server.wait(timeout=20)
            server = None
        sink.close()
        _stop(peer)
        peer = None

        if mode == "mid":
            after = read_journal(journal_path)
            report.check("journal-kill-tail", kill_tail_problems(before, after), "every flushed line survives; no footer")
            summary["journal_lines_before"] = len(before.lines)
            summary["journal_lines_after"] = len(after.lines)
            summary["journal_torn_tail"] = len(after.torn)

        if args.slim_gate_only_full_snapshot:
            _files, summary["recovery"] = await recover_twice(args, out_dir, records, journal_path, 1)
            report.add(f"storage-kill-{mode}", True, str(summary["recovery"]), gate="G3")

        # The restart derives the killed session's duels before the Games list reads the index (§8.3).
        restarted, port2, token2 = start_server(args.rust_bin, out_dir, "restart", records=records)
        server = restarted
        expected = 1
        sink2 = Sink(out_dir / "restart")
        async with websockets.connect(f"ws://127.0.0.1:{port2}/ws?t={token2}", max_size=None) as ws:
            page2 = G4Page("R", ws, sink2)
            await page2.recv()
            found = await trigger_rebuild(page2, records, expected)
        sink2.close()
        summary["rebuilt"] = [p.name for p in found]
        if mode == "mid":
            problems = [] if len(found) == 1 else [f"{len(found)} record(s) rebuilt, expected 1"]
            for path in found[:1]:
                rec = read_record(path)
                summary["record"] = {"id": rec.get("id"), "end": rec.get("end"), "incomplete": rec.get("incomplete")}
                problems += [f"{path.name}: {p}" for p in record_problems(rec, incomplete=True)]
            report.check("journal-kill-incomplete", problems, "one incomplete record with its reason and last turn")
        else:
            recs = [read_record(p) for p in found]
            problems = []
            if len(recs) != 1:
                problems.append(f"{len(recs)} record(s) after a kill between duels, expected 1 (duel 1 only)")
            if recs:
                summary["record"] = {"id": recs[0].get("id"), "end": recs[0].get("end")}
                problems += [f"{recs[0].get('id')}: {p}" for p in record_problems(recs[0], incomplete=False)]
                if (recs[0].get("journal") or {}).get("duel") != 0:
                    problems.append("the record is not duel 0")
                if any((r.get("journal") or {}).get("duel") == 1 for r in recs):
                    problems.append("a duel-2 record exists after a kill before duel 2 started")
            report.check("journal-kill-between", problems, "duel 1 is complete and opens; no duel 2 record")
    finally:
        for s in (sink, sink2):
            if s is not None:
                s.close()
        if clog is not None and not clog.closed:
            clog.close()
        if peer is not None:
            _stop(peer)
        if server is not None:
            _stop(server)
    return summary


async def arm_rebuild(args, run: Path, main: dict, report: Report) -> dict:
    """The same journal, derived twice in two fresh records roots: byte-identical (§8.3)."""
    import websockets

    summary: dict = {}
    source = "full_snapshot" if args.slim_gate_only_full_snapshot else "journal"
    journal = Path(main[source]) if main.get(source) else None
    if journal is None or not journal.is_file():
        report.add("journal-rebuild", False, "the main match left no journal to rebuild")
        return summary
    expected = main.get("duels")
    if not expected:
        report.add("journal-rebuild", False, "the main journal has no duel to rebuild")
        return summary
    written: list[dict[str, bytes]] = []
    for k in (1, 2):
        out_dir = run / f"rebuild{k}"
        _fresh_side(out_dir)
        records = out_dir / "records"
        (records / "journals").mkdir(parents=True)
        copy = Path(shutil.copy(journal, records / "journals" / journal.name))
        if args.slim_gate_only_full_snapshot:
            files, recovery = await recover_twice(args, out_dir, records, copy, expected)
            summary[f"recovery{k}"] = recovery
            summary[f"run{k}"] = sorted(files)
            written.append(files)
            continue
        server, port, token = start_server(args.rust_bin, out_dir, "r", records=records)
        try:
            rebuild_sink = Sink(out_dir)
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws?t={token}", max_size=None) as ws:
                page = G4Page(f"R{k}", ws, rebuild_sink)
                await page.recv()
                found = await trigger_rebuild(page, records, expected)
            rebuild_sink.close()
        finally:
            _stop(server)
        files = {p.name: p.read_bytes() for p in found}
        summary[f"run{k}"] = sorted(files)
        written.append(files)
    problems = []
    if len(written[0]) != expected or len(written[1]) != expected:
        problems.append(f"the rebuilds wrote {len(written[0])} and {len(written[1])} record(s), expected {expected}")
    if set(written[0]) != set(written[1]):
        problems.append(f"the two rebuilds wrote different files: {sorted(written[0])} vs {sorted(written[1])}")
    for name in written[0]:
        if name in written[1] and written[0][name] != written[1][name]:
            problems.append(f"{name} differs between the two rebuilds")
    if args.slim_gate_only_full_snapshot:
        originals = run / "main/records_a"
        for id_, compressed in written[0].items():
            original = originals / f"{id_}.match.json.gz"
            if not original.is_file() or gzip.decompress(compressed) != gzip.decompress(original.read_bytes()):
                problems.append(f"{id_} differs from the saved original")
    report.check("journal-rebuild", problems, f"{expected} record(s), byte-identical across two rebuilds")
    return summary


async def gate_multirole_bo3(args) -> tuple[dict, Report]:
    """The G2 banlist arms and the G4 match, error and journal arms."""
    run = Path(args.out).resolve()
    run.mkdir(parents=True, exist_ok=True)
    report = Report()
    summary: dict = {"pair": args.pair, "seed": args.seed, "vs": args.vs, "best_of": args.best_of,
                    "lflist": args.lflist, "lflist_edopro": getattr(args, "lflist_edopro_hash", None)}
    main_summary: dict = {}
    summary["main"] = main_summary
    t0 = time.time()
    try:
        summary["g2"] = await arm_banlists(args, run, report)
    except (SystemExit, Exception) as e:  # noqa: BLE001
        report.add("banlists", False, str(e), gate="G2")
        summary["g2"] = {"error": str(e)}
    try:
        await arm_main(args, run, report, main_summary)
    except (SystemExit, Exception) as e:  # noqa: BLE001 - an arm's failure is a FAIL line, not a crash
        report.add("main", False, str(e))
        main_summary["error"] = str(e)
    try:
        summary["version"] = await arm_version(args, run, report)
    except (SystemExit, Exception) as e:  # noqa: BLE001
        report.add("version", False, str(e))
        summary["version"] = {"error": str(e)}
    modes = ("mid", "between", "disconnect") if args.slim_gate_only_full_snapshot else ("mid", "between")
    for mode in modes:
        try:
            summary[f"kill-{mode}"] = await arm_kill(args, run, report, mode)
        except (SystemExit, Exception) as e:  # noqa: BLE001
            report.add(f"journal-kill-{mode}", False, str(e))
            summary[f"kill-{mode}"] = {"error": str(e)}
    try:
        summary["rebuild"] = await arm_rebuild(args, run, main_summary, report)
    except (SystemExit, Exception) as e:  # noqa: BLE001
        report.add("journal-rebuild", False, str(e))
        summary["rebuild"] = {"error": str(e)}
    if args.slim_gate_only_full_snapshot:
        failed_verification = {}
        summary["failed_verification"] = failed_verification
        fault_report = Report(gate="G3")
        try:
            await arm_main(args, run / "verification-fault", fault_report, failed_verification, fault=True)
        except (SystemExit, Exception) as error:  # noqa: BLE001
            fault_report.add("storage-rederivation-failure", False, str(error))
        failed_verification["arms"] = fault_report.rows
        retained = failed_verification.get("retained_full")
        report.add("storage-rederivation-failure", bool(retained) and not fault_report.failed(),
                   str(retained or fault_report.rows), gate="G3")
    summary["arms"] = report.rows
    summary["ok"] = not report.failed()
    summary["wall_s"] = round(time.time() - t0, 1)
    (run / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary, report


async def gate_live(args) -> tuple[dict, Report]:
    run = Path(args.out).resolve()
    run.mkdir(parents=True, exist_ok=False)
    report = Report(gate="G4b", password=secrets.token_hex(9))
    summary = {"vs": "live", "server": args.server, "best_of": args.best_of,
               "pair": args.pair, "seed": args.seed, "lflist": args.lflist, "main": {}}
    t0 = time.monotonic()
    try:
        await arm_main(args, run, report, summary["main"], live=live_server(args.server))
    except asyncio.CancelledError:
        report.add("main", False, "interrupted")
        raise
    except (SystemExit, Exception) as exc:  # An arm's failure still needs a summary for the launcher.
        report.add("main", False, str(exc))
        summary["main"]["error"] = report.redact(str(exc))
    finally:
        summary.update(arms=report.rows, ok=bool(report.rows) and not report.failed(),
                       wall_s=round(time.monotonic() - t0, 1))
        (run / "summary.json").write_text(report.redact(json.dumps(summary, indent=1)) + "\n")
    return summary, report


def peer_create_cmd(
    args,
    deck: str,
    run: Path,
    password: str,
    marker: str,
    *,
    extra: list[str],
    timeout: float = 300,
    best_of: int | None = None,
    lflist: int | None = None,
    endpoint: dict | None = None,
) -> list[str]:
    """`edopro-join --create` for G4: Bo3, the gate's lflist hash, a unique notes marker and a password."""
    best_of = args.best_of if best_of is None else best_of
    lflist = args.lflist if lflist is None else lflist
    deck_path = Path(deck) if Path(deck).is_file() else ROOT / "decks/pool" / f"{deck}.ydk"
    cmd = [
        "taskset", "-c", "0-3", str(args.rust_bin.parent / "edopro-join"),
        "--deck", str(deck_path), "--agent", "stream", "--agent-seed", str(args.seed ^ 0x5BD1),
        "--record-dir", str(run / "client"), "--timeout", str(timeout),
        "--packet-log", str(run / "client_packets.jsonl.gz"),
        "--host", endpoint["address"] if endpoint else "127.0.0.1",
        "--port", str(endpoint["duelport"]) if endpoint else "7911", "--create", "--name", "Ren",
        "--best-of", str(best_of), "--lflist", str(lflist),
        "--password", password, "--room-notes", marker,
    ]
    if endpoint:
        cmd += ["--rule", str(LIVE_RULE)]
    if args.expect_duels:
        cmd += ["--expect-duels", str(args.expect_duels)]
    return cmd + list(extra)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-bin", type=Path, default=ROOT / "rust/target/release/decklight-serve")
    ap.add_argument("--pair", help=f"deck pair A:B (live default {LIVE_PAIR}, otherwise blackwing:burning-abyss)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duels", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vs", choices=("app", "edopro-join", "multirole", "live"), default="app")
    ap.add_argument("--server", choices=(LIVE_SERVER,), default=LIVE_SERVER, help="public server for --vs live")
    ap.add_argument("--best-of", type=int, default=1, help="match length (G4b uses --vs live --best-of 3)")
    ap.add_argument(
        "--lflist-file",
        type=Path,
        default=ROOT / "data/cache/multirole/repos/banlists/nolimit.lflist.conf",
        help="the lflist in Multirole's banlist folder; --lflist becomes the hash Multirole registers for it",
    )
    ap.add_argument("--lflist", type=lambda s: int(s, 0), default=None, help="the lflist hash (overrides --lflist-file)")
    ap.add_argument(
        "--expect-duels",
        type=int,
        default=0,
        help="the peer's fixed --expect-duels; 0 derives it from the final score (a Bo3 ends 2-0 or 2-1)",
    )
    ap.add_argument("--list-timeout", type=float, default=90.0, help="seconds to find the created room in the list")
    ap.add_argument("--match-timeout", type=float, default=600.0, help="seconds for the whole match")
    ap.add_argument("--slim-gate-only-full-snapshot", action="store_true",
                    help="preserve the full journal before publication and exercise storage recovery")
    args = ap.parse_args(argv)
    if args.slim_gate_only_full_snapshot:
        if args.vs != "multirole" or args.best_of != 3:
            ap.error("--slim-gate-only-full-snapshot requires --vs multirole --best-of 3")
        if Path(args.out).exists():
            ap.error("--slim-gate-only-full-snapshot requires a fresh --out directory")
    args.pair = args.pair or (LIVE_PAIR if args.vs == "live" else "blackwing:burning-abyss")
    if args.vs == "live":
        if args.best_of != 3 or args.lflist not in (None, LIVE_LIST_HASH):
            ap.error(f"--vs live requires --best-of 3 and the {LIVE_LIST_NAME} hash ({LIVE_LIST_HASH})")
        run = Path(args.out).resolve()
        if not run.is_relative_to(ROOT / "runs") or run.exists():
            ap.error("--vs live requires a fresh --out directory under runs/")
        args.lflist = LIVE_LIST_HASH
        summary, _ = asyncio.run(gate_live(args))
        print(json.dumps({k: summary[k] for k in ("ok", "wall_s")}), file=sys.stderr)
        return 0 if summary["ok"] else 1
    if args.vs == "multirole" and args.best_of > 1:
        if args.lflist is None:
            if not args.lflist_file.is_file():
                ap.error(f"{args.lflist_file} does not exist; pass --lflist <hash> or --lflist-file <path>")
            text = args.lflist_file.read_text()
            args.lflist_edopro_hash = lflist_hash(text)
            args.lflist = multirole_lflist_hash(text)
        s, report = asyncio.run(gate_multirole_bo3(args))
        print(json.dumps({"pair": s["pair"], "seed": s["seed"], "ok": s["ok"], "arms": len(s["arms"]),
                          "failed": sum(1 for r in s["arms"] if not r["ok"]), "wall_s": s["wall_s"]}), file=sys.stderr)
        return 0 if not report.failed() else 1
    if args.lflist is None and args.vs == "multirole":
        args.lflist = 0
    s = asyncio.run(gate(args) if args.vs == "app" else gate_vs_client(args))
    print(json.dumps({k: s[k] for k in ("pair", "seed", "frames", "wall_s")}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
