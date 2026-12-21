#!/usr/bin/env python3
"""G3 live gate for Create room (`docs/plans/2026-12-13-create-room.md` rev 2: R10 is binding, G3 is the gate).

    create_room_live.py --rust-bin rust/target/release/decklight-serve [--server "EU Central · Casual"]

Two app servers (`decklight-serve`, started with `scripts/app/room_gate.py` `start_server`), each driven over its
own WebSocket: page A creates a password-locked room on a public EDOPro server, page B joins it with the password,
both are seated, the guest readies, the owner starts, the duel begins, and both leave. Every step is named, timed
and printed as `PROGRESS G3 <step> pass`; a failed step exits 1 with the step named:

  1. servers  A's `online_servers` lists `--server` (its shipped entry in `config/app/online_servers.json`).
  2. check    `room_create_check` answers with the banlists (`lists` non-empty) and a non-zero `default_hash`.
  3. create   `room_create` with a fresh random password, notes `dl-create-<epoch>` and name `dl-gate`; the owner
              frame carries the server's `room_id` and `origin:"created"`.
  4. listed   the public list carries the marker with `needpass` true and that id, and A's acknowledged `rules`
              are the requested lflist, `mr5`, `tcg` pool, Bo1.
  5. guard    nobody but `dl-gate` and `dl-guest` is in the room (A's seats or the listing): a stranger aborts at
              once with exit 3.
  6. join     B joins `<address>:<duelport>#<room_id>` with the password and the same deck; both pages see two
              seats; B readies; A's `start_ready` turns true; A starts; both pages see the duel begin (RPS asked
              and answered on both, as room_gate's `play` does).
  7. leave    A sends `room_leave`, then B sends `room_leave`.
  8. gone     the marker and the id leave the public list within 30 s (polled every 2 s).
  9. journal  A's journal head role is `owner` (R2) and no password is in it: `journal_password_problems` is
              `room_gate.password_problems` with the owner's own join form (it sends `CTOS_CREATE_GAME`, redacted,
              never `CTOS_JOIN_GAME`).

`finally` (always, also on exceptions, Ctrl-C and step failures): `room_leave` on both pages if connected, close
both sockets, stop both servers, then poll the listing for the marker for up to 30 s and print
`CLEANUP gone=<bool>`.

The room password is never printed, logged, written to the summary or to the frame sink (`frames.jsonl.gz`): every
sent dict is redacted and every string written is scrubbed. `--dry-run` prints this plan, starts nothing and
connects nowhere.

Exit codes: 0 pass, 1 a named step failed, 2 no binary at `--rust-bin`, 3 a stranger entered the room.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import secrets
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.app import room_gate  # after ROOT is on sys.path: start_server, Page/G4Page, journals

CONFIG = ROOT / "config/app/online_servers.json"
CUSTOM = ROOT / "runs/app/online/servers.json"
DEFAULT_OUT = ROOT / "data/cache/app/claude/create_room_live"
DEFAULT_SERVER = "EU Central · Casual"
OWNER = "dl-gate"
GUEST = "dl-guest"
#: room_gate's live gate plays this pool deck on the newest TCG list (`LIVE_PAIR`); G3 is that same live room.
DEFAULT_DECK = room_gate.LIVE_PAIR.split(":")[0]
#: The sheet's defaults (contract `docs/briefs/cr-contract.md`), with MR5/TCG/Bo1 (G3). `lflist` is set from the
#: `room_create_check` reply's `default_hash`.
RULES = {
    "mode": "mr5",
    "best_of": 1,
    "lflist": 0,
    "pool": "tcg",
    "tcg_rulings": True,
    "no_shuffle": False,
    "no_check_content": False,
    "no_check_size": False,
    "lp": 8000,
    "hand": 5,
    "draw": 1,
    "time_limit": 180,
}
MASK = "<redacted>"
LIST_TIMEOUT = 30.0
LIST_INTERVAL = 2.0
PLAN = [
    ("servers", "find --server in A's online_servers"),
    ("check", "room_create_check: lists non-empty, default_hash non-zero"),
    ("create", "room_create with a random password and notes dl-create-<epoch>"),
    ("listed", "the list carries the marker, needpass and the id; the acknowledged rules are MR5/TCG/Bo1"),
    ("guard", "nobody but dl-gate and dl-guest is in the room"),
    ("join", "B joins with the password; both pages see two seats"),
    ("ready", "B readies; A sees the ready seat"),
    ("start", "A's start_ready is true; A sends room_start"),
    ("duel", "both pages see the duel begin (RPS answered)"),
    ("leave", "A and B send room_leave"),
    ("gone", "the marker and the id leave the public list within 30 s"),
    ("journal", "A's journal head role is owner and holds no password"),
    ("cleanup", "always: leave, close, stop both servers, poll the list 30 s"),
]


# --------------------------------------------------------------------------- redaction (the password never leaves)
def scrub(text: str, secret: str) -> str:
    """`text` with every occurrence of the room password masked."""
    return text.replace(secret, MASK) if secret else text


def redact(value: Any, secret: str) -> Any:
    """A copy of `value` that cannot carry the password: `password` strings masked, every string scrubbed."""
    if isinstance(value, dict):
        return {
            key: (MASK if key == "password" and isinstance(item, str) else redact(item, secret))
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item, secret) for item in value]
    if isinstance(value, str):
        return scrub(value, secret)
    return value


class Sink:
    """One run's `frames.jsonl.gz`: every sent message and every received frame, never the password."""

    def __init__(self, run: Path, secret: str = "") -> None:
        run.mkdir(parents=True, exist_ok=True)
        self.path = run / "frames.jsonl.gz"
        self.out = gzip.open(self.path, "wt")
        self.secret = secret
        self.n = 0

    def __call__(self, record: dict) -> None:
        line = json.dumps(redact(record, self.secret), separators=(",", ":"))
        self.out.write(scrub(line, self.secret) + "\n")
        self.n += 1

    def close(self) -> None:
        self.out.close()


class GatePage(room_gate.G4Page):
    """One app page (`room_gate`'s Page pattern); what it sends is redacted before the frame sink sees it."""

    secret = ""

    async def send(self, message: dict) -> None:
        self.sink({"page": self.tag, "sent": redact(message, self.secret)})
        await self.ws.send(json.dumps(message))


# ---------------------------------------------------------------------------------------- the servers and rooms
def server_key(name: str) -> str:
    """`EU Central · Casual` and `EU Central (Casual)` name the same shipped entry (the web renders `·`)."""
    text = name.strip().lower().replace("·", " ").replace("•", " ")
    text = text.replace("(", " ").replace(")", " ")
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text).split())


def server_entries(root: Path = ROOT) -> list[dict]:
    """The shipped list plus the app's custom store, in the app's own order (`online.rs::list_all`)."""
    out: list[dict] = []
    shipped_path = CONFIG if root == ROOT else root / "config/app/online_servers.json"
    try:
        shipped = json.loads(shipped_path.read_text())
    except (OSError, ValueError):
        shipped = {}
    out.extend(row for row in shipped.get("servers") or [] if isinstance(row, dict))
    custom = CUSTOM if root == ROOT else root / "runs/app/online/servers.json"
    if custom.is_file():
        try:
            body = json.loads(custom.read_text())
        except (OSError, ValueError):
            body = []
        rows = body.get("servers") if isinstance(body, dict) else body
        out.extend(row for row in rows or [] if isinstance(row, dict))
    return out


def server_entry(name: str, root: Path = ROOT) -> dict | None:
    """The server entry `--server` names, by id or by display name."""
    key = server_key(name)
    for entry in server_entries(root):
        if entry.get("id") == name or (entry.get("name") and server_key(str(entry["name"])) == key):
            return entry
    return None


def entry_problems(entry: dict) -> list[str]:
    problems = []
    if entry.get("kind") != "edopro":
        problems.append(f"kind is {entry.get('kind')!r}, not edopro")
    if not str(entry.get("address") or "").strip():
        problems.append("no duel address")
    if not str(entry.get("roomaddress") or "").strip():
        problems.append("no room-list address")
    for key in ("duelport", "roomlistport"):
        port = entry.get(key)
        if not isinstance(port, int) or isinstance(port, bool) or port <= 0:
            problems.append(f"{key} is {port!r}")
    return problems


def list_url(entry: dict) -> str:
    """`{protocol}://{roomaddress}:{port}/api/getrooms` (`online.rs::Server::room_list_url`)."""
    host = str(entry.get("roomaddress") or "").strip()
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{entry.get('roomlistprotocol') or 'http'}://{host}:{entry.get('roomlistport')}/api/getrooms"


def find_server_row(rows: Any, name: str) -> dict | None:
    """The `online_servers` row named by `--server` (an id or either spelling of the display name)."""
    key = server_key(name)
    for row in rows or []:
        if isinstance(row, dict) and (row.get("id") == name or server_key(str(row.get("name") or "")) == key):
            return row
    return None


def fetch_listing(url: str) -> dict | None:
    """The public `/api/getrooms` body, or None when the fetch or its shape failed.

    Mirrors `room_gate.raw_listing` with one difference the cleanup needs: an empty body is Multirole's "no rooms
    yet" (`online.rs::fetch_url`), which is a confirmation that the marker is gone, not an unknown.
    """
    import urllib.request

    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json", "Cache-Control": "no-cache"})
        with urllib.request.urlopen(request, timeout=5) as response:
            raw = response.read(3 * 1024 * 1024 + 1)
    except (OSError, ValueError):
        return None
    if len(raw) > 3 * 1024 * 1024:
        return None
    if not raw.strip():
        return {"rooms": []}
    try:
        body = json.loads(raw)
    except ValueError:
        return None
    rooms = body.get("rooms") if isinstance(body, dict) else None
    if isinstance(rooms, list) and all(isinstance(room, dict) for room in rooms):
        return body
    return None


def marked_room(listing: dict | None, marker: str, room_id: int | None = None) -> dict | None:
    """Our room by its notes marker, or by the id the app was given."""
    rooms = (listing or {}).get("rooms") if isinstance(listing, dict) else None
    for room in rooms or []:
        if not isinstance(room, dict):
            continue
        if room.get("roomnotes") == marker:
            return room
        if room_id is not None and str(room.get("roomid")) == str(room_id):
            return room
    return None


def listing_problems(row: dict | None, room_id: int | None) -> list[str]:
    """Step 4: the listed room is locked and is the room the app created."""
    if row is None:
        return ["the room is not listed"]
    problems = []
    if row.get("needpass") is not True:
        problems.append(f"the listed room is not locked (needpass is {row.get('needpass')!r})")
    if str(row.get("roomid")) != str(room_id):
        problems.append(f"the listed room id is {row.get('roomid')!r}, the app's is {room_id!r}")
    return problems


def rules_problems(acknowledged: dict, requested: dict) -> list[str]:
    """R6/G3: the acknowledged HostInfo carries what the sheet asked for (the fields G3 names)."""
    problems = []
    for key in ("lflist", "mode", "pool", "best_of"):
        if acknowledged.get(key) != requested.get(key):
            problems.append(f"the server acknowledged {key} {acknowledged.get(key)!r}, "
                            f"the request was {requested.get(key)!r}")
    return problems


def user_names(users: Any) -> list[str]:
    """The raw listing's `users[]`, which Multirole sends as `{pos, name}` (plain strings tolerated)."""
    names = []
    for user in users or []:
        name = user.get("name") if isinstance(user, dict) else user
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def seat_names(room_frame: dict | None) -> list[str]:
    names = []
    for seat in (room_frame or {}).get("seats") or []:
        if isinstance(seat, dict) and isinstance(seat.get("name"), str) and seat["name"].strip():
            names.append(seat["name"].strip())
    return names


def strangers(room_frame: dict | None, row: dict | None, allowed: Any) -> list[str]:
    """Every name in our room (A's seats and the listing's users) that is not one of the gate's two pages."""
    allowed = {name for name in allowed}
    seen = set(seat_names(room_frame)) | set(user_names((row or {}).get("users")))
    return sorted(name for name in seen if name not in allowed)


def joined(frame: dict, seats: int) -> bool:
    """The join's outcome: both seats, or a refusal the caller names."""
    if frame.get("t") == "error":
        return True
    if frame.get("t") != "room":
        return False
    if frame.get("error"):
        return True
    return frame.get("state") == "waiting" and room_gate.seats_taken(frame) == seats


def ready_pred(frame: dict) -> bool:
    """The guest's ready (or the fail-loud alternatives: a client error frame or a refused room)."""
    if frame.get("t") == "error":
        return True
    if frame.get("t") != "room":
        return False
    if frame.get("error"):
        return True
    if frame.get("state") != "waiting":
        return False
    return frame.get("start_ready") is True or any(
        isinstance(seat, dict) and not seat.get("you") and seat.get("ready")
        for seat in frame.get("seats") or []
    )


def start_state(frame: dict) -> str:
    seats = [
        {"name": seat.get("name"), "ready": seat.get("ready"), "you": seat.get("you")}
        for seat in (frame or {}).get("seats") or []
        if isinstance(seat, dict)
    ]
    return json.dumps(
        {"state": frame.get("state"), "start_ready": frame.get("start_ready"),
         "starting": frame.get("starting"), "seats": seats}
    )


def describe(frame: dict) -> dict:
    return {"t": frame.get("t"), "state": frame.get("state"), "ask": frame.get("ask"),
            "start_ready": frame.get("start_ready")}


def text_of(value: Any) -> str:
    """The English text of a `{msg, args, text}` Text object, or a compact rendering of anything else."""
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        return json.dumps(value, sort_keys=True, default=str)[:300]
    return "" if value is None else str(value)


# ---------------------------------------------------------------------------------------------- the step ledger
class GateFailed(Exception):
    """A named step's check did not hold (exit 1)."""


class StrangerEntered(Exception):
    """Someone other than the gate's two pages is in the room (exit 3)."""


def fail(why: str) -> None:
    raise GateFailed(why)


class Steps:
    """One `PROGRESS G3 <step> pass` line per pass, one `ALERT` per failure, timings for the summary."""

    def __init__(self, secret: str = "") -> None:
        self.rows: list[dict] = []
        self.current = "start"
        self.started = time.time()
        self.secret = secret

    def begin(self, name: str) -> None:
        self.current = name
        self.started = time.time()

    def ok(self, detail: str = "") -> None:
        self._add(True, detail)

    def fail(self, why: str) -> None:
        if self.rows and self.rows[-1]["step"] == self.current and not self.rows[-1]["ok"]:
            return
        self._add(False, why)

    def _add(self, ok: bool, detail: str) -> None:
        detail = scrub(detail, self.secret)
        self.rows.append({"step": self.current, "ok": ok, "at": round(time.time(), 3),
                          "secs": round(time.time() - self.started, 2), "detail": detail})
        line = f"PROGRESS G3 {self.current} {'pass' if ok else 'FAIL'}"
        print(line + (f" {detail}" if detail else ""), flush=True)
        if not ok:
            print(f"ALERT create_room_live: {self.current} failed: {detail}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------- frame helpers
async def answer(page: GatePage, frame: dict) -> None:
    """Answer the room's own asks, as `room_gate.play` does (`room_rps`, `room_first`)."""
    if frame.get("t") != "room":
        return
    if frame.get("ask") == "rps":
        await page.send({"t": "room_rps", "hand": 1 + secrets.randbelow(3)})
    elif frame.get("ask") == "first":
        await page.send({"t": "room_first", "first": True})


async def wait_frame(page: GatePage, pred, what: str, timeout: float = 60.0, *, guard=None) -> dict:
    """The first frame matching `pred`, with the asks answered and a room frame offered to `guard`."""
    end = time.time() + timeout
    while True:
        left = end - time.time()
        if left <= 0:
            raise TimeoutError(f"{page.tag}: timed out waiting for {what}")
        try:
            frame = await page.recv(left)
        except TimeoutError:
            raise TimeoutError(f"{page.tag}: timed out waiting for {what}") from None
        await answer(page, frame)
        if guard is not None and frame.get("t") == "room":
            guard(frame)
        if pred(frame):
            return frame


async def wait_duel(page: GatePage, guard=None, timeout: float = 120.0) -> dict:
    """Wait for this page's duel to begin: a `state` frame, or the room frame's `state:"dueling"`."""
    end = time.time() + timeout
    while True:
        left = end - time.time()
        if left <= 0:
            raise TimeoutError(
                f"{page.tag}: the duel did not start within {timeout:g} s; errors={page.errors[-3:]}"
            )
        try:
            frame = await page.recv(left)
        except TimeoutError:
            raise TimeoutError(
                f"{page.tag}: the duel did not start within {timeout:g} s; errors={page.errors[-3:]}"
            ) from None
        await answer(page, frame)
        if guard is not None and frame.get("t") == "room":
            guard(frame)
        if frame.get("t") == "state":
            return frame
        if frame.get("t") == "room" and frame.get("state") in ("dueling", "ended"):
            return frame


async def poll_gone(url: str, marker: str, room_id: int | None, timeout: float = LIST_TIMEOUT,
                    interval: float = LIST_INTERVAL) -> tuple[bool, int, str]:
    """Wait until neither the marker nor the id is listed; a failed fetch is never a confirmation."""
    end = time.time() + timeout
    checks = 0
    why = ""
    while True:
        listing = fetch_listing(url)
        checks += 1
        if listing is None:
            why = f"{url} did not return a room list"
        elif marked_room(listing, marker, room_id) is None:
            return True, checks, ""
        left = end - time.time()
        if left <= 0:
            return False, checks, why or f"the marker {marker} / room id {room_id} is still listed"
        await asyncio.sleep(min(interval, left))


async def wait_journal(records: Path, timeout: float = 30.0) -> Path | None:
    end = time.time() + timeout
    while True:
        path = room_gate.only_journal(records)
        if path is not None:
            return path
        if time.time() >= end:
            return None
        await asyncio.sleep(0.3)


JOIN_ARM = (
    "no CTOS_JOIN_GAME in the journal",
    'the CTOS_JOIN_GAME line does not say redacted:["password"]',
)


def journal_password_problems(journal: room_gate.Journal, secret: str) -> list[str]:
    """`room_gate.password_problems`, with the owner's own join packet (R2).

    `password_problems` also names the redacted join packet. An owner sends `CTOS_CREATE_GAME` (the password sits in
    its `u16 pass[20]`, redacted as `["password"]`) and never `CTOS_JOIN_GAME`, so those two findings are satisfied
    by a redacted outbound line. Every byte-level check (the string, its UTF-8 hex and its UTF-16 hex) still applies;
    a journal with no redacted line keeps the findings.
    """
    problems = room_gate.password_problems(journal, secret)
    redacted = [line for line in journal.lines if line.get("dir") == "out" and line.get("redacted") == ["password"]]
    if not redacted:
        return problems
    return [problem for problem in problems if problem not in JOIN_ARM]


def read_journal(path: Path, attempts: int = 5) -> room_gate.Journal:
    """`room_gate.read_journal`, retried while the session is still closing its gzip member."""
    last: ValueError | None = None
    for _ in range(attempts):
        try:
            return room_gate.read_journal(path)
        except ValueError as exc:
            last = exc
            time.sleep(0.25)
    raise ValueError(f"{path.name}: {last}")


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def display_path(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def deck_text(path: Path | None) -> str:
    """The gate's deck: `--deck`'s .ydk, else the deck room_gate's live gate plays."""
    return room_gate.deck_text(str(path) if path is not None else DEFAULT_DECK)


def print_plan(args: argparse.Namespace, entry: dict, deck: str) -> None:
    sections = room_gate.ydk_sections(deck)
    print("PLAN create_room_live --dry-run: nothing starts, nothing connects")
    print(f"  binary  {args.rust_bin}")
    print(f"  server  {entry.get('name')} ({entry.get('id')}) {entry.get('address')}:{entry.get('duelport')}")
    print(f"  listing {list_url(entry)}")
    print(f"  deck    {args.deck or DEFAULT_DECK}: "
          f"{len(sections['main'])}/{len(sections['extra'])}/{len(sections['side'])}")
    print(f"  rules   {json.dumps(dict(RULES), sort_keys=True)} (lflist from room_create_check's default_hash)")
    print("  marker  dl-create-<epoch> (the created room's notes; the password is random, never printed)")
    print(f"  out     {Path(args.out)}")
    print("  steps:")
    for name, what in PLAN:
        print(f"    {name:8} {what}")


# ----------------------------------------------------------------------------------------------------- the gate
async def run_gate(args: argparse.Namespace, entry: dict, deck: str) -> int:
    """Drive both pages through G3; returns the exit code and always writes the summary and `CLEANUP`."""
    import websockets

    run = Path(args.out).resolve()
    run.mkdir(parents=True, exist_ok=True)
    password = secrets.token_urlsafe(9)
    if len(password) > 19:
        raise ValueError(f"secrets.token_urlsafe(9) made {len(password)} characters")
    marker = f"dl-create-{int(time.time())}"
    steps = Steps(password)
    sink = Sink(run, password)
    url = list_url(entry)
    records_a = run / "records_a"
    for records in (records_a, run / "records_b"):
        shutil.rmtree(records, ignore_errors=True)  # only this run's journals count for the journal step
    summary: dict = {
        "server": {"name": entry.get("name"), "id": entry.get("id"),
                   "address": f"{entry.get('address')}:{entry.get('duelport')}", "list": url},
        "marker": marker,
        "owner": OWNER,
        "guest": GUEST,
        "requested": dict(RULES),
        "steps": steps.rows,
    }
    procs: list[subprocess.Popen] = []
    pages: dict[str, GatePage] = {}
    held: dict = {"row": None}
    room_id: int | None = None
    exit_code = 0
    done = False
    started = time.time()

    def guard(frame: dict) -> None:
        bad = strangers(frame, held["row"], (OWNER, GUEST))
        if bad:
            raise StrangerEntered(f"unexpected duelist(s) in the room: {', '.join(bad)}")

    try:
        steps.begin("servers")
        proc_a, port_a, token_a = room_gate.start_server(args.rust_bin, run, "a", records=records_a)
        procs.append(proc_a)
        proc_b, port_b, token_b = room_gate.start_server(args.rust_bin, run, "b", records=run / "records_b")
        procs.append(proc_b)
        async with (
            websockets.connect(f"ws://127.0.0.1:{port_a}/ws?t={token_a}", max_size=None) as wa,
            websockets.connect(f"ws://127.0.0.1:{port_b}/ws?t={token_b}", max_size=None) as wb,
        ):
            A, B = GatePage("A", wa, sink), GatePage("B", wb, sink)
            A.secret = B.secret = password
            pages.update({"A": A, "B": B})
            await A.recv()  # the lobby frame
            await B.recv()
            try:
                # 1. the server named by --server is in A's own list
                await A.send({"t": "online_servers"})
                frame = await wait_frame(A, lambda f: f.get("type") == "online_servers", "the online server list", 15)
                if frame.get("error"):
                    fail(f"the app could not list its servers: {text_of(frame['error'])}")
                row_a = find_server_row(frame.get("servers"), args.server)
                if row_a is None:
                    listed = [row.get("name") for row in frame.get("servers") or [] if isinstance(row, dict)]
                    fail(f"the app does not list {args.server!r}: {listed}")
                if row_a.get("kind") != "edopro":
                    fail(f"{row_a.get('name')!r} is a {row_a.get('kind')!r} server, not an EDOPro one")
                if row_a.get("id") != entry.get("id"):
                    fail(f"the app lists {row_a.get('name')!r} as {row_a.get('id')!r}, "
                         f"the config as {entry.get('id')!r}")
                server_id = row_a["id"]
                summary["server"]["app_row"] = {
                    key: row_a.get(key) for key in ("id", "name", "kind", "custom", "address", "duelport")
                }
                steps.ok(f"{row_a.get('name')} ({server_id})")

                # 2. the sheet's check: the banlists and the newest TCG hash
                steps.begin("check")
                await A.send({"t": "room_create_check", "req": 1, "server": server_id, "rules": dict(RULES)})
                check = await wait_frame(
                    A,
                    lambda f: f.get("type") == "room_create_check" and f.get("req") in (1, None),
                    "room_create_check",
                    30,
                )
                lists = [row for row in check.get("lists") or [] if isinstance(row, dict)]
                default_hash = check.get("default_hash")
                if not lists:
                    fail("room_create_check returned no banlists")
                if not isinstance(default_hash, int) or isinstance(default_hash, bool) or default_hash == 0:
                    fail(f"room_create_check returned default_hash {default_hash!r}")
                rules = dict(RULES, lflist=default_hash)
                summary["requested"] = dict(rules)
                list_name = next((row.get("name") for row in lists if row.get("hash") == default_hash), "")
                summary["check"] = {"lists": lists, "default_hash": default_hash,
                                    "errors": check.get("errors") or {}}
                steps.ok(f"{len(lists)} list(s), default {list_name or default_hash} ({default_hash})")

                # 3. create the locked room
                steps.begin("create")
                await A.send({
                    "t": "room_create",
                    "req": 2,
                    "server": server_id,
                    "deck": {"ydk": deck},
                    "name": OWNER,
                    "password": password,
                    "notes": marker,
                    "rules": rules,
                })
                frame = await wait_frame(
                    A,
                    lambda f: f.get("t") == "room" and (f.get("room_id") is not None or f.get("state") == "closed"),
                    "the created room",
                    60,
                    guard=guard,
                )
                if frame.get("state") == "closed" or frame.get("error"):
                    fail(f"the app refused the create: {text_of(frame.get('error')) or frame.get('state')!r}")
                room_id = frame.get("room_id")
                if not isinstance(room_id, int) or isinstance(room_id, bool) or room_id <= 0:
                    fail(f"the owner frame carries room_id {room_id!r}")
                if frame.get("origin") != "created":
                    fail(f"the owner frame's origin is {frame.get('origin')!r}, not 'created'")
                summary["room_id"] = room_id
                summary["locked"] = frame.get("password") is True
                summary["notes"] = frame.get("notes")
                steps.ok(f"room {room_id}, origin created, notes {marker}")

                # 4. the public listing and the acknowledged rules
                steps.begin("listed")
                row = None
                end = time.time() + LIST_TIMEOUT
                while time.time() < end:
                    row = marked_room(fetch_listing(url), marker)
                    if row is not None:
                        break
                    await asyncio.sleep(LIST_INTERVAL)
                held["row"] = row
                if row is None:
                    fail(f"the marker {marker} never appeared in {url} within {LIST_TIMEOUT:g} s")
                problems = listing_problems(row, room_id)

                def acked(frame: dict | None) -> bool:
                    return ((frame or {}).get("rules") or {}).get("lflist") == default_hash

                ack = A.room if acked(A.room) else None
                if ack is None:
                    try:
                        ack = await wait_frame(
                            A,
                            lambda f: f.get("t") == "room" and acked(f),
                            "the acknowledged rules",
                            30,
                            guard=guard,
                        )
                    except TimeoutError:
                        last = A.room or {}
                        fail(f"the app never acknowledged lflist {default_hash}: state={last.get('state')!r}, "
                             f"error={text_of(last.get('error'))}")
                acknowledged = ack.get("rules") or {}
                problems += rules_problems(acknowledged, rules)
                summary["acknowledged"] = acknowledged
                summary["listing"] = row
                if problems:
                    fail("; ".join(problems))
                steps.ok(f"listed as {row.get('roomid')} locked; mr5/tcg/Bo1 on {default_hash}")

                # 5. nobody else is in the room
                steps.begin("guard")
                bad = strangers(A.room, row, (OWNER, GUEST))
                if bad:
                    raise StrangerEntered(f"unexpected duelist(s) in the room: {', '.join(bad)}")
                steps.ok("only dl-gate is in the room")

                # 6. B joins, both are seated, the guest readies, the owner starts, the duel begins
                steps.begin("join")
                address = f"{entry.get('address')}:{entry.get('duelport')}#{room_id}"
                await B.send({"t": "room_join", "address": address, "password": password,
                              "deck": {"ydk": deck}, "name": GUEST})
                fa, fb = await asyncio.gather(
                    wait_frame(A, lambda f: joined(f, 2), "A's two seats", 90, guard=guard),
                    wait_frame(B, lambda f: joined(f, 2), "B's two seats", 90, guard=guard),
                )
                for tag, frame in (("A", fa), ("B", fb)):
                    if frame.get("t") == "error" or frame.get("error"):
                        fail(f"{tag} could not join: {text_of(frame.get('error') or frame.get('text'))}")
                steps.ok(f"both pages see two seats (address {address})")

                steps.begin("ready")
                await B.send({"t": "room_ready", "ready": True})
                ready = await wait_frame(A, ready_pred, "the guest's ready", 90, guard=guard)
                if ready.get("t") == "error" or ready.get("error"):
                    fail(f"B could not ready: {text_of(ready.get('error') or ready.get('text'))}")
                steps.ok("the guest's seat is ready")

                steps.begin("start")
                current = A.room or ready
                if current.get("start_ready") is not True:
                    try:
                        current = await wait_frame(
                            A,
                            lambda f: f.get("t") == "room" and f.get("start_ready") is True,
                            "Start enabled",
                            30,
                            guard=guard,
                        )
                    except TimeoutError:
                        fail(f"Start was not enabled after the guest readied: {start_state(current)}")
                await A.send({"t": "room_start"})
                steps.ok("start_ready was true; room_start sent")

                steps.begin("duel")
                da, db = await asyncio.gather(wait_duel(A, guard), wait_duel(B, guard))
                summary["duel"] = {"a": describe(da), "b": describe(db)}
                steps.ok(f"A {describe(da)}, B {describe(db)}")

                # 7. both leave, and the room leaves the list
                steps.begin("leave")
                await A.send({"t": "room_leave"})
                await B.send({"t": "room_leave"})
                steps.ok("room_leave sent on both pages")

                steps.begin("gone")
                gone, checks, why = await poll_gone(url, marker, room_id)
                summary["gone"] = {"gone": gone, "checks": checks, "why": why}
                if not gone:
                    fail(why)
                steps.ok(f"gone after {checks} list check(s)")

                # 8. A's journal: the owner's own record, without the password
                steps.begin("journal")
                path = await wait_journal(records_a)
                if path is None:
                    fail(f"no journal under {records_a / 'journals'}")
                journal = read_journal(path)
                problems = []
                if journal.head.get("role") != "owner":
                    problems.append(f"the journal head's role is {journal.head.get('role')!r}, not 'owner'")
                problems += journal_password_problems(journal, password)
                redacted = [line.get("proto") for line in journal.lines
                            if line.get("dir") == "out" and line.get("redacted") == ["password"]]
                summary["journal"] = {
                    "path": display_path(path),
                    "session": journal.head.get("session"),
                    "role": journal.head.get("role"),
                    "lines": len(journal.lines),
                    "abrupt": journal.abrupt,
                    "redacted_packets": redacted,
                    "problems": problems,
                }
                if problems:
                    fail("; ".join(problems))
                steps.ok(f"{path.name}: role owner, no password in the journal")
                done = True
            finally:
                for page in (A, B):
                    try:
                        await asyncio.wait_for(page.send({"t": "room_leave"}), 5)
                    except BaseException:  # the socket may already be gone; the servers stop next either way
                        pass
    except StrangerEntered as exc:
        steps.begin("guard")
        steps.fail(str(exc))
        exit_code = 3
        print(f"ALERT create_room_live: stranger entered: {scrub(str(exc), password)}", file=sys.stderr,
              flush=True)
    except GateFailed as exc:
        steps.fail(str(exc))
        exit_code = 1
    except SystemExit as exc:  # room_gate.start_server's own loud exit (a server that did not start)
        steps.fail(str(exc) or "a server did not start")
        exit_code = 1
    except Exception as exc:  # noqa: BLE001 - a gate reports its failure, never a silent crash
        print(scrub(traceback.format_exc(), password), file=sys.stderr, flush=True)
        steps.fail(f"{type(exc).__name__}: {exc}")
        exit_code = 1
    finally:
        if not done:
            if exit_code == 0:
                exit_code = 1
            if not steps.rows or steps.rows[-1]["ok"]:
                steps.fail("the run did not reach its last step (interrupted?)")
        for proc in procs:
            try:
                stop(proc)
            except BaseException:
                pass
        gone, checks, why = await poll_gone(url, marker, room_id)
        if exit_code == 0 and not gone:
            exit_code = 1
            print(f"ALERT create_room_live: cleanup: {why}", file=sys.stderr, flush=True)
        print(f"CLEANUP gone={'true' if gone else 'false'}", flush=True)
        summary.update({
            "room_id": room_id,
            "cleanup": {"gone": gone, "checks": checks, "why": why},
            "errors": {tag: page.errors[-5:] for tag, page in pages.items() if page.errors},
            "frames": sink.n,
            "wall_s": round(time.time() - started, 1),
            "exit": exit_code,
            "ok": exit_code == 0,
        })
        sink.close()
        (run / "summary.json").write_text(scrub(json.dumps(summary, indent=1, default=str), password) + "\n")
    return exit_code


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rust-bin", type=Path, default=ROOT / "rust/target/release/decklight-serve",
                        help="the vast-built decklight-serve")
    parser.add_argument("--deck", type=Path, default=None,
                        help=f"a .ydk path the room is created with (default: {DEFAULT_DECK})")
    parser.add_argument("--server", default=DEFAULT_SERVER,
                        help=f"the public EDOPro server (default: {DEFAULT_SERVER})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="the run directory: summary.json and frames.jsonl.gz")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the plan; start nothing, connect nowhere")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    entry = server_entry(args.server)
    if entry is None:
        print(f"ALERT create_room_live: no server named {args.server!r} in {display_path(CONFIG)}",
              file=sys.stderr)
        return 1
    problems = entry_problems(entry)
    if problems:
        print(f"ALERT create_room_live: {args.server}: {'; '.join(problems)}", file=sys.stderr)
        return 1
    try:
        deck = deck_text(args.deck)
    except OSError as exc:
        print(f"ALERT create_room_live: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print_plan(args, entry, deck)
        return 0
    if not Path(args.rust_bin).is_file():
        print(f"ALERT create_room_live: no binary at {args.rust_bin}", file=sys.stderr)
        return 2
    try:
        return asyncio.run(run_gate(args, entry, deck))
    except KeyboardInterrupt:
        print("ALERT create_room_live: interrupted", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
