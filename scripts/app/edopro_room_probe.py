"""U8 probe: create a password-locked room on an EDOPro server, read it back from the room list, leave.

Offline test: `pytest tests/app/test_edopro_room_probe.py`.

Wire layout is the Rust implementation's, not a re-derivation:
- HostInfo struct, size 68, field offsets and CTOS_CREATE_GAME packing:
  `rust/crates/decklight-edopro/src/protocol.rs:252` (struct), `:315` (pack), `:429` (pack_create_game).
- CTOS_PLAYER_INFO payload (`encode_name`, 20 UTF-16LE units): `protocol.rs:457` and `:190`.
- The create path (PLAYER_INFO then CREATE_GAME, no deck/ready): `rust/crates/decklight-edopro/src/client.rs:518`.
- The `--create` defaults this probe mirrors (rule 3, 8000 LP, TCG/MR5 flags):
  `rust/crates/decklight-tools/src/bin/edopro_join.rs:179` and `rust/ygoenv-sys/src/lib.rs:607` (TCG_FLAGS).
- Server side: Multirole accepts CREATE_GAME with handshake/version checks and echoes STOC_CREATE_GAME then
  STOC_JOIN_GAME / STOC_TYPE_CHANGE (`data/cache/multirole/Multirole/src/Multirole/Endpoint/RoomHosting.cpp:167`,
  `.../Room/State/Waiting.cpp:42`); the listing is `{"rooms": [{...,"roomnotes","users":[{"name"}]}]`
  (`.../Endpoint/LobbyListing.cpp:95`).

Exit codes: 0 created+listed+gone, 2 bad args or a server error message (or a room-list failure), 4 timeout/close.
Messages sent: CTOS_PLAYER_INFO, CTOS_CREATE_GAME, CTOS_LEAVE_GAME only (no deck, no ready, no duel).
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decklight.edopro import protocol as P

EXIT_OK, EXIT_ARGS, EXIT_TIMEOUT = 0, 2, 4

# MR5 + TCG SEGOC flags: the Rust host's TCG_FLAGS (rust/ygoenv-sys/src/lib.rs:607), which `edopro_join --create`
# puts in HostInfo.duel_flag_low/high (edopro_join.rs:185).
TCG_DUEL_FLAGS = 0x2E800 | 0x1_0000_0000

HTTP_TIMEOUT_S = 10.0  # brief: room-list GET timeout
LIST_WAIT_S = 10.0  # how long to wait for the list to show/drop the room
LEAVE_SETTLE_S = 3.0  # brief: wait 3 s after CTOS_LEAVE_GAME before re-fetching

_STOC_NAMES = {v: k for k, v in vars(P).items() if k.startswith("STOC_") and isinstance(v, int)}


def _stoc_name(proto: int) -> str:
    name = _STOC_NAMES.get(proto)
    return name if name is not None else f"proto={proto:#x}"


@dataclass(frozen=True)
class Server:
    host: str
    port: int
    list_url: str


def build_host_info(rule: int, start_lp: int, time_limit: int) -> P.HostInfo:
    """HostInfo for a normal Bo1 MR5 TCG room (the Rust `--create` defaults)."""
    return P.HostInfo(
        rule=rule,
        mode=P.MODE_SINGLE,
        duel_rule=5,  # MR5
        start_lp=start_lp,
        start_hand=5,
        draw_count=1,
        time_limit=time_limit,
        duel_flag_low=TCG_DUEL_FLAGS & 0xFFFFFFFF,
        duel_flag_high=TCG_DUEL_FLAGS >> 32,
    )


def load_server(configs_path: str | Path, name: str | None) -> Server:
    """Read one entry of an EDOPro Distribution configs.json (`servers[]`)."""
    path = Path(configs_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ValueError(f"cannot read {path}: {e}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not JSON: {e}") from None
    servers = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(servers, list) or not servers:
        raise ValueError(f"{path}: no servers[] entries")

    def match(entry: object, want: str | None) -> bool:
        return isinstance(entry, dict) and (want is None or str(entry.get("name", "")) == want)

    entries = [s for s in servers if isinstance(s, dict)]
    if name is None and len(entries) != 1:
        names = ", ".join(repr(str(s.get("name", ""))) for s in entries)
        raise ValueError(f"{path} has {len(entries)} servers ({names}); pass --server NAME")
    chosen = next((s for s in entries if match(s, name)), None)
    if chosen is None and name is not None:
        chosen = next((s for s in entries if str(s.get("name", "")).lower() == name.lower()), None)
    if chosen is None:
        names = ", ".join(repr(str(s.get("name", ""))) for s in entries)
        raise ValueError(f"{path}: no server named {name!r} (have {names})")

    host = str(chosen.get("address") or "").strip()
    if not host:
        raise ValueError(f"{path}: server {chosen.get('name')!r} has no address")
    room = str(chosen.get("roomaddress") or "").strip() or host
    try:
        port = int(str(chosen.get("duelport")))
        list_port = int(str(chosen.get("roomlistport")))
    except (TypeError, ValueError):
        raise ValueError(
            f"{path}: server {chosen.get('name')!r} needs integer duelport and roomlistport"
        ) from None
    scheme = str(chosen.get("roomlistprotocol") or "http").strip().lower()
    return Server(host=host, port=port, list_url=build_list_url(scheme, room, list_port))


def build_list_url(scheme: str, address: str, port: int) -> str:
    return f"{scheme}://{address}:{port}/api/getrooms"


def resolve_server(args: argparse.Namespace) -> Server:
    """--configs entry, with --host/--port/--list-url overriding individual fields."""
    host, port, list_url = args.host, args.port, args.list_url
    if args.configs:
        cfg = load_server(args.configs, args.server)
        host, port = host or cfg.host, port or cfg.port
        list_url = list_url or cfg.list_url
    if not host:
        raise ValueError("no server: pass --configs (with --server) or --host")
    if not port:
        raise ValueError("no duel port: pass --port or a --configs entry with duelport")
    if not list_url:
        raise ValueError("no room-list URL: pass --list-url or a --configs entry with roomlistport")
    return Server(host=host, port=int(port), list_url=list_url)


def fetch_rooms(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
        raw = resp.read()
    listing = json.loads(raw.decode("utf-8"))
    if not isinstance(listing, dict):
        raise TypeError(f"{url}: room list is not a JSON object")
    return listing


def find_room(listing: dict, marker: str) -> dict | None:
    rooms = listing.get("rooms")
    for room in rooms if isinstance(rooms, list) else []:
        if isinstance(room, dict) and room.get("roomnotes") == marker:
            return room
    return None


def redact_room(room: dict, our_name: str) -> dict:
    """Copy of the listing room with every other user's name replaced by `<name>`."""
    out = json.loads(json.dumps(room))
    users = out.get("users")
    for user in users if isinstance(users, list) else []:
        if isinstance(user, dict) and user.get("name") != our_name:
            user["name"] = "<name>"
    return out


def wait_for_room(url: str, marker: str, *, want: bool, timeout: float) -> dict | None:
    """Poll the list until the marker room is present (`want`) or absent.

    Returns the room when `want` and found, None when not `want` and gone; otherwise the last state at the deadline.
    """
    deadline = time.monotonic() + timeout
    while True:
        room = find_room(fetch_rooms(url), marker)
        if want and room is not None:
            return room
        if not want and room is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return room if not want else None
        time.sleep(min(0.5, remaining))


def send(sock: socket.socket, proto: int, payload: bytes = b"") -> None:
    sock.sendall(P.pack_frame(proto, payload))


def close(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def result(created: bool, listed: bool, gone: bool, error: str | None, code: int) -> int:
    print(
        f"U8 RESULT created={created} listed={listed} gone_after_leave={gone} error={error or 'none'}",
        flush=True,
    )
    return code


def probe(server: Server, name: str, password: str, marker: str, timeout: float,
          host_info: P.HostInfo) -> int:
    sock: socket.socket | None = None
    reader = P.FrameReader()
    created = False
    try:
        try:
            sock = socket.create_connection((server.host, server.port), timeout=timeout)
        except OSError as e:
            print(f"CONNECT FAILED {server.host}:{server.port}: {e}", flush=True)
            return result(False, False, False, f"connect failed: {e}", EXIT_TIMEOUT)
        print(f"CONNECTED {server.host}:{server.port}", flush=True)
        deadline = time.monotonic() + timeout

        try:
            info = P.pack_player_info(name)
            send(sock, P.CTOS_PLAYER_INFO, info)
            print(f"SENT CTOS_PLAYER_INFO bytes={len(info)} name={name!r}", flush=True)
            payload = P.pack_create_game(host_info, name, password, marker)
            send(sock, P.CTOS_CREATE_GAME, payload)
            print(f"SENT CTOS_CREATE_GAME bytes={len(payload)} notes={marker!r} password=<set>", flush=True)
        except OSError as e:
            print(f"SEND FAILED {e}", flush=True)
            return result(False, False, False, f"send failed: {e}", EXIT_TIMEOUT)

        # Read STOC frames until we are in the room (JOIN_GAME / TYPE_CHANGE / HS_PLAYER_ENTER),
        # a server error, or the timeout / a close.
        while not created:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print("TIMEOUT no room-join frame", flush=True)
                return result(False, False, False, "timeout waiting for the room", EXIT_TIMEOUT)
            sock.settimeout(remaining)
            try:
                data = sock.recv(65536)
            except TimeoutError:
                continue  # the deadline check above reports it
            except OSError as e:
                print(f"RECV FAILED {e}", flush=True)
                return result(False, False, False, f"recv failed: {e}", EXIT_TIMEOUT)
            if not data:
                print("CLOSED by the server before we were in the room", flush=True)
                return result(False, False, False, "server closed the connection", EXIT_TIMEOUT)
            for proto, frame in reader.feed(data):
                print(f"FRAME {_stoc_name(proto)} len={len(frame)}", flush=True)
                if proto == P.STOC_ERROR_MSG:
                    error = P.parse_error_msg(frame)
                    print(f"SERVER ERROR {error}", flush=True)
                    return result(False, False, False, error, EXIT_ARGS)
                if proto == P.STOC_CREATE_GAME:
                    try:
                        print(f"ROOM ID id={P.parse_create_game(frame)}", flush=True)
                    except ValueError as e:
                        print(f"BAD STOC_CREATE_GAME {e}", flush=True)
                if proto in (P.STOC_JOIN_GAME, P.STOC_TYPE_CHANGE, P.STOC_HS_PLAYER_ENTER):
                    created = True

        print(f"LIST URL {server.list_url}", flush=True)
        try:
            room = wait_for_room(server.list_url, marker, want=True, timeout=LIST_WAIT_S)
        except (OSError, ValueError, TypeError) as e:
            print(f"ROOM LIST FAILED {e}", flush=True)
            return result(True, False, False, f"room list fetch failed: {e}", EXIT_ARGS)
        if room is None:
            print(f"LISTED no room with notes={marker!r}", flush=True)
            return result(True, False, False, "room not listed after create", EXIT_TIMEOUT)
        print(f"LISTED room roomid={room.get('roomid')} notes={room.get('roomnotes')!r}", flush=True)
        print("ROOM " + json.dumps(redact_room(room, name), ensure_ascii=False), flush=True)

        # Multirole ignores CTOS_LEAVE_GAME (`Room/Client.cpp:196` has no case for it; the default breaks) but the
        # room host's TCP close does close the room (`Room/State/Waiting.cpp:15`, Event::ConnectionLost), so both
        # the leave message (EDOPro proper) and the close below are sent.
        try:
            send(sock, P.CTOS_LEAVE_GAME)
            print("SENT CTOS_LEAVE_GAME", flush=True)
        except OSError as e:
            print(f"LEAVE FAILED {e}", flush=True)
            return result(True, True, False, f"leave failed: {e}", EXIT_TIMEOUT)
        close(sock)
        sock = None
        print(f"WAIT {LEAVE_SETTLE_S:g} s before the second room-list fetch", flush=True)
        time.sleep(LEAVE_SETTLE_S)
        try:
            still = wait_for_room(server.list_url, marker, want=False, timeout=LIST_WAIT_S)
        except (OSError, ValueError, TypeError) as e:
            print(f"ROOM LIST FAILED {e}", flush=True)
            return result(True, True, False, f"room list fetch failed: {e}", EXIT_ARGS)
        if still is not None:
            print(f"GONE no, roomid={still.get('roomid')} is still listed", flush=True)
            return result(True, True, False, "room still listed after leave", EXIT_TIMEOUT)
        print("GONE yes", flush=True)
        return result(True, True, True, None, EXIT_OK)
    finally:
        close(sock)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--configs", metavar="PATH", help="EDOPro Distribution configs.json (servers[])")
    ap.add_argument("--server", metavar="NAME", help="server entry name in --configs")
    ap.add_argument("--host", help="duel host (overrides the configs entry)")
    ap.add_argument("--port", type=int, help="duel port (overrides the configs entry)")
    ap.add_argument("--list-url", help="room list URL, e.g. http://127.0.0.1:7923/api/getrooms")
    ap.add_argument("--name", default="decklight-probe", help="player name (CTOS_PLAYER_INFO)")
    ap.add_argument("--password", required=True, help="room password, so nobody else can join")
    ap.add_argument("--marker", required=True, help="room notes; a unique string to find the room again")
    ap.add_argument("--timeout", type=float, default=15.0, help="seconds to wait for the room join")
    ap.add_argument("--rule", type=int, default=3, help="HostInfo.rule (Rust --create default 3)")
    ap.add_argument("--start-lp", type=int, default=8000)
    ap.add_argument("--time-limit", type=int, default=0, help="seconds per player; 0 = server default")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.name:
        print("BAD ARGS --name must not be empty (the server rejects an empty player name)", file=sys.stderr)
        return EXIT_ARGS
    if len(args.marker.encode("utf-8")) >= 200:
        # HostInfo carries char notes[200]; the server NUL-terminates it, so a longer marker is cut and can
        # never match the listing.
        print("BAD ARGS --marker must be at most 199 UTF-8 bytes", file=sys.stderr)
        return EXIT_ARGS
    try:
        server = resolve_server(args)
    except ValueError as e:
        print(f"BAD ARGS {e}", file=sys.stderr, flush=True)
        return EXIT_ARGS
    host_info = build_host_info(args.rule, args.start_lp, args.time_limit)
    print(
        f"SERVER {server.host}:{server.port} list={server.list_url} "
        f"rule={host_info.rule} lp={host_info.start_lp} hand={host_info.start_hand} "
        f"draw={host_info.draw_count} time={host_info.time_limit}",
        flush=True,
    )
    return probe(server, args.name, args.password, args.marker, args.timeout, host_info)


if __name__ == "__main__":
    raise SystemExit(main())
