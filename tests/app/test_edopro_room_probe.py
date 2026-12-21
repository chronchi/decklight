"""U8 room probe: Rust-byte layout and a loopback create/list/leave run.

The wire bytes are checked against a literal hand-computation of the Rust packers
(`rust/crates/decklight-edopro/src/protocol.rs:252` struct, `:315` pack, `:429` pack_create_game,
`:457` pack_player_info; the Rust unit tests carry no expected-byte vectors for these, so the
offsets below are written out from that source). The end-to-end test runs against fake TCP +
HTTP servers on 127.0.0.1 and nothing leaves the machine.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar, Self

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from decklight.edopro import protocol as P
from scripts.app import edopro_room_probe as R

MARKER = "u8-probe-marker-7f3a"
PASSWORD = "u8-secret"
OUR_NAME = "Probe"


def test_player_info_bytes_match_the_rust_packer():
    # protocol.rs:457 pack_player_info == encode_name(name, 20); encode_name (:190) writes each char as a
    # UTF-16LE code unit and NUL-pads the field to 20 units (40 bytes).
    got = P.pack_player_info("Kai")
    assert got == b"K\x00a\x00i\x00" + bytes(34)
    assert len(got) == 40


def test_create_game_bytes_match_the_rust_packer():
    # protocol.rs:315 HostInfo::pack (68 bytes, natural alignment) then protocol.rs:429 pack_create_game:
    # HostInfo || name[20 units] || pass[20 units] || notes[200 bytes] == 348 bytes.
    info = P.HostInfo(
        rule=3,
        mode=0,
        duel_rule=5,
        start_lp=8000,
        start_hand=5,
        draw_count=1,
        time_limit=0,
        duel_flag_low=0x2E800,
        duel_flag_high=1,
    )
    name, password, notes = "Kai", "pw", MARKER
    got = P.pack_create_game(info, name, password, notes)

    host = (
        struct.pack("<I", 0)  # lflist @0
        + bytes([3, 0, 5, 0, 0])  # rule, mode, duel_rule, no_check_deck_content, no_shuffle_deck @4..8
        + bytes(3)  # pad @9..11
        + struct.pack("<I", 8000)  # start_lp @12
        + bytes([5, 1])  # start_hand, draw_count @16..17
        + struct.pack("<H", 0)  # time_limit @18
        + struct.pack("<I", 1)  # duel_flag_high @20
        + struct.pack("<I", P.SERVER_HANDSHAKE)  # handshake @24
        + bytes([41, 0, 11, 0])  # ClientVersion (PRO_VERSION-era EDOPro 41.0 / core 11.0) @28
        + struct.pack("<iii", 1, 1, 1)  # team1, team2, best_of @32..43
        + struct.pack("<I", 0x2E800)  # duel_flag_low @44
        + struct.pack("<I", 0)  # forbiddentypes @48
        + struct.pack("<H", 0)  # extra_rules @52
        + struct.pack("<6H", 40, 60, 0, 15, 0, 15)  # main/extra/side min-max @54..65
        + bytes(2)  # pad @66..67
    )
    assert len(host) == P._HOSTINFO_FMT.size == 68
    want = (
        host
        + b"K\x00a\x00i\x00" + bytes(34)  # name @68..107
        + b"p\x00w\x00" + bytes(36)  # password @108..147
        + notes.encode("utf-8") + bytes(200 - len(notes))  # notes, NUL-padded @148..347
    )
    assert got == want
    assert len(got) == 348

    # Field offsets read back from the produced bytes, independent of the packer.
    assert struct.unpack_from("<I", got, 0)[0] == 0
    assert got[4] == 3 and got[5] == 0 and got[6] == 5
    assert struct.unpack_from("<I", got, 12)[0] == 8000
    assert (got[16], got[17]) == (5, 1)
    assert struct.unpack_from("<I", got, 24)[0] == P.SERVER_HANDSHAKE
    assert got[28:32] == bytes([41, 0, 11, 0])
    assert struct.unpack_from("<I", got, 44)[0] == 0x2E800
    assert got[68:108] == b"K\x00a\x00i\x00" + bytes(34)
    assert got[108:148] == b"p\x00w\x00" + bytes(36)
    assert got[148:].rstrip(b"\x00") == notes.encode()


def test_host_info_is_the_mr5_tcg_room():
    info = R.build_host_info(3, 8000, 0)
    assert (info.rule, info.duel_rule, info.mode) == (3, 5, P.MODE_SINGLE)
    assert (info.start_lp, info.start_hand, info.draw_count, info.time_limit) == (8000, 5, 1, 0)
    assert info.duel_flag_low == 0x2E800
    assert info.duel_flag_high == 1
    assert info.handshake == P.SERVER_HANDSHAKE
    assert info.version == bytes([41, 0, 11, 0])


def test_configs_entry_by_name(tmp_path):
    cfg = tmp_path / "configs.json"
    cfg.write_text(json.dumps({"servers": [
        {"name": "Local", "address": "127.0.0.1", "duelport": "7922", "roomaddress": "",
         "roomlistport": 7923, "roomlistprotocol": "http"},
    ]}))
    server = R.load_server(cfg, None)
    assert (server.host, server.port, server.list_url) == (
        "127.0.0.1", 7922, "http://127.0.0.1:7923/api/getrooms")
    with pytest.raises(ValueError):
        R.load_server(cfg, "Nope")


def test_bad_args_exit_2(capsys):
    code = R.main(["--host", "127.0.0.1", "--port", "1", "--list-url", "http://127.0.0.1:1/api/getrooms",
                   "--password", PASSWORD, "--marker", "x" * 200])
    assert code == 2
    assert "at most 199 UTF-8 bytes" in capsys.readouterr().err


class FakeDuelServer(threading.Thread):
    """Accepts one client; records CTOS ids; creates the room (or rejects) on CREATE_GAME."""

    def __init__(self, error: bytes | None = None) -> None:
        super().__init__(daemon=True)
        self.error = error
        self.protos: list[int] = []
        self.left = threading.Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(1)
        self.listener.settimeout(10)
        self.port = self.listener.getsockname()[1]

    def run(self) -> None:
        try:
            conn, _ = self.listener.accept()
        except OSError:
            return
        conn.settimeout(10)
        reader = P.FrameReader()
        with conn:
            while True:
                try:
                    data = conn.recv(4096)
                except OSError:
                    return
                if not data:
                    return
                for proto, payload in reader.feed(data):
                    self.protos.append(proto)
                    if proto == P.CTOS_CREATE_GAME:
                        if self.error is not None:
                            conn.sendall(P.pack_frame(P.STOC_ERROR_MSG, self.error))
                            continue
                        conn.sendall(P.pack_frame(P.STOC_CREATE_GAME, struct.pack("<I", 7)))
                        # JOIN_GAME + TYPE_CHANGE in one write: the probe must split two frames from one read.
                        conn.sendall(
                            P.pack_frame(P.STOC_JOIN_GAME, P.HostInfo().pack())
                            + P.pack_frame(P.STOC_TYPE_CHANGE, b"\x10")
                        )
                    elif proto == P.CTOS_LEAVE_GAME:
                        self.left.set()
                        return
                    elif proto != P.CTOS_PLAYER_INFO:  # no deck/ready/anything else is allowed
                        self.protos.append(-proto)

    def close(self) -> None:
        self.listener.close()


class FakeListHandler(BaseHTTPRequestHandler):
    server_state: ClassVar[dict] = {}

    def do_GET(self) -> None:
        state = self.server_state
        state["paths"].append(self.path)
        state["requests"] += 1
        rooms = [] if state["left"].is_set() else [state["room"]]
        body = json.dumps({"rooms": rooms}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


class FakeListServer:
    def __init__(self, state: dict) -> None:
        self.state = state
        handler = type("Handler", (FakeListHandler,), {"server_state": state})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _state(left: threading.Event) -> dict:
    room = {
        "roomid": 7,
        "roomname": "",
        "roomnotes": MARKER,
        "needpass": True,
        "start_lp": 8000,
        "users": [{"pos": 0, "name": OUR_NAME}, {"pos": 1, "name": "Stranger"}],
    }
    return {"left": left, "room": room, "paths": [], "requests": 0}


def _argv(duel_port: int, list_port: int) -> list[str]:
    return [
        "--host", "127.0.0.1",
        "--port", str(duel_port),
        "--list-url", f"http://127.0.0.1:{list_port}/api/getrooms",
        "--name", OUR_NAME,
        "--password", PASSWORD,
        "--marker", MARKER,
        "--timeout", "5",
    ]


def test_create_list_leave(capsys):
    duel = FakeDuelServer()
    duel.start()
    state = _state(duel.left)
    try:
        with FakeListServer(state) as listing:
            code = R.main(_argv(duel.port, listing.port))
    finally:
        duel.close()
    out = capsys.readouterr().out

    assert code == 0, out
    assert f"SENT CTOS_PLAYER_INFO bytes=40 name={OUR_NAME!r}" in out
    assert "SENT CTOS_CREATE_GAME bytes=348" in out
    assert "FRAME STOC_CREATE_GAME len=4" in out
    assert f"FRAME STOC_JOIN_GAME len={P._HOSTINFO_FMT.size}" in out
    assert "FRAME STOC_TYPE_CHANGE len=1" in out
    assert "LISTED room roomid=7" in out
    assert 'U8 RESULT created=True listed=True gone_after_leave=True error=none' in out
    # Only PLAYER_INFO, CREATE_GAME, LEAVE_GAME went over the wire (no deck, no ready).
    assert duel.protos == [P.CTOS_PLAYER_INFO, P.CTOS_CREATE_GAME, P.CTOS_LEAVE_GAME]
    assert duel.left.is_set()
    # Redaction keeps our name and hides the other user's.
    room_line = next(line for line in out.splitlines() if line.startswith("ROOM {"))
    room = json.loads(room_line[len("ROOM "):])
    assert room["roomnotes"] == MARKER
    assert [u["name"] for u in room["users"]] == [OUR_NAME, "<name>"]
    assert "Stranger" not in out
    # Every room-list GET used the documented path.
    assert state["paths"] and set(state["paths"]) == {"/api/getrooms"}
    assert state["requests"] >= 2


def test_server_error_exits_2(capsys):
    duel = FakeDuelServer(error=P.pack_join_error(P.JERR_PASSWORD))
    duel.start()
    state = _state(duel.left)
    try:
        with FakeListServer(state) as listing:
            code = R.main(_argv(duel.port, listing.port))
    finally:
        duel.close()
    out = capsys.readouterr().out

    assert code == 2, out
    assert "FRAME STOC_ERROR_MSG" in out
    assert "U8 RESULT created=False listed=False gone_after_leave=False error=join error: wrong password" in out
    assert duel.protos == [P.CTOS_PLAYER_INFO, P.CTOS_CREATE_GAME]
    assert state["requests"] == 0  # no room list fetch without a room
