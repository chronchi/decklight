"""Independent byte-level interpreter for native EDOPro seat frames (ADR 0013 §4.3.1).

Why this file exists.  The player-view ledger has to be fed the bytes a *native server* delivered to
each seat, interpreted by something that is **not** `decklight.edopro.filter`: `filtered_message` and
`refresh_packet` are exactly what the fixture is meant to judge, so interpreting a capture with them
is circular (native-capture review A, findings A-B1/A-M6).  This module is small, stdlib-only and
self-contained.  It restates the frame and message layouts from the pinned native sources and parses
only what the receipt needs:

  * the LAN frame, `u16 length | u8 proto | payload` (`Multirole/src/Multirole/YGOPro/STOCMsg.hpp`
    160-190: `length` counts the proto byte + payload; `Dueling.cpp` `MakeGameMsg` sends the raw core
    message as the `STOC_GAME_MSG` payload, with no extra length or checksum);
  * `MSG_START` (`CoreUtils.cpp` `MakeStartMsg`: u8 type, u8 player, u32 lp, u32 lp, u16 deck0,
    u16 extra0, u16 deck1, u16 extra1);
  * `MSG_DRAW` (`Processor.cpp`; stripped by `CoreUtils.cpp` `StripMessageForTeam` case `MSG_DRAW`:
    u8 type, u8 player, u32 count, then per card u32 code, u32 position -- the code is zeroed for
    every seat whose team is not the drawing player and whose position is not face-up);
  * `MSG_UPDATE_DATA` (`CoreUtils.cpp` `MakeUpdateDataMsg`: u8 type, u8 con, u8 loc, then the query
    buffer) and the location-query walker (`DeserializeLocationQueryBuffer` /
    `SerializeSingleQuery`: u32 total payload size, then per card a run of
    `u16 size | u32 flag | value` fields terminated by `QUERY_END`; `size` counts the flag and the
    value, so a field advances by `2 + size`).

The identity rule this receipt checks is the native one, read off those sources: for a draw, the
owner's copy carries the card code and the other seat's copy carries `0` in the same 4-byte field;
the refresh the server builds afterwards for the drawer carries `QUERY_CODE`, the copy it builds for
the other seat carries the position but no `QUERY_CODE` field at all.  A hidden row is therefore
"absent by construction", not "absent because a filter dropped it".

No `decklight` import, by design and by test (`tests/unit/test_native_capture.py`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

# --- STOC protocol ids (Multirole/src/Multirole/YGOPro/STOCMsg.hpp 21-46) ---------------------------------
STOC_GAME_MSG = 0x01
STOC_ERROR_MSG = 0x02
STOC_SELECT_HAND = 0x03
STOC_SELECT_TP = 0x04
STOC_HAND_RESULT = 0x05
STOC_TP_RESULT = 0x06
STOC_CREATE_GAME = 0x11
STOC_JOIN_GAME = 0x12
STOC_TYPE_CHANGE = 0x13
STOC_DUEL_START = 0x15
STOC_DUEL_END = 0x16
STOC_NEW_REPLAY = 0x30

# --- CTOS protocol ids (EDOPro gframe/network.h; Multirole/YGOPro/CTOSMsg.hpp) ------------------------------
CTOS_UPDATE_DECK = 0x02
CTOS_HAND_RESULT = 0x03
CTOS_TP_RESULT = 0x04
CTOS_PLAYER_INFO = 0x10
CTOS_CREATE_GAME = 0x11
CTOS_JOIN_GAME = 0x12
CTOS_RESPONSE = 0x01

# --- core message ids (third_party/ygopro-core/ocgapi_constants.h 208-270) --------------------------------
MSG_RETRY = 0x01
MSG_WAITING = 0x03
MSG_START = 0x04
MSG_WIN = 0x05
MSG_UPDATE_DATA = 0x06
MSG_NEW_TURN = 0x28
MSG_MOVE = 0x32
MSG_SET = 0x36
MSG_DRAW = 0x5A

# --- location bits (ocgapi_constants.h 12-20) -------------------------------------------------------------
LOCATION_DECK = 0x01
LOCATION_HAND = 0x02
LOCATION_MZONE = 0x04
LOCATION_SZONE = 0x08
LOCATION_GRAVE = 0x10
LOCATION_REMOVED = 0x20
LOCATION_EXTRA = 0x40
LOCATION_OVERLAY = 0x80

LOCATION_NAMES = {LOCATION_DECK: "deck", LOCATION_HAND: "hand", LOCATION_MZONE: "mzone",
                  LOCATION_SZONE: "szone", LOCATION_GRAVE: "grave", LOCATION_REMOVED: "removed",
                  LOCATION_EXTRA: "extra", LOCATION_OVERLAY: "overlay"}

# --- query flags (ocgapi_constants.h 168-195), only the ones the receipt reads -------------------------------
QUERY_CODE = 0x1
QUERY_POSITION = 0x2
QUERY_ALIAS = 0x4
QUERY_TYPE = 0x8
QUERY_LEVEL = 0x10
QUERY_RANK = 0x20
QUERY_ATTRIBUTE = 0x40
QUERY_RACE = 0x80
QUERY_OWNER = 0x40000
QUERY_IS_PUBLIC = 0x100000
QUERY_IS_HIDDEN = 0x1000000
QUERY_END = 0x80000000


class ParseError(ValueError):
    """A frame or message does not match the layout restated above (`malformed_*` reasons)."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


# --- frames ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Frame:
    """One frame as one seat received it: `u16 length | u8 proto | payload`."""

    seq: int  # inbound position for that seat, 0-based
    proto: int
    payload: bytes

    def wire(self) -> bytes:
        return struct.pack("<HB", len(self.payload) + 1, self.proto) + self.payload


@dataclass
class Stream:
    """One seat's recorded traffic: a header (deck/name) and the frames in arrival order."""

    label: str
    header: dict = field(default_factory=dict)
    items: list[tuple[str, Frame]] = field(default_factory=list)  # (direction, frame)

    def inbound(self) -> list[Frame]:
        return [f for d, f in self.items if d == "in"]

    def outbound(self) -> list[Frame]:
        return [f for d, f in self.items if d == "out"]

    def digest(self, direction: str = "in") -> str:
        """SHA-256 over the exact wire bytes of that direction (a byte-level pin)."""
        h = hashlib.sha256()
        for d, f in self.items:
            if d == direction:
                h.update(f.wire())
        return h.hexdigest()


def split_frames(blob: bytes) -> list[tuple[int, bytes]]:
    """A raw TCP blob -> frames. Split and merged reads both work; a bad length is refused."""
    out: list[tuple[int, bytes]] = []
    i = 0
    while i < len(blob):
        if len(blob) - i < 2:
            raise ParseError("malformed_frame", f"{len(blob) - i} trailing byte(s) after frame {len(out)}")
        (n,) = struct.unpack_from("<H", blob, i)
        if n < 1:
            raise ParseError("malformed_frame", f"frame {len(out)} declares length {n}")
        if i + 2 + n > len(blob):
            raise ParseError("malformed_frame",
                             f"frame {len(out)} declares {n} bytes, {len(blob) - i - 2} available")
        proto = blob[i + 2]
        out.append((proto, blob[i + 3:i + 2 + n]))
        i += 2 + n
    return out


def load_stream(path: str | Path, label: str = "") -> Stream:
    """Read a recorded seat stream (gzip JSON lines, `ClientSession._save_stream` format).

    The recording is the transport's own frame log: a header line, then one line per frame with
    `dir` (in/out), the protocol id and the payload hex.  No interpretation happens here.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    stream = Stream(label=label or path.stem)
    with opener(path, "rt", encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if not line.strip():
                continue
            row = json.loads(line)
            if n == 0 and "dir" not in row:
                stream.header = row
                continue
            stream.items.append((row["dir"], Frame(seq=len(stream.items), proto=int(row["proto"]),
                                                   payload=bytes.fromhex(row["hex"]))))
    return stream


def write_stream(path: str | Path, header: dict, items: list[tuple[str, Frame]]) -> Path:
    """Write a stream in the same format, gzip with `mtime=0` so the file is byte-reproducible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as raw:
        raw.write((json.dumps(header) + "\n").encode())
        for d, f in items:
            raw.write((json.dumps({"dir": d, "proto": f.proto, "hex": f.payload.hex()}) + "\n").encode())
    return path


# --- messages ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MsgStart:
    player: int
    lp: tuple[int, int]
    deck0: int
    extra0: int
    deck1: int
    extra1: int


def parse_start(payload: bytes) -> MsgStart:
    if len(payload) != 18:
        raise ParseError("malformed_message", f"MSG_START is 18 bytes, got {len(payload)}")
    player = payload[1]
    lp0, lp1, d0, e0, d1, e1 = struct.unpack_from("<IIHHHH", payload, 2)
    return MsgStart(player, (lp0, lp1), d0, e0, d1, e1)


@dataclass(frozen=True)
class MsgDraw:
    player: int
    cards: tuple[tuple[int, int], ...]  # (code, position) per drawn card, in order

    @property
    def codes(self) -> tuple[int, ...]:
        return tuple(c for c, _ in self.cards)


def parse_draw(payload: bytes) -> MsgDraw:
    if len(payload) < 6:
        raise ParseError("malformed_message", f"MSG_DRAW is at least 6 bytes, got {len(payload)}")
    player = payload[1]
    (count,) = struct.unpack_from("<I", payload, 2)
    if count > 60:
        raise ParseError("malformed_message", f"MSG_DRAW count {count} exceeds any legal draw")
    if len(payload) != 6 + 8 * count:
        raise ParseError("malformed_message",
                         f"MSG_DRAW count {count} needs {6 + 8 * count} bytes, got {len(payload)}")
    cards = tuple(struct.unpack_from("<II", payload, 6 + 8 * i) for i in range(count))
    return MsgDraw(player, cards)


def draw_code_offsets(payload: bytes) -> list[int]:
    """Byte offsets of the per-card code fields inside an MSG_DRAW payload."""
    (count,) = struct.unpack_from("<I", payload, 2)
    return [6 + 8 * i for i in range(count)]


@dataclass(frozen=True)
class MsgUpdateData:
    con: int
    loc: int
    total: int
    cards: tuple[dict, ...]


def parse_update_data(payload: bytes) -> MsgUpdateData:
    """MSG_UPDATE_DATA -> the con/loc and the walked location-query buffer (`QUERY_*` fields)."""
    if len(payload) < 7:
        raise ParseError("malformed_message", f"MSG_UPDATE_DATA is at least 7 bytes, got {len(payload)}")
    con, loc = payload[1], payload[2]
    (total,) = struct.unpack_from("<I", payload, 3)
    blob = payload[7:]
    if total != len(blob):
        raise ParseError("malformed_message",
                         f"MSG_UPDATE_DATA declares {total} query bytes, holds {len(blob)}")
    cards: list[dict] = []
    ptr, end = 0, total
    while ptr < end:
        if end - ptr < 2:
            raise ParseError("malformed_message", "truncated card query header")
        (size,) = struct.unpack_from("<H", blob, ptr)
        if size == 0:  # a null query slot (DeserializeOneQuery: size 0 -> nullopt)
            cards.append({"null": True, "fields": {}})
            ptr += 2
            continue
        fields: dict[int, bytes] = {}
        while True:
            if end - ptr < 6:
                raise ParseError("malformed_message", "truncated query field header")
            (fsize,) = struct.unpack_from("<H", blob, ptr)
            (flag,) = struct.unpack_from("<I", blob, ptr + 2)
            if fsize < 4 or ptr + 2 + fsize > end:
                raise ParseError("malformed_message",
                                 f"query field flag {flag:#x} size {fsize} leaves the buffer")
            value = blob[ptr + 6: ptr + 2 + fsize]
            ptr += 2 + fsize
            if flag == QUERY_END:
                break
            if flag & (flag - 1):
                raise ParseError("malformed_message", f"query field flag {flag:#x} is not a single bit")
            fields[flag] = value
        cards.append({"null": False, "fields": fields})
    return MsgUpdateData(con, loc, total, tuple(cards))


def query_code(card: dict) -> int | None:
    """The QUERY_CODE value of a walked card query, or None when the field was not sent."""
    v = card["fields"].get(QUERY_CODE)
    return None if v is None else int.from_bytes(v, "little")


def query_position(card: dict) -> int | None:
    v = card["fields"].get(QUERY_POSITION)
    return None if v is None else int.from_bytes(v, "little")


def query_flags(card: dict) -> list[str]:
    names = {QUERY_CODE: "code", QUERY_POSITION: "position", QUERY_ALIAS: "alias", QUERY_TYPE: "type",
             QUERY_LEVEL: "level", QUERY_RANK: "rank", QUERY_ATTRIBUTE: "attribute", QUERY_RACE: "race",
             QUERY_OWNER: "owner", QUERY_IS_PUBLIC: "is_public", QUERY_IS_HIDDEN: "is_hidden"}
    return [names.get(f, f"flag:{f:#x}") for f in card["fields"]]


def parse_type_change(payload: bytes) -> tuple[int, bool]:
    if len(payload) < 1:
        raise ParseError("malformed_message", "STOC_TYPE_CHANGE is empty")
    return payload[0] & 0xF, bool((payload[0] >> 4) & 0xF)


def parse_create_game_id(payload: bytes) -> int:
    if len(payload) < 4:
        raise ParseError("malformed_message", "STOC_CREATE_GAME is shorter than 4 bytes")
    return struct.unpack_from("<I", payload)[0]


def parse_join_game_id(payload: bytes) -> int:
    """CTOS_JOIN_GAME payload -> the room id (u16 version, 2 pad, u32 gameid; network.h)."""
    if len(payload) < 8:
        raise ParseError("malformed_message", "CTOS_JOIN_GAME is shorter than 8 bytes")
    return struct.unpack_from("<I", payload, 4)[0]


def parse_update_deck(payload: bytes) -> tuple[int, int]:
    """CTOS_UPDATE_DECK -> (main+extra count, side count)."""
    if len(payload) < 8:
        raise ParseError("malformed_message", "CTOS_UPDATE_DECK is shorter than 8 bytes")
    return struct.unpack_from("<II", payload)


def parse_update_deck_codes(payload: bytes) -> tuple[list[int], list[int]]:
    """CTOS_UPDATE_DECK -> (main+extra codes, side codes), the seat's own submission."""
    mainc, sidec = parse_update_deck(payload)
    if 8 + 4 * (mainc + sidec) > len(payload):
        raise ParseError("malformed_message",
                         f"CTOS_UPDATE_DECK claims {mainc}+{sidec} cards, holds {len(payload)} bytes")
    codes = list(struct.unpack_from(f"<{mainc + sidec}I", payload, 8)) if mainc + sidec else []
    return codes[:mainc], codes[mainc:]


# --- the receipt: seat/role evidence and the identity control ------------------------------------------------


class CheckError(RuntimeError):
    """The capture does not support the receipt. `reason` is the machine-readable code."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


COVERAGE_CLASSES = {
    MSG_START: "START", MSG_WIN: "WIN", MSG_UPDATE_DATA: "UPDATE_DATA", MSG_NEW_TURN: "NEW_TURN",
    MSG_DRAW: "DRAW", MSG_MOVE: "MOVE", MSG_SET: "SET", MSG_WAITING: "WAITING", MSG_RETRY: "RETRY",
    0x0F: "SUMMONING", 0x3E: "SPSUMMONING", 0x3D: "SET_EVENT", 0x41: "CHAINING", 0x42: "CHAIN_SOLVED",
    0x43: "CHAIN_NEGATED", 0x10: "SELECT_IDLECMD", 0x11: "SELECT_BATTLECMD", 0x12: "SELECT_EFFECTYN",
    0x13: "SELECT_YESNO", 0x14: "SELECT_OPTION", 0x16: "SELECT_CHAIN", 0x2E: "POS_CHANGE",
}


def inbound_game(stream: Stream) -> list[Frame]:
    return [f for f in stream.inbound() if f.proto == STOC_GAME_MSG and f.payload]


def _first_outbound(stream: Stream, proto: int) -> bytes | None:
    for f in stream.outbound():
        if f.proto == proto:
            return f.payload
    return None


def _first_inbound(stream: Stream, proto: int) -> bytes | None:
    for f in stream.inbound():
        if f.proto == proto:
            return f.payload
    return None


def _count_by_proto(stream: Stream, direction: str) -> dict[int, int]:
    out: dict[int, int] = {}
    for d, f in stream.items:
        if d == direction:
            out[f.proto] = out.get(f.proto, 0) + 1
    return dict(sorted(out.items()))


def _codes_multiset(codes) -> dict[int, int]:
    out: dict[int, int] = {}
    for c in codes:
        out[c] = out.get(c, 0) + 1
    return out


def clone_stream(stream: Stream, label: str | None = None) -> Stream:
    return Stream(label=label or stream.label, header=dict(stream.header),
                  items=[(d, Frame(f.seq, f.proto, f.payload)) for d, f in stream.items])


def _map_frames(stream: Stream, change) -> Stream:
    out = clone_stream(stream)
    out.items = [(d, change(d, f)) for d, f in out.items]
    return out


def _replace_at(stream: Stream, seq: int, payload: bytes) -> Stream:
    """A copy of `stream` with the one inbound frame at `seq` replaced."""
    def _swap(_d, f, p=payload, s=seq):
        return Frame(f.seq, f.proto, p) if f.seq == s else f
    return _map_frames(stream, _swap)


def _draw_indices(stream: Stream) -> list[int]:
    return [i for i, (_d, f) in enumerate(stream.items)
            if f.proto == STOC_GAME_MSG and f.payload[:1] == bytes([MSG_DRAW])]


def _with_payload(payload: bytes):
    return lambda _d, f: Frame(f.seq, f.proto, payload)


def inject_query_code(payload: bytes, code: int) -> bytes:
    """Add a QUERY_CODE field to every card query in an MSG_UPDATE_DATA payload (for a negative)."""
    if payload[0] != MSG_UPDATE_DATA:
        return payload
    (total,) = struct.unpack_from("<I", payload, 3)
    blob = payload[7:7 + total]
    out = bytearray()
    ptr = 0
    while ptr < len(blob):
        (size,) = struct.unpack_from("<H", blob, ptr)
        if size == 0:
            out += blob[ptr:ptr + 2]
            ptr += 2
            continue
        start = ptr
        while True:
            (fsize,) = struct.unpack_from("<H", blob, ptr)
            (flag,) = struct.unpack_from("<I", blob, ptr + 2)
            if flag == QUERY_END:
                out += struct.pack("<HI", 8, QUERY_CODE) + struct.pack("<I", code)
                out += blob[start:ptr + 2 + fsize]
                ptr += 2 + fsize
                break
            ptr += 2 + fsize
    new_blob = bytes(out)
    return payload[:3] + struct.pack("<I", len(new_blob)) + new_blob


def negative_checks(seats: dict[int, Stream], roles: dict[int, str], expected: dict | None = None) -> list[dict]:
    """Apply each fixture negative to an in-memory copy of the pristine streams.

    Discipline (native-capture review A §2.5, M7): the pristine capture must pass, every negative
    must fail with its *specified* reason, and a negative whose target class is absent is ineffective
    (the caller turns that into a non-zero exit), never a pass.
    """
    check_capture(seats, roles, expected)  # the pristine capture must be accepted
    results: list[dict] = []

    def run(name: str, expect: str, mutated: dict[int, Stream], roles_=roles) -> None:
        got = None
        try:
            check_capture(mutated, roles_, expected)
        except CheckError as e:
            got = e.reason
        except ParseError as e:  # parse refusals are receipt refusals too
            got = e.reason
        results.append({"name": name, "expected": expect, "got": got, "effective": got == expect})

    # 1. the two seats' streams exchanged: role/seat evidence must catch it
    run("seat_swap", "seat_role_mismatch", {0: clone_stream(seats[1]), 1: clone_stream(seats[0])})

    # 2. each seat's own deck submission replaced by the other's: the room is now internally
    #    inconsistent (the submission no longer matches MSG_START's deck sizes)
    deck0 = _first_outbound(seats[0], CTOS_UPDATE_DECK)
    deck1 = _first_outbound(seats[1], CTOS_UPDATE_DECK)
    swapped_deck = {
        0: _map_frames(seats[0], lambda d, f, p=deck1: Frame(f.seq, f.proto, p)
                       if d == "out" and f.proto == CTOS_UPDATE_DECK else f),
        1: _map_frames(seats[1], lambda d, f, p=deck0: Frame(f.seq, f.proto, p)
                       if d == "out" and f.proto == CTOS_UPDATE_DECK else f),
    }
    run("deck_swap", "deck_submission_mismatch", swapped_deck)

    # 2b. the submission keeps its shape but no longer contains the cards the seat drew
    main_codes, side_codes = parse_update_deck_codes(deck0)
    scrubbed = struct.pack("<II", len(main_codes), len(side_codes)) + struct.pack(
        f"<{len(main_codes) + len(side_codes)}I", *([1] * (len(main_codes) + len(side_codes))))
    run("deck_codes_scrubbed", "owner_code_not_in_submitted_deck",
        {0: _map_frames(seats[0], lambda d, f, p=scrubbed: Frame(f.seq, f.proto, p)
                        if d == "out" and f.proto == CTOS_UPDATE_DECK else f),
         1: clone_stream(seats[1])})

    # 3. the owner's copy of its own draw blanked
    i0 = _draw_indices(seats[0])[0]
    draw_frame = seats[0].items[i0][1]
    draw0 = draw_frame.payload
    blanked = bytearray(draw0)
    for off in draw_code_offsets(draw0):
        blanked[off:off + 4] = b"\x00\x00\x00\x00"
    run("owner_code_zeroed", "owner_identity_missing",
        {0: _replace_at(seats[0], draw_frame.seq, bytes(blanked)), 1: clone_stream(seats[1])})

    # 4. the owner's codes copied into the other seat's copy of the same draw
    i1 = _draw_indices(seats[1])[0]
    other_frame = seats[1].items[i1][1]
    other_payload = bytearray(other_frame.payload)
    owner_codes = parse_draw(draw0).codes
    for k, off in enumerate(draw_code_offsets(bytes(other_payload))):
        other_payload[off:off + 4] = int(owner_codes[k]).to_bytes(4, "little")
    run("other_code_leak", "identity_leak",
        {0: clone_stream(seats[0]), 1: _replace_at(seats[1], other_frame.seq, bytes(other_payload))})

    # 5. the other seat's hand refresh forced to carry QUERY_CODE
    player = parse_draw(draw0).player
    other_seat = 1 - player
    other_draw_seq = seats[other_seat].items[i1 if other_seat == 1 else i0][1].seq
    ref = _hand_refresh_after(seats[other_seat], other_draw_seq, player)
    if ref is None:
        results.append({"name": "other_refresh_leak", "expected": "private_refresh_leak",
                        "got": "no_other_refresh_in_window", "effective": False})
    else:
        leaked = inject_query_code(ref.payload, owner_codes[0])

        def _leak(_d, f, p=leaked, seq=ref.seq):
            return Frame(f.seq, f.proto, p) if f.seq == seq and f.proto == STOC_GAME_MSG else f

        run("other_refresh_leak", "private_refresh_leak",
            {other_seat: _map_frames(seats[other_seat], _leak), player: clone_stream(seats[player])})

    # 6. a malformed draw count
    corrupt = bytearray(draw0)
    struct.pack_into("<I", corrupt, 2, len(parse_draw(draw0).cards) + 1)
    run("draw_count_corrupt", "malformed_message",
        {0: _replace_at(seats[0], draw_frame.seq, bytes(corrupt)), 1: clone_stream(seats[1])})

    # 7. one seat's stream carries an extra copy of a draw (a duplicated tee write)
    dup = clone_stream(seats[0])
    dup.items.insert(i0 + 1, dup.items[i0])
    run("duplicate_draw", "draw_sequence_mismatch", {0: dup, 1: clone_stream(seats[1])})

    # 8. frame layer: one byte dropped from a frame
    wire = seats[0].items[i0][1].wire()
    got = None
    try:
        split_frames(wire[:-1])
    except ParseError as e:
        got = e.reason
    results.append({"name": "truncated_frame", "expected": "malformed_frame", "got": got,
                    "effective": got == "malformed_frame"})

    # 9. the owner's extra-deck identity copied into the other seat's stream
    extra_frame = next((f for f in inbound_game(seats[0])
                        if f.payload[0] == MSG_UPDATE_DATA
                        and parse_update_data(f.payload).loc == LOCATION_EXTRA
                        and parse_update_data(f.payload).con == 0), None)
    if extra_frame is None:
        results.append({"name": "other_extra_leak", "expected": "identity_leak",
                        "got": "no_own_extra_frame", "effective": False})
    else:
        leaked_stream = clone_stream(seats[1])
        leaked_stream.items.append(("in", Frame(seq=leaked_stream.items[-1][1].seq + 1,
                                                proto=STOC_GAME_MSG, payload=extra_frame.payload)))
        run("other_extra_leak", "identity_leak", {0: clone_stream(seats[0]), 1: leaked_stream})

    return results



def seat_facts(stream: Stream, seat: int, role: str) -> dict:
    """Everything the wire says about one connection's role, seat and deck submission."""
    games = inbound_game(stream)
    starts = [f for f in games if f.payload[0] == MSG_START]
    if len(starts) != 1:
        raise CheckError("start_missing", f"seat {seat} has {len(starts)} MSG_START frames, need exactly 1")
    start = parse_start(starts[0].payload)
    if start.player != seat:
        raise CheckError("seat_role_mismatch",
                         f"stream labelled seat {seat} carries MSG_START for player {start.player}")
    tc = _first_inbound(stream, STOC_TYPE_CHANGE)
    if tc is None:
        raise CheckError("seat_role_mismatch", f"seat {seat} has no STOC_TYPE_CHANGE")
    room_seat, host_bit = parse_type_change(tc)
    # The room seat is a *different* coordinate from the engine seat in MSG_START: Multirole swaps
    # the two teams when the second player takes the first turn (`GetSwappedTeam`), so the engine
    # seat that MSG_DRAW/MSG_UPDATE_DATA name need not equal the room position. The role is what the
    # handshake fixes (create vs join + the host bit); the two room seats must still be 0 and 1.
    if host_bit != (role == "create"):
        raise CheckError("seat_role_mismatch",
                         f"seat {seat}: role {role} but STOC_TYPE_CHANGE host bit {host_bit}")
    create_out = _first_outbound(stream, CTOS_CREATE_GAME)
    join_out = _first_outbound(stream, CTOS_JOIN_GAME)
    if role == "create" and (create_out is None or join_out is not None):
        raise CheckError("seat_role_mismatch",
                         f"seat {seat}: role create but the stream sent CTOS_JOIN_GAME or no CTOS_CREATE_GAME")
    if role == "join" and (join_out is None or create_out is not None):
        raise CheckError("seat_role_mismatch",
                         f"seat {seat}: role join but the stream sent CTOS_CREATE_GAME or no CTOS_JOIN_GAME")
    deck_payload = _first_outbound(stream, CTOS_UPDATE_DECK)
    if deck_payload is None:
        raise CheckError("deck_submission_missing", f"seat {seat} sent no CTOS_UPDATE_DECK")
    main_codes, side_codes = parse_update_deck_codes(deck_payload)
    own_deck, own_extra = (start.deck0, start.extra0) if seat == 0 else (start.deck1, start.extra1)
    if len(main_codes) != own_deck + own_extra:
        raise CheckError("deck_submission_mismatch",
                         f"seat {seat} submitted {len(main_codes)} main+extra, MSG_START says "
                         f"{own_deck}+{own_extra}")
    return {
        "role": role,
        "seat": seat,
        "frames_in": len(stream.inbound()),
        "frames_out": len(stream.outbound()),
        "game_msgs": len(games),
        "type_change_seat": room_seat,
        "room_seat": room_seat,
        "engine_seat": seat,
        "team_swapped": room_seat != seat,
        "host_bit": host_bit,
        "start": {"player": start.player, "lp": list(start.lp), "deck0": start.deck0,
                  "extra0": start.extra0, "deck1": start.deck1, "extra1": start.extra1},
        "submitted": {"main_plus_extra": len(main_codes), "side": len(side_codes),
                      "codes_sha256": hashlib.sha256(
                          b"".join(int(c).to_bytes(4, "little") for c in main_codes + side_codes)).hexdigest()},
        "submitted_codes": main_codes + side_codes,
        "digest_in": stream.digest("in"),
        "digest_out": stream.digest("out"),
        "protos_in": _count_by_proto(stream, "in"),
        "protos_out": _count_by_proto(stream, "out"),
    }


def _hand_refresh_after(stream: Stream, seq: int, con: int, limit: int = 24) -> Frame | None:
    """First MSG_UPDATE_DATA for `con`'s hand after inbound frame `seq` (bounded window)."""
    seen = 0
    for f in stream.inbound():
        if f.seq <= seq or f.proto != STOC_GAME_MSG or not f.payload:
            continue
        if f.payload[0] == MSG_DRAW:
            return None  # the next draw ends the window: no refresh appeared for this one
        if f.payload[0] == MSG_UPDATE_DATA:
            seen += 1
            try:
                upd = parse_update_data(f.payload)
            except ParseError:
                continue
            if upd.con == con and upd.loc == LOCATION_HAND:
                return f
            if seen >= limit:
                return None
    return None


def extra_deck_identity(seats: dict[int, Stream], facts: dict[int, dict]) -> dict[int, dict]:
    """The second identity class the native server delivers: each seat's own extra deck only.

    `Dueling.cpp` `SendExtraDecks` sends one `MSG_UPDATE_DATA` per seat with `con` = that seat and
    `loc = LOCATION_EXTRA`; `ProcessQueryRequests` sends an EXTRA location query to its owner and
    nothing to the other seat (`if(req.loc == LOCATION_EXTRA) { SendToTeam(team, ...); continue; }`).
    Measured here instead of assumed: the owner's copy must equal its own submission and the other
    seat's stream must contain no extra-deck identity at all.
    """
    out: dict[int, dict] = {}
    for s in (0, 1):
        st = facts[s]["start"]
        deck, extra = (st["deck0"], st["extra0"]) if s == 0 else (st["deck1"], st["extra1"])
        submitted = facts[s]["submitted_codes"][deck:deck + extra]
        own: list[int] | None = None
        foreign = 0
        for f in inbound_game(seats[s]):
            if f.payload[0] != MSG_UPDATE_DATA:
                continue
            u = parse_update_data(f.payload)
            if u.loc != LOCATION_EXTRA:
                continue
            codes = [query_code(c) for c in u.cards]
            if u.con != s and any(c for c in codes if c):
                foreign += 1
            elif u.con == s and own is None and codes and all(c is not None for c in codes):
                own = [int(c) for c in codes]
        out[s] = {
            "own_extra_received": own is not None,
            "own_extra_cards": None if own is None else len(own),
            "matches_submitted_extra": None if own is None else sorted(own) == sorted(submitted),
            "other_seat_extra_identities_in_this_stream": foreign,
        }
    return out


def check_capture(seats: dict[int, Stream], roles: dict[int, str], expected: dict | None = None) -> dict:
    """Verify the native two-seat receipt and return it. Raises `CheckError` on any violation.

    `seats` is keyed by the seat the driver recorded; `roles` maps the same keys to "create"/"join".
    Nothing here trusts a stream's label without the wire agreeing: the seat comes from MSG_START,
    the role from CTOS_CREATE_GAME / CTOS_JOIN_GAME and the STOC_TYPE_CHANGE host bit, and the
    identity from the MSG_DRAW/`QUERY_CODE` bytes.
    """
    expected = expected or {}
    if sorted(seats) != [0, 1]:
        raise CheckError("seat_missing", f"need seats 0 and 1, got {sorted(seats)}")
    if sorted(roles.values()) != ["create", "join"] or len(roles) != 2:
        raise CheckError("seat_role_mismatch", f"roles must be one create and one join, got {roles}")

    facts = {s: seat_facts(seats[s], s, roles[s]) for s in (0, 1)}
    for s in (0, 1):
        if facts[s]["game_msgs"] == 0:
            raise CheckError("no_game_packets", f"seat {s} received no STOC_GAME_MSG")
    if sorted(facts[s]["room_seat"] for s in (0, 1)) != [0, 1]:
        raise CheckError("seat_role_mismatch",
                         f"the two connections do not hold room seats 0 and 1: "
                         f"{[facts[s]['room_seat'] for s in (0, 1)]}")

    create_seat = next(s for s in roles if roles[s] == "create")
    join_seat = next(s for s in roles if roles[s] == "join")
    create_id = _first_inbound(seats[create_seat], STOC_CREATE_GAME)
    join_payload = _first_outbound(seats[join_seat], CTOS_JOIN_GAME)
    room = {"create_id": None, "join_id": None, "same": False}
    if create_id is not None and join_payload is not None:
        room = {"create_id": parse_create_game_id(create_id),
                "join_id": parse_join_game_id(join_payload)}
        room["same"] = room["create_id"] == room["join_id"]
    if not room["same"]:
        raise CheckError("room_id_mismatch",
                         f"the create and join streams do not name the same room: {room}")

    # ---- pair the draws: both seats get one copy of every MSG_DRAW, in the same order ----------------
    draws = {s: [f for f in inbound_game(seats[s]) if f.payload[0] == MSG_DRAW] for s in (0, 1)}
    if not draws[0] or len(draws[0]) != len(draws[1]):
        raise CheckError("draw_sequence_mismatch",
                         f"draw counts differ between seats: {len(draws[0])} vs {len(draws[1])}")

    pairs = []
    for k, (fa, fb) in enumerate(zip(draws[0], draws[1], strict=True)):
        da, db = parse_draw(fa.payload), parse_draw(fb.payload)
        if da.player != db.player or len(da.cards) != len(db.cards):
            raise CheckError("draw_sequence_mismatch",
                             f"draw {k}: seats disagree on player/count "
                             f"({da.player}/{len(da.cards)} vs {db.player}/{len(db.cards)})")
        if len(fa.payload) != len(fb.payload):
            raise CheckError("draw_shape_mismatch",
                             f"draw {k}: payload lengths differ ({len(fa.payload)} vs {len(fb.payload)})")
        player = da.player
        owner_seat = player
        other_seat = 1 - player
        owner_payload, other_payload = (fa.payload, fb.payload) if owner_seat == 0 else (fb.payload, fa.payload)
        owner, other = (da, db) if owner_seat == 0 else (db, da)
        if any(c == 0 for c in owner.codes):
            raise CheckError("owner_identity_missing",
                             f"draw {k} (player {player}): the owner's copy has a zero card code "
                             f"{owner.codes}")
        if any(c != 0 for c in other.codes):
            raise CheckError("identity_leak",
                             f"draw {k} (player {player}): the other seat's copy names card(s) "
                             f"{[c for c in other.codes if c]}")
        # the two copies must differ only inside the per-card code fields
        offsets = draw_code_offsets(owner_payload)
        differing, allowed = [], set()
        for off in offsets:
            allowed.update(range(off, off + 4))
        for i in range(len(owner_payload)):
            if owner_payload[i] != other_payload[i]:
                differing.append(i)
        if any(i not in allowed for i in differing):
            raise CheckError("byte_diff_outside_code_fields",
                             f"draw {k}: bytes differ outside the code fields: "
                             f"{[i for i in differing if i not in allowed][:8]}")
        if not differing:
            raise CheckError("owner_identity_missing",
                             f"draw {k}: both copies are byte-identical, the draw carries no identity")

        # owner materialisation: the refresh the server builds for the drawer names the cards
        owner_ref = _hand_refresh_after(seats[owner_seat], fa.seq if owner_seat == 0 else fb.seq, player)
        other_ref = _hand_refresh_after(seats[other_seat], fb.seq if owner_seat == 0 else fa.seq, player)
        if owner_ref is None:
            raise CheckError("hand_refresh_missing", f"draw {k}: no hand refresh reached the owner")
        if other_ref is None:
            raise CheckError("hand_refresh_missing", f"draw {k}: no hand refresh reached the other seat")
        owner_upd = parse_update_data(owner_ref.payload)
        other_upd = parse_update_data(other_ref.payload)
        owner_refresh_codes = [query_code(c) for c in owner_upd.cards]
        other_refresh_codes = [query_code(c) for c in other_upd.cards]
        if any(c is None for c in owner_refresh_codes):
            raise CheckError("owner_refresh_mismatch",
                             f"draw {k}: the owner's hand refresh has a card without QUERY_CODE")
        if any(owner_refresh_codes.count(c) < n for c, n in _codes_multiset(owner.codes).items()):
            raise CheckError("owner_refresh_mismatch",
                             f"draw {k}: owner refresh codes {owner_refresh_codes} do not contain the "
                             f"drawn cards {owner.codes}")
        if any(c is not None for c in other_refresh_codes):
            raise CheckError("private_refresh_leak",
                             f"draw {k}: the other seat's refresh carries QUERY_CODE "
                             f"{[c for c in other_refresh_codes if c]}")
        if not any(QUERY_POSITION in c["fields"] for c in other_upd.cards):
            raise CheckError("private_refresh_leak",
                             f"draw {k}: the other seat's refresh dropped the public position fields")

        # the drawn identity is the seat's own submission (its CTOS_UPDATE_DECK bytes)
        deck = _codes_multiset(facts[owner_seat]["submitted_codes"])
        drawn = _codes_multiset(owner.codes)
        missing = {c: n for c, n in drawn.items() if deck.get(c, 0) < n}
        if missing:
            raise CheckError("owner_code_not_in_submitted_deck",
                             f"draw {k}: seat {owner_seat} drew codes absent from its own submission: {missing}")

        pairs.append({
            "ordinal": k,
            "player": player,
            "owner_seat": owner_seat,
            "other_seat": other_seat,
            "count": len(owner.cards),
            "owner_codes": list(owner.codes),
            "owner_positions": [p for _, p in owner.cards],
            "other_codes_all_zero": True,
            "payload_len": len(owner_payload),
            "payload_sha256_owner": hashlib.sha256(owner_payload).hexdigest(),
            "payload_sha256_other": hashlib.sha256(other_payload).hexdigest(),
            "differing_offsets": differing,
            "byte_diff_inside_code_fields_only": True,
            "owner_refresh": {"present": True, "codes": owner_refresh_codes,
                              "fields_per_card": [query_flags(c) for c in owner_upd.cards]},
            "other_refresh": {"present": True, "has_query_code": False,
                              "fields_per_card": [query_flags(c) for c in other_upd.cards]},
            "owner_codes_in_submitted_deck": True,
        })

    players_seen = sorted({p["player"] for p in pairs})
    if players_seen != [0, 1]:
        raise CheckError("identity_direction_missing",
                         f"the capture needs both directions (owner seat 0 and 1), saw players {players_seen}")
    required = expected.get("identity_pairs_min", 2)
    if len(pairs) < required:
        raise CheckError("identity_pairs_missing", f"{len(pairs)} draw pairs, expected at least {required}")

    # second identity class: the seat's own extra deck, delivered only to that seat
    extras = extra_deck_identity(seats, facts)
    for s, e in extras.items():
        if not e["own_extra_received"]:
            raise CheckError("extra_identity_missing", f"seat {s} never received its own extra deck")
        if e["matches_submitted_extra"] is not True:
            raise CheckError("extra_identity_mismatch",
                             f"seat {s}: the extra deck the server sent is not the one it submitted")
        if e["other_seat_extra_identities_in_this_stream"]:
            raise CheckError("identity_leak",
                             f"seat {s} received {e['other_seat_extra_identities_in_this_stream']} "
                             f"extra-deck identities that belong to the other seat")

    coverage: dict[str, str] = {}
    all_games = inbound_game(seats[0]) + inbound_game(seats[1])
    by_type: dict[int, int] = {}
    for f in all_games:
        by_type[f.payload[0]] = by_type.get(f.payload[0], 0) + 1
    for t, name in sorted(COVERAGE_CLASSES.items(), key=lambda kv: kv[1]):
        coverage[name] = f"present({by_type[t]})" if t in by_type else "absent"
    required_classes = expected.get("required_classes", ["START", "DRAW", "UPDATE_DATA"])
    missing_classes = [c for c in required_classes if coverage.get(c, "absent") == "absent"]
    if missing_classes:
        raise CheckError("required_class_missing", f"no captured message of class {missing_classes}")

    return {
        "schema": "native-capture-receipt/1",
        "backend": "edopro-multirole",
        "seats": [{k: v for k, v in facts[s].items() if k != "submitted_codes"} for s in (0, 1)],
        "room": room,
        "draws": pairs,
        "counts": {
            "frames_in": {str(s): facts[s]["frames_in"] for s in (0, 1)},
            "frames_out": {str(s): facts[s]["frames_out"] for s in (0, 1)},
            "game_msgs_in": {str(s): facts[s]["game_msgs"] for s in (0, 1)},
            "draw_pairs": len(pairs),
            "identity_pairs": len(pairs),
            "identity_directions": players_seen,
            "code_fields_checked": sum(len(p["differing_offsets"]) for p in pairs),
        },
        "extras": {str(k): v for k, v in extras.items()},
        "coverage": coverage,
    }

