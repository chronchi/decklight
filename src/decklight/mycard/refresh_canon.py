"""Turn MyCard's native refresh packets into the canonical (EDOPro-layout) refresh packets the visibility
ledger parses (ADR 0013 v2, the stats gap).

What the host sends
-------------------
MyCard's room server answers a refresh with `MSG_UPDATE_DATA` / `MSG_UPDATE_CARD`, built by
`SingleDuel::RefreshMzone`/`RefreshSzone`/`RefreshHand`/`RefreshGrave`/`RefreshExtra`/`RefreshRemoved`/
`RefreshSingle` (`data/cache/mycard/src/build-server-0bce48f4/src/single_duel.cpp:2025-2300`). Each wraps
`query_field_card`/`query_card`, i.e. the as-of core's `card::get_infos`
(`.../src/ocgcore-c87afdda/card.cpp:159-390`), which is **not** EDOPro's layout:

* no per-field headers: a record is `i32 length` (it counts itself, `card.cpp:159,384-390`), `u32 flags`, then
  the values of the flagged fields in a fixed order (`card.cpp:171-358`). `length == 4` is an empty zone
  (`LEN_EMPTY`, `mycard/legacy.py:449`); a hidden record keeps its length and has its body zeroed
  (`single_duel.cpp:2044-2050,2141-2145,2210-2214`), or, for a hidden `MSG_UPDATE_CARD`, is rewritten as a
  16-byte `CODE|POSITION` record with a zero code (`single_duel.cpp:2271-2285`).
* `QUERY_RACE` is 4 bytes (not EDOPro's 8), `QUERY_OWNER` is 4 bytes (not 1), and the flags this core never
  writes (`QUERY_IS_PUBLIC`, `QUERY_IS_HIDDEN`, `QUERY_COVER`, `QUERY_CARDID`) contribute no bytes even when
  the mask keeps them (`card.cpp` has no branch for them).
* `QUERY_POSITION` carries `get_public_info_location()`: `controller | location<<8 | sequence<<16 | pos<<24`
  (`card.cpp:389-419`), so the position is the **high byte**; EDOPro's canonical packet carries the position
  alone. The server strips `POS_REVEAL` from on-field locations before forwarding
  (`single_duel.cpp:2040-2042,2087-2089,2268-2272`), so the converted position never trips the ledger's
  POS_REVEAL refusal.

What the seat's client holds
----------------------------
The host queries with `use_cache = 1` by default (`gframe/single_duel.h` in the ygopro tree: `RefreshMzone`,
`RefreshSzone`, `RefreshHand`, `RefreshGrave`, `RefreshExtra` default `use_cache = 1`), so a field whose value
did not change is not re-sent (`card.cpp:235-296`). The cache is cleared whenever the card's
`get_public_info_location()` changes (`card.cpp:174-182`), so a card that moves, changes sequence or changes
position is sent in full. A real client applies the delta to its card table; the ledger's `_refresh_row`
replaces the row's stats instead (`player_view.py:1307-1360`), so feeding a raw delta would zero every column
the host did not re-send.

`RefreshCanon` therefore applies the delta the same way the client does: for a compact record it re-emits the
fields this seat already holds for that slot, plus the fields the record carries now. Every value it re-emits
was sent by this host to this seat for that slot earlier; none is invented. A record whose code differs from
the slot's last delivered code starts fresh, and an empty or hidden record forgets the slot, so a new card
never inherits a previous card's stats. A moved card is always sent in full (the cache reset above), so a
carry-forward cannot land on the wrong card.

Citation index (all at the pins in `provenance.json`: server `0bce48f4`, core `c87afdda`):
`card.cpp:159` get_infos, `card.cpp:170` header, `card.cpp:171-182` CODE/POSITION and cache reset,
`card.cpp:183-234` first-query field order, `card.cpp:235-296` cached field order, `card.cpp:297-358`
reason/equip/target/overlay/counters/owner/status/scale/link, `card.cpp:383-390` length and flags written,
`single_duel.cpp:2016-2034` WriteUpdateData/RefreshMzone, `:2072-2114` Szone, `:2119-2160` Hand,
`:2161-2186` Grave, `:2188-2222` Extra, `:2224-2253` Removed, `:2255-2300` RefreshSingle.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from decklight.engine import constants as C

LEN_EMPTY = 4  # `query.h` LEN_EMPTY, the bare length of an empty zone (raw_facts.py:523)
LEN_HEADER = 8  # i32 length + u32 flags (card.cpp:169-170)

# The fields the as-of core writes, in the writer's order (card.cpp:171-358), with their native payload.
_ORDER: tuple[tuple[int, str], ...] = (
    (C.QUERY_CODE, "u32"),
    (C.QUERY_POSITION, "packed_position"),
    (C.QUERY_ALIAS, "u32"),
    (C.QUERY_TYPE, "u32"),
    (C.QUERY_LEVEL, "u32"),
    (C.QUERY_RANK, "u32"),
    (C.QUERY_ATTRIBUTE, "u32"),
    (C.QUERY_RACE, "u32"),  # 4 bytes here; EDOPro writes 8
    (C.QUERY_ATTACK, "i32"),
    (C.QUERY_DEFENSE, "i32"),
    (C.QUERY_BASE_ATTACK, "i32"),
    (C.QUERY_BASE_DEFENSE, "i32"),
    (C.QUERY_REASON, "u32"),
    (C.QUERY_REASON_CARD, "info"),  # u32 get_info_location(), no separate count
    (C.QUERY_EQUIP_CARD, "info"),  # u32, the flag is cleared when there is no target
    (C.QUERY_TARGET_CARD, "info_list"),  # u32 count, then u32 info each
    (C.QUERY_OVERLAY_CARD, "u32_list"),  # u32 count, then the material codes
    (C.QUERY_COUNTERS, "u32_list"),  # u32 count, then (type | count<<16)
    (C.QUERY_OWNER, "i32"),  # 4 bytes here; EDOPro writes 1
    (C.QUERY_STATUS, "u32"),
    (C.QUERY_LSCALE, "u32"),
    (C.QUERY_RSCALE, "u32"),
    (C.QUERY_LINK, "link"),  # link, then link marker
)
_WRITTEN_MASK = 0
for _flag, _ in _ORDER:
    _WRITTEN_MASK |= _flag
# Flags the core never writes a payload for (no branch in get_infos); a mask may still carry them.
_IGNORED_MASK = C.QUERY_IS_PUBLIC | C.QUERY_IS_HIDDEN | C.QUERY_COVER | C.QUERY_CARDID

# Native fields whose canonical layout is the same shape (flag, payload size in the canonical record).
_CANON_U32 = (
    C.QUERY_CODE, C.QUERY_POSITION, C.QUERY_ALIAS, C.QUERY_TYPE, C.QUERY_LEVEL, C.QUERY_RANK,
    C.QUERY_ATTRIBUTE, C.QUERY_ATTACK, C.QUERY_DEFENSE, C.QUERY_BASE_ATTACK, C.QUERY_BASE_DEFENSE,
    C.QUERY_REASON, C.QUERY_STATUS, C.QUERY_LSCALE, C.QUERY_RSCALE,
)  # fmt: skip


class RefreshLayoutError(ValueError):
    """A native refresh record whose bytes do not match the as-of writers."""


@dataclass(frozen=True)
class NativeRecord:
    """One `get_infos` record of a native refresh; `values` holds only the flags the record carries."""

    length: int
    flags: int = 0
    values: dict[int, object] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return self.length == LEN_EMPTY

    @property
    def hidden(self) -> bool:
        return not self.empty and (not self.values or int(self.values.get(C.QUERY_CODE, 0)) == 0)

    @property
    def code(self) -> int:
        return 0 if self.hidden else int(self.values[C.QUERY_CODE])


def decode_record(buf: bytes, pos: int) -> tuple[NativeRecord, int]:
    """One native record at `pos`; returns it and the offset after it. Raises on any length mismatch."""
    if pos + 4 > len(buf):
        raise RefreshLayoutError(f"record length at {pos} runs past the {len(buf)}-byte buffer")
    (n,) = struct.unpack_from("<i", buf, pos)
    if n < LEN_EMPTY or pos + n > len(buf):
        raise RefreshLayoutError(f"record at {pos} claims {n} bytes of {len(buf) - pos}")
    if n == LEN_EMPTY:
        return NativeRecord(n), pos + n
    if n < LEN_HEADER:
        raise RefreshLayoutError(f"record at {pos} is {n} bytes, between empty ({LEN_EMPTY}) and header "
                                 f"({LEN_HEADER})")  # fmt: skip
    (flags,) = struct.unpack_from("<I", buf, pos + 4)
    end = pos + n
    q = pos + LEN_HEADER
    unknown = flags & ~_WRITTEN_MASK & ~_IGNORED_MASK
    if unknown:
        raise RefreshLayoutError(f"record at {pos}: flags {unknown:#x} have no writer in core c87afdda")
    if flags == 0:
        # the server zeroes a hidden record's body but keeps its length (single_duel.cpp:2044-2050)
        if any(buf[q:end]):
            raise RefreshLayoutError(f"record at {pos}: a zero flag with a non-zero body")
        return NativeRecord(n, flags, {}), end
    values: dict[int, object] = {}
    for flag, kind in _ORDER:
        if not flags & flag:
            continue
        if kind in ("u32", "i32", "packed_position", "info"):
            if q + 4 > end:
                raise RefreshLayoutError(f"flag {flag:#x} needs 4 bytes at {q}, record ends at {end}")
            if kind == "u32":
                values[flag] = struct.unpack_from("<I", buf, q)[0]
            elif kind == "i32":
                values[flag] = struct.unpack_from("<i", buf, q)[0]
            elif kind == "packed_position":
                values[flag] = struct.unpack_from("<I", buf, q)[0] >> 24
            else:
                values[flag] = struct.unpack_from("<I", buf, q)[0]
            q += 4
        elif kind in ("u32_list", "info_list"):
            if q + 4 > end:
                raise RefreshLayoutError(f"flag {flag:#x} needs a count at {q}, record ends at {end}")
            (count,) = struct.unpack_from("<I", buf, q)
            q += 4
            need = 4 * count  # one u32 per entry, a code or a counter
            if q + need > end:
                raise RefreshLayoutError(f"flag {flag:#x} count {count} needs {need} bytes at {q}, record ends "
                                         f"at {end}")  # fmt: skip
            values[flag] = tuple(struct.unpack_from(f"<{count}I", buf, q)) if count else ()
            q += need
        elif kind == "link":
            if q + 8 > end:
                raise RefreshLayoutError(f"LINK needs 8 bytes at {q}, record ends at {end}")
            values[flag] = struct.unpack_from("<II", buf, q)
            q += 8
        else:  # pragma: no cover - the table above is exhaustive
            raise AssertionError(kind)
    if q != end:
        raise RefreshLayoutError(f"record at {pos}: parsed {q - pos} of {n} bytes (flags {flags:#x}); the "
                                 f"writer's field set does not match this record")  # fmt: skip
    return NativeRecord(n, flags, values), end


def _canonical_record(values: dict[int, object]) -> bytes:
    """One EDOPro-layout `get_infos` record: `u16 size, u32 flag, payload`, then QUERY_END."""
    out = bytearray()
    for flag, kind in _ORDER:
        if flag not in values:
            continue
        v = values[flag]
        if flag in _CANON_U32:
            out += struct.pack("<HIi", 8, flag, int(v)) if flag in (
                C.QUERY_ATTACK, C.QUERY_DEFENSE, C.QUERY_BASE_ATTACK, C.QUERY_BASE_DEFENSE
            ) else struct.pack("<HII", 8, flag, int(v))  # fmt: skip
        elif flag == C.QUERY_RACE:
            out += struct.pack("<HIQ", 12, flag, int(v))
        elif flag == C.QUERY_OWNER:
            out += struct.pack("<HIB", 5, flag, int(v) & 0xFF)
        elif flag == C.QUERY_LINK:
            link, marker = v
            out += struct.pack("<HIII", 12, flag, int(link), int(marker))
        elif flag == C.QUERY_OVERLAY_CARD:
            codes = tuple(int(c) for c in v)
            out += struct.pack("<HII", 8 + 4 * len(codes), flag, len(codes))
            out += struct.pack(f"<{len(codes)}I", *codes) if codes else b""
        elif flag == C.QUERY_COUNTERS:
            items = tuple(int(c) for c in v)
            out += struct.pack("<HII", 8 + 4 * len(items), flag, len(items))
            out += struct.pack(f"<{len(items)}I", *items) if items else b""
        else:
            # REASON_CARD / EQUIP_CARD / TARGET_CARD: a u32 `get_info_location()` here, a 10-byte loc_info in
            # the canonical layout. No host query in the duel path sets these flags, and neither the ledger
            # nor `query.parse_card` reads them, so they are validated above and not emitted.
            continue
    out += struct.pack("<HI", 4, C.QUERY_END)
    return bytes(out)


def _hidden_record(record: NativeRecord) -> bytes:
    """A hidden row stays hidden: a zero code (and the position when the host kept it)."""
    values: dict[int, object] = {C.QUERY_CODE: 0}
    if C.QUERY_POSITION in record.values:
        values[C.QUERY_POSITION] = record.values[C.QUERY_POSITION]
    return _canonical_record(values)


def records(frame: bytes) -> list[tuple[int, int, int, NativeRecord]]:
    """`(controller, location, sequence, record)` rows of one native refresh frame."""
    if not frame:
        raise RefreshLayoutError("empty frame")
    t = frame[0]
    if t == C.MSG_UPDATE_DATA:
        if len(frame) < 3:
            raise RefreshLayoutError(f"UPDATE_DATA frame is {len(frame)} bytes")
        player, loc = frame[1], frame[2]
        if player not in (0, 1):
            raise RefreshLayoutError(f"UPDATE_DATA player {player}")
        out, p, seq = [], 3, 0
        while p < len(frame):
            record, p = decode_record(frame, p)
            out.append((player, loc, seq, record))
            seq += 1
        return out
    if t == C.MSG_UPDATE_CARD:
        if len(frame) < 8:
            raise RefreshLayoutError(f"UPDATE_CARD frame is {len(frame)} bytes")
        player, loc, seq = frame[1], frame[2], frame[3]
        if player not in (0, 1):
            raise RefreshLayoutError(f"UPDATE_CARD player {player}")
        record, end = decode_record(frame, 4)
        if end != len(frame):
            raise RefreshLayoutError(f"UPDATE_CARD record ends at {end}, frame has {len(frame)}")
        return [(player, loc, seq, record)]
    raise ValueError(f"type {t:#x} is not a refresh packet")


class RefreshCanon:
    """Convert one seat's native refresh trail, carrying that seat's client state per slot."""

    def __init__(self) -> None:
        # (controller, location, sequence) -> (code, values); the seat's last delivered row state
        self._rows: dict[tuple[int, int, int], tuple[int, dict[int, object]]] = {}

    def forget(self) -> None:
        """A new duel: drop every carried row."""
        self._rows.clear()

    def convert(self, frame: bytes) -> bytes:
        """A canonical UPDATE_DATA/UPDATE_CARD frame for this seat's native `frame`."""
        rows = records(frame)
        t, player, loc = frame[0], frame[1], frame[2]
        slots: list[bytes | None] = []  # None = the canonical empty-zone marker
        for _player, _loc, seq, record in rows:
            key = (_player, _loc, seq)
            if record.empty or record.hidden:
                self._rows.pop(key, None)
                slots.append(None if record.empty else _hidden_record(record))
                continue
            previous = self._rows.get(key)
            values: dict[int, object] = {}
            if previous is not None and previous[0] == record.code:
                values = dict(previous[1])  # the client's state: re-emit what the host told this seat
            values.update(record.values)
            self._rows[key] = (record.code, values)
            slots.append(_canonical_record(values))
        if t == C.MSG_UPDATE_DATA:
            body = b"".join(b"\x00\x00" if s is None else s for s in slots)
            return bytes([C.MSG_UPDATE_DATA, player, loc]) + struct.pack("<I", len(body)) + body
        body = slots[0] if slots[0] is not None else _canonical_record({C.QUERY_CODE: 0})
        return bytes([C.MSG_UPDATE_CARD, player, loc, rows[0][2]]) + body


def convert_frames(frames: list[bytes]) -> list[bytes]:
    """Convenience for a whole seat trail (one converter, in stream order)."""
    canon = RefreshCanon()
    return [canon.convert(frame) for frame in frames]
