"""Translate a canonical response (`engine.responses.*`) into the exact bytes MyCard's pinned core reads.

This is the narrow ADR 0013 1b.0 mechanism: the input is a select message parsed by
`legacy.parse_select` (message order preserved) and canonical bytes already chosen by
`engine.actions.Decision`; the output is the `set_responseb` buffer. It has no core, query, board or
observation dependency.

The reader is `data/cache/mycard/src/core/playerop.cpp` (pinned oracle `1b949fe5...`); the independent
writer is `data/cache/mycard/src/ygopro/gframe/{event_handler,duelclient,single_duel}.cpp`. Every
response is a fixed 256-byte zero-padded buffer (`duel.cpp:149-150`, `common.h:30`,
`single_duel.cpp:1425-1433`), so `Encoded.payload` is always `SIZE_RETURN_VALUE` bytes even for the
4-byte int32 forms.

Three legal MyCard responses have no canonical `Option` today (idle shuffle, sort keep-order, the
`SELECT_PLACE`/`DISFIELD` count-0 cancel). They are encoded here (bytes are exact) but the action layer
cannot choose them; a caller must not pretend they are canonical actions.

Errors are explicit and never truncate: `ResponseError.reason` is a stable machine-readable label.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from decklight.engine import constants as C
from decklight.engine import messages as M

SIZE_RETURN_VALUE = 256  # `common.h:30`; `set_responseb` copies this many bytes unconditionally
CARD_LIST_TYPE = 2  # `engine.responses.cards`: type 2 = u8 indices
POSITION_BITS = (C.POS_FACEUP_ATTACK, C.POS_FACEDOWN_ATTACK, C.POS_FACEUP_DEFENSE, C.POS_FACEDOWN_DEFENSE)
IDLE_ACTIONS = 9  # SELECT_IDLECMD actions 0..8 (`playerop.cpp:156-173`)
BATTLE_ACTIONS = 4  # SELECT_BATTLECMD actions 0..3 (`playerop.cpp:69-77`)
LOCATION_MZONE, LOCATION_SZONE = C.LOCATION_MZONE, C.LOCATION_SZONE


class ResponseError(ValueError):
    """A canonical response this encoder cannot turn into one exact native response."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason, self.detail = reason, detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


@dataclass(frozen=True)
class Encoded:
    """`native` is the bytes the reader consumes; `payload` is the fixed server buffer."""

    form: str
    native: bytes

    def __post_init__(self) -> None:
        if len(self.native) > SIZE_RETURN_VALUE:
            raise ResponseError("payload_too_long", f"{len(self.native)} > {SIZE_RETURN_VALUE}")

    @property
    def payload(self) -> bytes:
        return self.native.ljust(SIZE_RETURN_VALUE, b"\0")

    def call(self) -> tuple[str, bytes]:
        """The core call this response uses. Always `set_responseb`: the server zeroes a 256-byte buffer."""
        return "set_responseb", self.payload


def _i32(canonical: bytes, form_len: int = 4) -> int:
    if len(canonical) != form_len:
        raise ResponseError("bad_canonical", f"{len(canonical)} bytes, expected {form_len}")
    return struct.unpack("<i", canonical)[0]


def _u32(canonical: bytes) -> int:
    if len(canonical) != 4:
        raise ResponseError("bad_canonical", f"{len(canonical)} bytes, expected 4")
    return struct.unpack("<I", canonical)[0]


def _known(msg: M.Select) -> None:
    if not isinstance(msg, M.Select):
        raise ResponseError("unknown_select", repr(type(msg).__name__))


def _check_cancel(msg: M.Select, allow: bool, reason: str = "bad_cancel") -> None:
    if not allow:
        raise ResponseError(reason, f"{type(msg).__name__} is not cancelable")


def _int32_form(msg: M.Select, value: int) -> tuple[str, bytes]:
    """YESNO/EFFECTYN/OPTION/CHAIN/POSITION/ANNOUNCE_NUMBER/ANNOUNCE_CARD/RPS (4 bytes)."""
    if isinstance(msg, (M.SelectYesNo, M.SelectEffectYn)):
        if value not in (0, 1):
            raise ResponseError("bad_yes_no", f"{value} is not 0/1")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.SelectOption):
        if not 0 <= value < len(msg.options):
            raise ResponseError("bad_option", f"{value} not in 0..{len(msg.options) - 1}")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.SelectChain):
        if value == -1:
            if msg.forced:
                raise ResponseError("bad_cancel", "forced chain cannot pass")
            return "int32", struct.pack("<i", -1)
        if not 0 <= value < len(msg.chains):
            raise ResponseError("bad_chain", f"{value} not in 0..{len(msg.chains) - 1}")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.SelectPosition):
        if value not in POSITION_BITS or not value & msg.positions:
            raise ResponseError("bad_position", f"{value:#x} not offered in {msg.positions:#x}")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.AnnounceNumber):
        if not 0 <= value < len(msg.options):
            raise ResponseError("bad_announce_number", f"{value} not in 0..{len(msg.options) - 1}")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.AnnounceCard):
        if not 0 < value < 1 << 31:
            raise ResponseError("bad_announce_card", f"{value} is not a positive int32 code")
        return "int32", struct.pack("<i", value)
    if isinstance(msg, M.RockPaperScissors):
        if value not in (1, 2, 3):
            raise ResponseError("bad_rps", f"{value} not in 1..3")
        return "int32", struct.pack("<i", value)
    raise ResponseError("unknown_select", type(msg).__name__)


def _command(msg: M.Select, value: int) -> tuple[str, bytes]:
    """SELECT_IDLECMD / SELECT_BATTLECMD: `(index << 16) | action` (`playerop.cpp:69-77,156-173`)."""
    if value < 0:
        raise ResponseError("bad_command", f"{value} is negative")
    action, index = value & 0xFFFF, value >> 16
    if isinstance(msg, M.SelectIdleCmd):
        lists = (
            msg.summonable,
            msg.spsummonable,
            msg.repositionable,
            msg.msetable,
            msg.ssetable,
            msg.activatable,
        )
        if action > IDLE_ACTIONS - 1:
            raise ResponseError("bad_command", f"idle action {action}")
        if action <= 5:
            if index >= len(lists[action]):
                raise ResponseError(
                    "bad_command", f"index {index} >= {len(lists[action])} for action {action}"
                )
        elif index:
            raise ResponseError("bad_command", f"action {action} takes no index, got {index}")
        elif action == 6 and not msg.can_battle_phase:
            raise ResponseError("bad_command", "battle phase not offered")
        elif action == 7 and not msg.can_end_phase:
            raise ResponseError("bad_command", "end phase not offered")
        elif action == 8 and not msg.can_shuffle:
            raise ResponseError("bad_command", "shuffle not offered")
        return "command", struct.pack("<i", value)
    if isinstance(msg, M.SelectBattleCmd):
        lists = (msg.activatable, [a for a, _ in msg.attackable])
        if action > BATTLE_ACTIONS - 1:
            raise ResponseError("bad_command", f"battle action {action}")
        if action <= 1:
            if index >= len(lists[action]):
                raise ResponseError(
                    "bad_command", f"index {index} >= {len(lists[action])} for action {action}"
                )
        elif index:
            raise ResponseError("bad_command", f"action {action} takes no index, got {index}")
        elif action == 2 and not msg.can_main2:
            raise ResponseError("bad_command", "main phase 2 not offered")
        elif action == 3 and not msg.can_end_phase:
            raise ResponseError("bad_command", "end phase not offered")
        return "command", struct.pack("<i", value)
    raise ResponseError("unknown_select", type(msg).__name__)


def _cards(canonical: bytes) -> list[int]:
    """`engine.responses.cards`: `<iI>` type=2, count, then u8 indices."""
    if len(canonical) < 8:
        raise ResponseError("bad_canonical", "card list shorter than 8 bytes")
    kind, n = struct.unpack_from("<iI", canonical)
    if kind != CARD_LIST_TYPE:
        raise ResponseError("bad_canonical", f"card list type {kind}, expected {CARD_LIST_TYPE}")
    if n > 255:
        raise ResponseError("bad_card_count", f"{n} > 255")
    if len(canonical) != 8 + n:
        raise ResponseError("bad_canonical", f"{len(canonical)} bytes for {n} indices")
    return list(canonical[8:])


def _unique_indices(indices: list[int], size: int, reason: str) -> None:
    seen: set[int] = set()
    for i in indices:
        if i >= size:
            raise ResponseError(reason, f"index {i} >= {size}")
        if i in seen:
            raise ResponseError(reason, f"duplicate index {i}")
        seen.add(i)


def _sum_check1(params: list[int], index: int, acc: int, opmin: int) -> bool:
    """Exact copy of MyCard's `select_sum_check1` (`playerop.cpp:633-643`), including `opmin`.

    Our core's check has no `opmin` (`third_party/ygopro-core/playerop.cpp:771-780`), so a pick legal
    there can be a native RETRY; such a case is rejected as `native_sum_check`.
    """
    if acc == 0 or index == len(params):
        return False
    o1, o2 = params[index] & 0xFFFF, params[index] >> 16
    if index == len(params) - 1:
        return (acc == o1 and acc + opmin > o1) or (o2 and acc == o2 and acc + opmin > o2)
    return (acc > o1 and _sum_check1(params, index + 1, acc - o1, min(o1, opmin))) or (
        o2 > 0 and acc > o2 and _sum_check1(params, index + 1, acc - o2, min(o2, opmin))
    )


def _sum_at_least(params: list[int], acc: int) -> bool:
    """MyCard's `max==0` branch (`playerop.cpp:713-750`)."""
    total = hi = 0
    lo = 0x7FFFFFFF
    for p in params:
        o1, o2 = p & 0xFFFF, p >> 16
        ms = o2 if o2 and o2 < o1 else o1
        total += ms
        hi += max(o1, o2)
        lo = min(lo, ms)
    return not (hi < acc or total - lo >= acc)


def _card_set(msg: M.Select, canonical: bytes) -> tuple[str, bytes]:
    """SELECT_CARD / SELECT_TRIBUTE / SELECT_SUM card picks; MyCard has no type header."""
    if canonical == struct.pack("<i", -1):
        if isinstance(msg, M.SelectSum):
            raise ResponseError("bad_cancel", "SELECT_SUM has no cancel")
        _check_cancel(msg, bool(getattr(msg, "cancelable", False)))
        return "card_list", struct.pack("<i", -1)
    indices = _cards(canonical)
    if isinstance(msg, M.SelectCard):
        if not msg.min <= len(indices) <= msg.max:
            raise ResponseError("bad_card_count", f"{len(indices)} not in {msg.min}..{msg.max}")
        _unique_indices(indices, len(msg.cards), "bad_card_index")
        return "card_list", bytes([len(indices), *indices])
    if isinstance(msg, M.SelectTribute):
        if len(indices) > 5:
            raise ResponseError("bad_card_count", f"{len(indices)} tributes > 5")
        if len(indices) > msg.max:
            raise ResponseError("bad_card_count", f"{len(indices)} > max {msg.max}")
        _unique_indices(indices, len(msg.cards), "bad_card_index")
        total = sum(msg.cards[i][1] for i in indices)
        if total < msg.min:
            raise ResponseError("bad_tribute_total", f"release total {total} < min {msg.min}")
        return "card_list", bytes([len(indices), *indices])
    if isinstance(msg, M.SelectSum):
        mcount = len(msg.must)
        if mcount > 255:
            raise ResponseError("bad_card_count", f"{mcount} must cards > 255")
        if len(indices) + mcount > 255:
            raise ResponseError("bad_card_count", f"total {len(indices) + mcount} > 255")
        _unique_indices(indices, len(msg.cards), "bad_card_index")
        params = [p for _, p in msg.must] + [msg.cards[i][1] for i in indices]
        if msg.at_least:
            if not _sum_at_least(params, msg.acc):
                raise ResponseError("native_sum_check", "at-least sum is not valid natively")
        else:
            if not msg.min <= len(indices) <= msg.max:
                raise ResponseError("bad_card_count", f"{len(indices)} not in {msg.min}..{msg.max}")
            if not _sum_check1(params, 0, msg.acc, 0xFFFF):
                raise ResponseError("native_sum_check", "exact sum fails MyCard's opmin check")
        native = bytes([mcount + len(indices)]) + bytes(mcount) + bytes(indices)
        return "sum", native
    raise ResponseError("unknown_select", type(msg).__name__)


def _unselect(msg: M.SelectUnselectCard, canonical: bytes) -> tuple[str, bytes]:
    """`[1, index]` for a pick, int32 -1 for finish/cancel (`playerop.cpp:284-331`)."""
    if len(canonical) == 4 and struct.unpack("<i", canonical)[0] == -1:
        if not (msg.finishable or msg.cancelable):
            raise ResponseError("bad_cancel", "unselect is neither finishable nor cancelable")
        return "unselect", struct.pack("<i", -1)
    if len(canonical) != 8:
        raise ResponseError("bad_canonical", f"unselect has {len(canonical)} bytes")
    kind, index = struct.unpack("<ii", canonical)
    if kind != 1:
        raise ResponseError("bad_unselect", f"list count {kind}, expected 1")
    if not 0 <= index < len(msg.selectable) + len(msg.unselectable):
        raise ResponseError("bad_unselect", f"index {index} out of range")
    if index > 255:
        raise ResponseError("bad_unselect", f"index {index} > 255 (native u8)")
    return "unselect", bytes([1, index])


def _place_count(msg: M.SelectPlace, raw_count: int | None) -> int:
    raw = msg.raw
    has_raw = len(raw) >= 3 and raw[0] == msg.type
    if raw_count is None:
        if not has_raw:
            raise ResponseError("bad_place_count", "raw count unavailable")
        raw_count = raw[2]
    elif has_raw and raw[2] != raw_count:
        raise ResponseError("bad_place_count", f"raw_count {raw_count} != message {raw[2]}")
    if not 0 <= raw_count <= 255:
        raise ResponseError("bad_place_count", f"{raw_count} is not a u8")
    if raw_count and msg.count != raw_count:
        raise ResponseError("bad_place_count", f"message count {msg.count} != raw {raw_count}")
    return raw_count


def _place(msg: M.SelectPlace, canonical: bytes, raw_count: int | None) -> tuple[str, bytes]:
    """Triples of (absolute player, LOCATION_MZONE|SZONE, sequence); count 0 = one zone, cancel allowed."""
    count = _place_count(msg, raw_count)
    n = max(1, count)
    if len(canonical) != 3 * n:
        raise ResponseError("bad_place_count", f"{len(canonical)} bytes for count {count} ({n} zone(s))")
    if 3 * n > SIZE_RETURN_VALUE:
        raise ResponseError("bad_place_count", f"{n} zones do not fit the buffer")
    selected = 0
    for i in range(n):
        p, loc, seq = canonical[3 * i : 3 * i + 3]
        if p not in (0, 1):
            raise ResponseError("bad_place_zone", f"player {p}")
        if loc == 0:  # only the count-0 cancel triple; `count>0` must name a real location
            if count or n != 1 or seq != 0:
                raise ResponseError("bad_place_zone", f"cancel triple {(p, loc, seq)} with count {count}")
            continue
        if loc == LOCATION_MZONE:
            if seq > 6:
                raise ResponseError("bad_place_zone", f"monster zone {seq}")
        elif loc == LOCATION_SZONE:
            if seq > 7:
                raise ResponseError("bad_place_zone", f"spell/trap zone {seq}")
        else:
            raise ResponseError("bad_place_zone", f"location {loc}")
        sel = 0x1 << (seq + (0 if p == msg.player else 16) + (0 if loc == LOCATION_MZONE else 8))
        if sel & msg.flag:
            raise ResponseError("bad_place_flag", f"zone bit {sel:#x} is unavailable")
        if sel & selected:
            raise ResponseError("bad_place_zone", f"duplicate zone bit {sel:#x}")
        selected |= sel
    return "place", bytes(canonical)


def _counter(msg: M.SelectCounter, canonical: bytes) -> tuple[str, bytes]:
    """One little-endian int16 per message card, no count prefix (`playerop.cpp:624-638`)."""
    n = len(msg.cards)
    if n > 128:
        raise ResponseError("bad_counter", f"{n} cards > 128 int16 slots")
    if len(canonical) != 2 * n:
        raise ResponseError("bad_canonical", f"{len(canonical)} bytes for {n} counters")
    counts = struct.unpack(f"<{n}h", canonical)
    for (_, have), got in zip(msg.cards, counts):
        if got < 0 or got > have:
            raise ResponseError("bad_counter", f"{got} not in 0..{have}")
    if sum(counts) != msg.count:
        raise ResponseError("bad_counter", f"total {sum(counts)} != {msg.count}")
    return "counter", canonical


def _sort(msg: M.SortCards, canonical: bytes) -> tuple[str, bytes]:
    """A full rank permutation, or `0xff` keep-order (`playerop.cpp:775-788`)."""
    if msg.type == C.MSG_SORT_CHAIN:
        raise ResponseError("unsupported_sort_chain", "MyCard never writes SORT_CHAIN")
    if canonical == b"\xff":
        return "sort_keep", canonical
    n = len(msg.cards)
    if len(canonical) != n:
        raise ResponseError("bad_sort", f"{len(canonical)} ranks for {n} cards")
    _unique_indices(list(canonical), n, "bad_sort")
    return "sort", canonical


def _announce_race(msg: M.AnnounceRace, canonical: bytes) -> tuple[str, bytes]:
    """`available`/`ivalue[0]` are u32 (`playerop.cpp:808-827`); our canonical packs u64."""
    if len(canonical) != 8:
        raise ResponseError("bad_canonical", f"{len(canonical)} bytes, expected 8")
    value = struct.unpack("<Q", canonical)[0]
    if value >> 32:
        raise ResponseError("race_width", f"{value:#x} does not fit the native u32")
    if value & ~msg.available:
        raise ResponseError("race_bits", f"{value:#x} outside available {msg.available:#x}")
    if value.bit_count() != msg.count:
        raise ResponseError("race_bits", f"{value:#x} has {value.bit_count()} bits, expected {msg.count}")
    return "announce_race", struct.pack("<I", value)


def _announce_attrib(msg: M.AnnounceAttrib, canonical: bytes) -> tuple[str, bytes]:
    value = _u32(canonical)
    if value & ~msg.available:
        raise ResponseError("attrib_bits", f"{value:#x} outside available {msg.available:#x}")
    if value.bit_count() != msg.count:
        raise ResponseError("attrib_bits", f"{value:#x} has {value.bit_count()} bits, expected {msg.count}")
    return "announce_attrib", struct.pack("<I", value)


def encode(msg: M.Select, canonical: bytes, *, raw_count: int | None = None) -> Encoded:
    """Canonical bytes for `msg` -> one exact native response (256-byte `set_responseb` payload).

    `raw_count` is needed only for `SELECT_PLACE`/`DISFIELD`: `legacy.parse_select` maps MyCard's
    `count=0` cancel to 1, so the original count comes from the caller or `msg.raw[2]`.
    """
    _known(msg)
    if isinstance(msg, (M.SelectIdleCmd, M.SelectBattleCmd)):
        form, native = _command(msg, _i32(canonical))
    elif isinstance(msg, M.SelectUnselectCard):
        form, native = _unselect(msg, canonical)
    elif isinstance(msg, M.SelectPlace):
        form, native = _place(msg, canonical, raw_count)
    elif isinstance(msg, (M.SelectCard, M.SelectTribute, M.SelectSum)):
        form, native = _card_set(msg, canonical)
    elif isinstance(msg, M.SelectCounter):
        form, native = _counter(msg, canonical)
    elif isinstance(msg, M.SortCards):
        form, native = _sort(msg, canonical)
    elif isinstance(msg, M.AnnounceRace):
        form, native = _announce_race(msg, canonical)
    elif isinstance(msg, M.AnnounceAttrib):
        form, native = _announce_attrib(msg, canonical)
    else:
        form, native = _int32_form(msg, _i32(canonical))
    return Encoded(form, native)
