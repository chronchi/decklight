"""Independent, struct-only packer for the hand-derived fixture field tables (ADR 0013 §7.5 source 2).

The fixture `.json` files hold the field values read off the two writers. This module re-packs the
`edopro_fields` table into our canonical layout (`third_party/ygopro-core`). It imports `struct`
only, so an expectation can never be produced by `legacy.translate` or `reencode.recode_one`; the
layout gate asserts `pack(table).hex() == table["expected_hex"]` and that the re-encoder agrees.

Layouts (EDOPro writer lines are named per fixture in `writer_note`):
- loc_info is `con u8, loc u8, seq u32, pos u32` (10 B);
- counts that MyCard writes as u8 are u32 here (draw, shuffle, confirm, chaining count);
- sequences in confirm lists are u32.
"""

from __future__ import annotations

import struct

PACKER = "tests/fixtures/backend/pack_expected.py:pack"


def _u8(v: int) -> bytes:
    return struct.pack("<B", int(v))


def _u16(v: int) -> bytes:
    return struct.pack("<H", int(v))


def _u32(v: int) -> bytes:
    return struct.pack("<I", int(v))


def _u64(v: int) -> bytes:
    return struct.pack("<Q", int(v))


def _loc(row) -> bytes:
    if row is None:  # the all-zero sentinel and a direct attack's empty target
        return bytes(10)
    return _u8(row["controller"]) + _u8(row["location"]) + _u32(row["sequence"]) + _u32(row["position"])


def _loc_seq8(row) -> bytes:
    """`code u32, con u8, loc u8, seq u8` rows (old packed location without a position)."""
    return _u32(row["code"]) + _u8(row["controller"]) + _u8(row["location"]) + _u8(row["sequence"])


def _loc_seq32(row) -> bytes:
    return _u32(row["code"]) + _u8(row["controller"]) + _u8(row["location"]) + _u32(row["sequence"])


def _pack_draw(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + b"".join(
        _u32(c["code"]) + _u32(c["position"]) for c in f["cards"]
    )


def _pack_deck_top(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + _u32(f["code"]) + _u32(f["position"])


def _pack_type_only(e: dict) -> bytes:
    return _u8(e["type"])


def _pack_shuffle(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + b"".join(_u32(c) for c in f["codes"])


def _pack_swap_grave_deck(e: dict) -> bytes:
    f = e["edopro_fields"]
    mask = bytes.fromhex(f["mask"])
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["extra_count"]) + _u32(len(mask)) + mask


def _pack_confirm(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(_loc_seq32(c) for c in f["cards"])
    return _u8(e["type"]) + _u8(f["viewer"]) + _u32(f["count"]) + rows


def _pack_shuffle_set_card(e: dict) -> bytes:
    f = e["edopro_fields"]
    out = _u8(e["type"]) + _u8(f["location"]) + _u8(f["count"])
    for row in f["old"] + f["overlay_hosts"]:
        out += _loc(row)
    return out


def _pack_lpupdate(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["lp"])


def _pack_move(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u32(f["code"]) + _loc(f["from"]) + _loc(f["to"]) + _u32(f["reason"])


def _pack_code_loc(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u32(f["code"]) + _loc(f["loc"])


def _pack_attack(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _loc(f["attacker"]) + _loc(f["target"])


def _pack_chaining(e: dict) -> bytes:
    f = e["edopro_fields"]
    # processor.cpp:4068-4075: cc u8, cl u8, (2 bytes padding), tseq u32, desc u64, count u32.
    return (
        _u8(e["type"])
        + _u32(f["code"])
        + _loc(f["loc"])
        + _u8(f["controller"])
        + _u8(f["location"])
        + _u32(f["sequence"])
        + _u64(f["desc"])
        + _u32(f["chain_count"])
    )


def _pack_hint(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["hint_type"]) + _u8(f["player"]) + _u64(f["desc"])


def _pack_card_hint(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _loc(f["loc"]) + _u8(f["kind"]) + _u64(f["desc"])


def _pack_player_hint(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u8(f["kind"]) + _u64(f["desc"])


def _pack_confirm_cards(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(_loc_seq32(c) for c in f["cards"])
    return _u8(e["type"]) + _u8(f["viewer"]) + _u32(f["count"]) + rows


# --- the six recorded-wire selects (ADR 0013 §10.1 select-independent subphase) ------------------


def _pack_select_yesno(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u64(f["description"])


def _pack_select_option(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(_u64(x) for x in f["options"])
    return _u8(e["type"]) + _u8(f["player"]) + _u8(f["count"]) + rows


def _pack_announce_race(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u8(f["count"]) + _u64(f["available"])


def _pack_announce_card(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(_u64(x) for x in f["opcodes"])
    return _u8(e["type"]) + _u8(f["player"]) + _u8(f["count"]) + rows


def _pack_announce_number(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(_u64(x) for x in f["options"])
    return _u8(e["type"]) + _u8(f["player"]) + _u8(f["count"]) + rows


def _pack_sort_card(e: dict) -> bytes:
    f = e["edopro_fields"]
    # third_party/ygopro-core/playerop.cpp: count u32, then code u32, con u8, loc u32, seq u32.
    rows = b"".join(
        _u32(c["code"]) + _u8(c["controller"]) + _u32(c["location"]) + _u32(c["sequence"])
        for c in f["cards"]
    )
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + rows


_PACKERS = {
    1: _pack_type_only,  # RETRY
    2: _pack_hint,  # HINT
    31: _pack_confirm_cards,  # CONFIRM_CARDS
    33: _pack_shuffle,  # SHUFFLE_HAND
    35: _pack_swap_grave_deck,  # SWAP_GRAVE_DECK
    36: _pack_shuffle_set_card,  # SHUFFLE_SET_CARD
    37: _pack_type_only,  # REVERSE_DECK
    38: _pack_deck_top,  # DECK_TOP
    39: _pack_shuffle,  # SHUFFLE_EXTRA
    42: _pack_confirm,  # CONFIRM_EXTRATOP
    50: _pack_move,  # MOVE
    54: _pack_code_loc,  # SET
    60: _pack_code_loc,  # SUMMONING
    62: _pack_code_loc,  # SPSUMMONING
    64: _pack_code_loc,  # FLIPSUMMONING
    70: _pack_chaining,  # CHAINING
    90: _pack_draw,  # DRAW
    94: _pack_lpupdate,  # LPUPDATE
    110: _pack_attack,  # ATTACK
    160: _pack_card_hint,  # CARD_HINT
    165: _pack_player_hint,  # PLAYER_HINT
    13: _pack_select_yesno,  # SELECT_YESNO
    14: _pack_select_option,  # SELECT_OPTION
    25: _pack_sort_card,  # SORT_CARD
    140: _pack_announce_race,  # ANNOUNCE_RACE
    142: _pack_announce_card,  # ANNOUNCE_CARD
    143: _pack_announce_number,  # ANNOUNCE_NUMBER
}


def supported() -> set[int]:
    return set(_PACKERS)


def pack(table: dict) -> bytes:
    """Pack one fixture's hand-derived `edopro_fields` table into canonical bytes."""
    t = table["type"]
    try:
        fn = _PACKERS[t]
    except KeyError:
        raise ValueError(f"no hand packer for fixture type {t}") from None
    out = fn(table)
    if out[0] != t:
        raise ValueError(f"packer changed type {t} to {out[0]}")
    return out
