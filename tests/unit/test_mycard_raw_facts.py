"""Raw MyCard fact decoder: one decode test per covered message type (ADR 0013 v2, step 2).

Fixtures are the paired writer messages under `tests/fixtures/backend/mycard/` (`*.bin` = the old MyCard bytes,
`*.json` = `mycard_fields`, the writer's own field values). Types without a fixture are built here byte by byte
from the same writers, with the writer cited; the decoder is written from those writers, never from
`mycard/legacy.py`.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.mycard import raw_facts as RF

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/backend/mycard"


def _bin(name: str) -> bytes:
    return (FIX / f"{name}.bin").read_bytes()


def _meta(name: str) -> dict:
    return json.loads((FIX / f"{name}.json").read_text())


def _info(con: int, loc: int, seq: int, pos: int) -> int:
    return con | (loc << 8) | (seq << 16) | (pos << 24)


def _slice(name: str) -> dict:
    return _meta(name)["mycard_fields"]["loc"]


# --- fixtures: the paired writer messages ---------------------------------------------------------------


def test_move_fixture() -> None:
    t, facts = RF.decode(_bin("MOVE"))
    f = _meta("MOVE")["mycard_fields"]
    assert t == C.MSG_MOVE
    assert facts == (
        RF.CardFact(f["code"], f["from"]["controller"], f["from"]["location"], f["from"]["sequence"],
                    f["from"]["position"], "source"),
        RF.CardFact(f["code"], f["to"]["controller"], f["to"]["location"], f["to"]["sequence"],
                    f["to"]["position"], "set"),
    )


@pytest.mark.parametrize("name,msg", [("SET", C.MSG_SET), ("SUMMONING", C.MSG_SUMMONING),
                                     ("SPSUMMONING", C.MSG_SPSUMMONING),
                                     ("FLIPSUMMONING", C.MSG_FLIPSUMMONING)])  # fmt: skip
def test_code_and_location_fixtures(name: str, msg: int) -> None:
    t, facts = RF.decode(_bin(name))
    f = _meta(name)["mycard_fields"]
    assert t == msg
    assert facts == (RF.CardFact(f["code"], f["loc"]["controller"], f["loc"]["location"], f["loc"]["sequence"],
                                 f["loc"]["position"], "set"),)  # fmt: skip


def test_spsummoning_facedown_fixture_keeps_the_written_code() -> None:
    """The as-of core writes the real code; the server redacts it per seat (not this decoder's job)."""
    t, facts = RF.decode(_bin("SPSUMMONING_facedown"))
    f = _meta("SPSUMMONING_facedown")["mycard_fields"]
    assert t == C.MSG_SPSUMMONING
    assert facts[0].code == f["code"] != 0
    assert facts[0].position == f["loc"]["position"] == C.POS_FACEDOWN_DEFENSE


def test_chaining_fixture() -> None:
    t, facts = RF.decode(_bin("CHAINING"))
    f = _meta("CHAINING")["mycard_fields"]
    assert t == C.MSG_CHAINING
    assert facts == (RF.CardFact(f["code"], f["loc"]["controller"], f["loc"]["location"], f["loc"]["sequence"],
                                 f["loc"]["position"], "ref"),)  # fmt: skip


def test_confirm_cards_fixture() -> None:
    t, facts = RF.decode(_bin("CONFIRM_CARDS"))
    f = _meta("CONFIRM_CARDS")["mycard_fields"]
    assert t == C.MSG_CONFIRM_CARDS
    assert facts == tuple(RF.CardFact(c["code"], c["controller"], c["location"], c["sequence"], None)
                          for c in f["cards"])  # fmt: skip


def test_draw_fixture() -> None:
    t, facts = RF.decode(_bin("DRAW"))
    f = _meta("DRAW")["mycard_fields"]
    assert t == C.MSG_DRAW
    assert facts == (RF.CardFact(f["cards"][0]["code"], f["player"], C.LOCATION_HAND, None, C.POS_FACEDOWN, "code"),)


@pytest.mark.parametrize("name,msg,loc", [("SHUFFLE_HAND", C.MSG_SHUFFLE_HAND, C.LOCATION_HAND),
                                          ("SHUFFLE_EXTRA", C.MSG_SHUFFLE_EXTRA, C.LOCATION_EXTRA)])  # fmt: skip
def test_shuffle_list_fixtures(name: str, msg: int, loc: int) -> None:
    t, facts = RF.decode(_bin(name))
    f = _meta(name)["mycard_fields"]
    assert t == msg
    assert facts[0] == RF.CardFact(0, f["player"], loc, None, None, "shuffle")
    assert facts[1:] == tuple(RF.CardFact(code, f["player"], loc, None, None, "code") for code in f["codes"])


def test_card_hint_fixture_names_the_slot_only() -> None:
    t, facts = RF.decode(_bin("CARD_HINT"))
    f = _meta("CARD_HINT")["mycard_fields"]
    assert t == C.MSG_CARD_HINT
    assert facts == (RF.CardFact(0, f["loc"]["controller"], f["loc"]["location"], f["loc"]["sequence"],
                                 f["loc"]["position"], "ref"),)  # fmt: skip


def test_deck_top_fixture_is_a_code_without_a_slot() -> None:
    t, facts = RF.decode(_bin("DECK_TOP"))
    f = _meta("DECK_TOP")["mycard_fields"]
    assert t == C.MSG_DECK_TOP
    assert facts == (RF.CardFact(f["code"], f["player"], C.LOCATION_DECK, None,
                                 C.POS_FACEUP_DEFENSE if f["face_up_bit"] else None, "code"),)  # fmt: skip


def test_sort_card_fixture() -> None:
    t, facts = RF.decode(_bin("SORT_CARD"))
    f = _meta("SORT_CARD")["mycard_fields"]
    assert t == C.MSG_SORT_CARD
    assert facts == tuple(RF.CardFact(c["code"], c["controller"], c["location"], c["sequence"], None, "code")
                          for c in f["cards"])  # fmt: skip


def test_announce_card_fixture_is_the_pool() -> None:
    t, facts = RF.decode(_bin("ANNOUNCE_CARD"))
    f = _meta("ANNOUNCE_CARD")["mycard_fields"]
    assert t == C.MSG_ANNOUNCE_CARD
    assert facts == tuple(RF.CardFact(code, None, None, None, None, "code") for code in f["opcodes"])


def test_select_option_fixture_has_no_card_facts() -> None:
    t, facts = RF.decode(_bin("SELECT_OPTION"))
    assert t == C.MSG_SELECT_OPTION
    assert facts == ()


def test_select_yesno_fixture_has_no_card_facts() -> None:
    t, facts = RF.decode(_bin("SELECT_YESNO"))
    assert t == C.MSG_SELECT_YESNO
    assert facts == ()


# --- hand-built frames for the types without a fixture --------------------------------------------------


def test_swap_exchanges_the_two_slots() -> None:
    # field.cpp:443-447: card1 code u32, info1 u32, card2 code u32, info2 u32; `swap_card` gives card1 card2's
    # slot and card2 card1's (field.cpp:405-420), so slot1 now holds code2 and slot2 code1
    raw = bytes([C.MSG_SWAP]) + struct.pack("<IIII", 111, _info(0, C.LOCATION_MZONE, 0, 1),
                                            222, _info(1, C.LOCATION_MZONE, 0, 4))  # fmt: skip
    t, facts = RF.decode(raw)
    assert t == C.MSG_SWAP
    assert facts == (RF.CardFact(222, 0, C.LOCATION_MZONE, 0, 1, "set"),
                     RF.CardFact(111, 1, C.LOCATION_MZONE, 0, 4, "set"))  # fmt: skip


def test_pos_change_carries_code_and_new_position() -> None:
    # operations.cpp:4897-4903: code u32, con u8, loc u8, seq u8, previous position u8, position u8
    raw = bytes([C.MSG_POS_CHANGE]) + struct.pack("<IBBBB", 333, 1, C.LOCATION_MZONE, 2, 5) + bytes([8])
    t, facts = RF.decode(raw)
    assert t == C.MSG_POS_CHANGE
    assert facts == (RF.CardFact(333, 1, C.LOCATION_MZONE, 2, 8),)


def test_select_card_lists_the_options() -> None:
    # playerop.cpp:258-270: player u8, cancelable u8, min u8, max u8, count u8, count*(code u32, info u32)
    raw = bytearray([C.MSG_SELECT_CARD, 0, 1, 1, 1, 2])
    raw += struct.pack("<II", 423706, _info(0, C.LOCATION_MZONE, 0, 1))
    raw += struct.pack("<II", 0, _info(1, C.LOCATION_MZONE, 0, 8))  # the server zeroed the opponent's code
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_CARD
    assert facts == (RF.CardFact(423706, 0, C.LOCATION_MZONE, 0, 1, "code"),
                     RF.CardFact(0, 1, C.LOCATION_MZONE, 0, 8, "code"))  # fmt: skip


def test_select_chain_lists_the_links() -> None:
    # playerop.cpp:354-381: player, count, spe, hint u32, hint u32, count*(mode u8, forced u8, code u32,
    # info u32, description u32)
    raw = bytearray([C.MSG_SELECT_CHAIN, 1, 1, 0]) + struct.pack("<II", 0, 0)
    raw += bytes([0, 0]) + struct.pack("<III", 59080, _info(1, C.LOCATION_SZONE, 0, 5), 0)
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_CHAIN
    assert facts == (RF.CardFact(59080, 1, C.LOCATION_SZONE, 0, 5, "code"),)


def test_select_idlecmd_lists_masks_the_field_only_bit() -> None:
    # playerop.cpp:85-155: player u8, five lists (n u8 + n*(code u32, con u8, loc u8, seq u8)), the
    # activatable list (code u32 with bit 31 = field-only, con u8, loc u8, seq u8, description u32),
    # to_bp u8, to_ep u8, can_shuffle u8
    raw = bytearray([C.MSG_SELECT_IDLECMD, 0])
    raw += bytes([1]) + struct.pack("<IBBB", 423706, 0, C.LOCATION_HAND, 0)  # summonable
    for _ in range(4):
        raw += bytes([0])
    raw += bytes([1]) + struct.pack("<IBBB", 0x80000000 | 59080, 0, C.LOCATION_SZONE, 1) + struct.pack("<I", 0)
    raw += bytes([0, 0, 1])
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_IDLECMD
    assert facts == (RF.CardFact(423706, 0, C.LOCATION_HAND, 0, None, "code"),
                     RF.CardFact(59080, 0, C.LOCATION_SZONE, 1, None, "code"))  # fmt: skip


def test_select_battlecmd_lists_activations_and_attacks() -> None:
    # playerop.cpp:33-64: player u8, n u8, n*(code u32, con u8, loc u8, seq u8, description u32),
    # n u8, n*(code u32, con u8, loc u8, seq u8, direct u8), to_m2 u8, to_ep u8
    raw = bytearray([C.MSG_SELECT_BATTLECMD, 0, 1]) + struct.pack("<IBBB", 59080, 0, C.LOCATION_SZONE, 1)
    raw += struct.pack("<I", 0)
    raw += bytes([1]) + struct.pack("<IBBBB", 423706, 0, C.LOCATION_MZONE, 0, 1)
    raw += bytes([0, 1])
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_BATTLECMD
    assert facts == (RF.CardFact(59080, 0, C.LOCATION_SZONE, 1, None, "code"),
                     RF.CardFact(423706, 0, C.LOCATION_MZONE, 0, None, "code"))  # fmt: skip


def test_select_tribute_lists_release_parameters() -> None:
    # playerop.cpp:534-545: player, cancelable, min, max, count, count*(code u32, con u8, loc u8, seq u8, param)
    raw = bytearray([C.MSG_SELECT_TRIBUTE, 0, 0, 1, 2, 1])
    raw += struct.pack("<IBBBB", 423706, 0, C.LOCATION_MZONE, 1, 1)
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_TRIBUTE
    assert facts == (RF.CardFact(423706, 0, C.LOCATION_MZONE, 1, None, "code"),)


def test_select_sum_lists_must_and_selectable() -> None:
    # playerop.cpp:661-690: mode u8, player u8, acc u32, min u8, max u8, count u8,
    # count*(code u32, con u8, loc u8, seq u8, sum u32), count u8, count*(same)
    raw = bytearray([C.MSG_SELECT_SUM, 0, 0]) + struct.pack("<IBB", 8, 1, 1)
    raw += bytes([1]) + struct.pack("<IBBBI", 111, 0, C.LOCATION_MZONE, 0, 8)
    raw += bytes([1]) + struct.pack("<IBBBI", 222, 1, C.LOCATION_HAND, 0, 4)
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_SUM
    assert facts == (RF.CardFact(111, 0, C.LOCATION_MZONE, 0, None, "code"),
                     RF.CardFact(222, 1, C.LOCATION_HAND, 0, None, "code"))  # fmt: skip


def test_select_unselect_card_lists_both_groups() -> None:
    # playerop.cpp:301-320: player, finishable, cancelable, min, max, count, count*(code u32, info u32),
    # count, count*(code u32, info u32)
    raw = bytearray([C.MSG_SELECT_UNSELECT_CARD, 1, 1, 1, 0, 1, 1])
    raw += struct.pack("<II", 333, _info(1, C.LOCATION_MZONE, 0, 1))
    raw += bytes([1]) + struct.pack("<II", 0, _info(0, C.LOCATION_MZONE, 1, 1))
    t, facts = RF.decode(bytes(raw))
    assert t == C.MSG_SELECT_UNSELECT_CARD
    assert facts == (RF.CardFact(333, 1, C.LOCATION_MZONE, 0, 1, "code"),
                     RF.CardFact(0, 0, C.LOCATION_MZONE, 1, 1, "code"))  # fmt: skip


def test_become_target_names_slots_without_codes() -> None:
    # operations.cpp:87-89: count u8, count * info u32
    raw = bytes([C.MSG_BECOME_TARGET, 2]) + struct.pack("<II", _info(0, C.LOCATION_MZONE, 0, 1),
                                                        _info(1, C.LOCATION_MZONE, 1, 1))  # fmt: skip
    t, facts = RF.decode(raw)
    assert t == C.MSG_BECOME_TARGET
    assert facts == (RF.CardFact(0, 0, C.LOCATION_MZONE, 0, 1, "ref"),
                     RF.CardFact(0, 1, C.LOCATION_MZONE, 1, 1, "ref"))  # fmt: skip


@pytest.mark.parametrize("msg", [C.MSG_CARD_TARGET, C.MSG_EQUIP])
def test_target_and_equip_name_two_slots_without_codes(msg: int) -> None:
    raw = bytes([msg]) + struct.pack("<II", _info(0, C.LOCATION_SZONE, 0, 5), _info(0, C.LOCATION_MZONE, 1, 1))
    t, facts = RF.decode(raw)
    assert t == msg
    assert facts == (RF.CardFact(0, 0, C.LOCATION_SZONE, 0, 5, "ref"),
                     RF.CardFact(0, 0, C.LOCATION_MZONE, 1, 1, "ref"))  # fmt: skip


def test_announce_number_has_no_codes() -> None:
    # playerop.cpp:1039-1042: player u8, count u8, count * number u32
    raw = bytes([C.MSG_ANNOUNCE_NUMBER, 0, 2]) + struct.pack("<II", 1, 3)
    t, facts = RF.decode(raw)
    assert t == C.MSG_ANNOUNCE_NUMBER
    assert facts == ()


def test_overlay_location_keeps_the_overlay_bit() -> None:
    """A move of an xyz material names the host slot plus LOCATION_OVERLAY (card.cpp:389-395)."""
    raw = bytes([C.MSG_MOVE]) + struct.pack("<IIII", 444, _info(0, C.LOCATION_MZONE, 0, 1),
                                            _info(0, C.LOCATION_MZONE | C.LOCATION_OVERLAY, 0, 2), 0)  # fmt: skip
    _, facts = RF.decode(raw)
    assert facts[1].location & C.LOCATION_OVERLAY
    assert facts[1].position == 2  # the overlay index


# --- refusals ----------------------------------------------------------------------------------------------


def test_truncated_frame_raises() -> None:
    raw = _bin("MOVE")
    with pytest.raises(RF.RawFactError):
        RF.decode(raw[:-1])


def test_trailing_byte_raises() -> None:
    raw = _bin("MOVE") + b"\x00"
    with pytest.raises(RF.RawFactError):
        RF.decode(raw)


@pytest.mark.parametrize("raw", [bytes([C.MSG_SORT_CHAIN]), bytes([C.MSG_TAG_SWAP]),
                                 bytes([C.MSG_REFRESH_DECK, 0]), bytes([C.MSG_UNEQUIP]) + b"\0" * 4])  # fmt: skip
def test_types_without_a_writer_raise(raw: bytes) -> None:
    with pytest.raises(RF.RawFactError):
        RF.decode(raw)


def test_wrong_count_length_raises() -> None:
    """A card list whose count does not match the frame is a writer-length mismatch, not a skip."""
    raw = bytearray([C.MSG_SELECT_TRIBUTE, 0, 0, 1, 2, 2])
    raw += struct.pack("<IBBBB", 423706, 0, C.LOCATION_MZONE, 1, 1)  # only one row for a count of two
    with pytest.raises(RF.RawFactError):
        RF.decode(bytes(raw))


def test_host_packets_are_verified() -> None:
    assert RF.host_packet(b"\x03") == "MSG_WAITING"
    assert RF.host_packet(bytes([C.MSG_START]) + b"\0" * 18) == "MSG_START"
    with pytest.raises(RF.RawFactError):
        RF.host_packet(bytes([C.MSG_START]) + b"\0" * 5)
    update_data = bytes([C.MSG_UPDATE_DATA, 0, C.LOCATION_MZONE]) + struct.pack("<IIII", 16, 0x1, 1, 2)
    assert RF.host_packet(update_data) == "MSG_UPDATE_DATA"
    with pytest.raises(RF.RawFactError):
        RF.host_packet(update_data[:-1])
