"""ADR 0013 §10.1 select-independent subphase: six recorded-wire selects, no introspection.

ANNOUNCE_CARD, ANNOUNCE_NUMBER, ANNOUNCE_RACE, SELECT_OPTION, SELECT_YESNO and SORT_CARD carry no
hidden card list. Their canonical encoding is fully determined by the recorded message, so they are
verified on the unpatched MyCard oracle without `query_select_info`. The byte oracle is the
struct-only hand packer (`pack_expected.py`), built from the MyCard and EDOPro writer lines; the
semantic oracle is `engine.messages.parse_one` against the hand-derived truth table. The nine
card-list selects stay pending and are not exercised here.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.mycard import reencode

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "backend"
MCARD = FIX / "mycard"
MANIFEST = json.loads((FIX / "manifest.json").read_text())
CAPTURE = json.loads((MCARD / "capture.json").read_text())

sys.path.insert(0, str(FIX))
import pack_expected  # struct-only hand packer

INDEPENDENT = {
    "ANNOUNCE_CARD": C.MSG_ANNOUNCE_CARD,
    "ANNOUNCE_NUMBER": C.MSG_ANNOUNCE_NUMBER,
    "ANNOUNCE_RACE": C.MSG_ANNOUNCE_RACE,
    "SELECT_OPTION": C.MSG_SELECT_OPTION,
    "SELECT_YESNO": C.MSG_SELECT_YESNO,
    "SORT_CARD": C.MSG_SORT_CARD,
}
ROWS = {
    "ANNOUNCE_CARD": "MSG_ANNOUNCE_CARD",
    "ANNOUNCE_NUMBER": "MSG_ANNOUNCE_NUMBER",
    "ANNOUNCE_RACE": "MSG_ANNOUNCE_RACE",
    "SELECT_OPTION": "MSG_SELECT_OPTION",
    "SELECT_YESNO": "MSG_SELECT_YESNO",
    "SORT_CARD": "MSG_SORT_CARD",
}


def _json(name: str) -> dict:
    return json.loads((MCARD / f"{name}.json").read_text())


def _raw(name: str) -> bytes:
    return (MCARD / f"{name}.bin").read_bytes()


@pytest.mark.parametrize("fixture", sorted(INDEPENDENT))
def test_recorded_bytes_match_the_independent_hand_packer(fixture: str):
    expected = _json(fixture)
    raw = _raw(fixture)
    assert INDEPENDENT[fixture] == raw[0] == expected["type"]
    assert len(raw) == expected["mycard_length"]
    assert reencode.message_length(raw) == len(raw)

    hand = pack_expected.pack(expected)
    assert hand.hex() == expected["expected_hex"]
    t = INDEPENDENT[fixture]
    f = expected["mycard_fields"]
    widened = (
        4 if t in (C.MSG_SELECT_YESNO, C.MSG_ANNOUNCE_RACE)
        else 4 * f["count"] if t in (C.MSG_SELECT_OPTION, C.MSG_ANNOUNCE_CARD, C.MSG_ANNOUNCE_NUMBER)
        else 6 * f["count"] + 3  # SORT_CARD: count u8 -> u32 plus loc/seq u8 -> u32 per card
    )  # fmt: skip
    assert len(hand) == len(raw) + widened

    got = reencode.recode_one(raw)
    assert got == hand
    assert got.hex() == expected["expected_hex"]


@pytest.mark.parametrize("fixture", sorted(INDEPENDENT))
def test_canonical_semantics_match_the_hand_derived_truth(fixture: str):
    truth = json.loads((MCARD / f"{fixture}.truth.json").read_text())
    canonical = reencode.recode_one(_raw(fixture))
    msg = M.parse_one(canonical)
    assert type(msg) is not M.Message
    assert msg.type == truth["fields"]["type"] == INDEPENDENT[fixture]
    for key, value in truth["fields"].items():
        if key == "type":
            continue
        got = getattr(msg, key)
        if key == "cards":
            got = [
                {"code": c.code, "controller": c.controller, "location": c.location, "sequence": c.sequence}
                for c in got
            ]
        assert got == value, f"{fixture}.{key}"


def test_the_independent_set_is_exactly_the_six_recorded_wire_rows():
    assert reencode.SELECT_INDEPENDENT == frozenset(INDEPENDENT.values())
    assert reencode.SELECT_REMAINING == reencode.SELECT_TYPES - reencode.SELECT_INDEPENDENT
    for fixture, row_name in ROWS.items():
        row = MANIFEST["select"][row_name]
        assert row["status"] == "verified"
        assert row["requires"] == "select_independent"
        assert row["fixtures"] == [fixture]
    pending = {
        name for name, row in MANIFEST["select"].items() if name not in ROWS.values()
    }
    assert len(pending) == 9
    assert all(MANIFEST["select"][name]["requires"] == "select_info" for name in pending)


@pytest.mark.parametrize("fixture", sorted(INDEPENDENT))
def test_no_select_info_is_needed_and_none_is_consulted(fixture: str):
    raw = _raw(fixture)
    # A deliberately wrong snapshot must not change a message that carries no card list.
    wrong = {"selectable": [(1, 0x01020304, 0x05)], "unselectable": [], "must": []}
    assert reencode.recode_one(raw, select_info=wrong) == reencode.recode_one(raw)


@pytest.mark.parametrize("fixture", sorted(INDEPENDENT))
def test_malformed_recorded_bytes_fail_loud(fixture: str):
    raw = _raw(fixture)
    with pytest.raises(ValueError, match="walker reads|truncated"):
        reencode.recode_one(raw[:-1])
    with pytest.raises(ValueError, match="walker reads"):
        reencode.recode_one(raw + b"\0")
    if raw[0] in (
        C.MSG_SELECT_OPTION,
        C.MSG_ANNOUNCE_CARD,
        C.MSG_ANNOUNCE_NUMBER,
        C.MSG_SORT_CARD,
    ):
        bad = bytearray(raw)
        bad[2] = (bad[2] + 1) & 0xFF  # claim one more row than the buffer carries
        with pytest.raises(ValueError, match="walker reads"):
            reencode.recode_one(bytes(bad))


@pytest.mark.parametrize("fixture", sorted(INDEPENDENT))
def test_malformed_canonical_semantics_fail_loud(fixture: str):
    canonical = reencode.recode_one(_raw(fixture))
    with pytest.raises(struct.error):
        M.parse_one(canonical[:-1])
    if INDEPENDENT[fixture] in (
        C.MSG_SELECT_OPTION,
        C.MSG_ANNOUNCE_CARD,
        C.MSG_ANNOUNCE_NUMBER,
    ):
        bad = bytearray(canonical)
        bad[2] += 1  # count now exceeds the payload
        with pytest.raises(struct.error):
            M.parse_one(bytes(bad))
    elif INDEPENDENT[fixture] == C.MSG_SORT_CARD:
        bad = bytearray(canonical)
        bad[2:6] = struct.pack("<I", 3)
        with pytest.raises(struct.error):
            M.parse_one(bytes(bad))


def test_buffer_framing_keeps_the_six_frames():
    raws = [_raw(f) for f in sorted(INDEPENDENT)]
    buf = b"".join(raws)
    framed = reencode.recode_buffer(buf)
    frames = M.split_buffer(framed)
    assert frames == [reencode.recode_one(r) for r in raws]
    assert all(len(f) >= 1 for f in frames)
    assert sum(len(f) + 4 for f in frames) == len(framed)


def test_capture_rows_are_real_writer_output_and_pinned_to_the_oracle():
    assert CAPTURE["mycard_core"]["sha256"] == "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65"
    assert "SELECTS" in CAPTURE.get("scenarios", {})
    for fixture in INDEPENDENT:
        row = CAPTURE["rows"][fixture]
        raw = _raw(fixture)
        buf = bytes.fromhex(row["buffer_hex"])
        assert buf[row["offset"] : row["offset"] + len(raw)] == raw
        assert row["scenario"] == "SELECTS"
        assert row["script"] == "scripts/c5318639.lua"
        assert row["writer"] == _json(fixture)["writer"]
