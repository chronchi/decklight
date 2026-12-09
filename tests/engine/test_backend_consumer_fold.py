"""ADR 0013 §7.5 source 3: the consumer differential for the standalone slice.

Expectations are hand-derived from the writer field tables and explicit events; the oracle never
imports `legacy.translate`, the production walker or the re-encoder to build them. The recoded
stream is only the input the consumers are given.

Real direct-query truth exists for DRAW (the capture checkpoint). Owner/enumeration truth for
`public_events` and the record-summary parsers is the explicit row list below, with negative
controls that change a canonical location/count and must stop matching it.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from decklight.analysis import events as analysis_events
from decklight.engine import constants as C
from decklight.engine import events as public_events_mod
from decklight.engine import messages as M
from decklight.engine.knowledge import HandMemory
from decklight.mycard import reencode

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "backend"
MCARD = FIX / "mycard"
CAPTURE = json.loads((MCARD / "capture.json").read_text())
MANIFEST = json.loads((FIX / "manifest.json").read_text())


def _json(name: str) -> dict:
    return json.loads((MCARD / f"{name}.json").read_text())


def _u8(v: int) -> bytes:
    return struct.pack("<B", int(v))


def _u32(v: int) -> bytes:
    return struct.pack("<I", int(v))


def _old_loc(con: int, loc: int, seq: int, pos: int) -> bytes:
    return bytes([con, loc, seq, pos])


def _events_of(raw: bytes) -> list:
    return public_events_mod.public_events(
        raw, turn=2, phase=C.PHASE_MAIN1, turn_player=0, chain_open=False, mzone_code=lambda con, seq: 0
    )


# --- HandMemory: DRAW vs the direct MyCard checkpoint ---------------------------------------------


def test_draw_fold_matches_the_direct_query_truth_and_rebuilds_nothing():
    raw = (MCARD / "DRAW.bin").read_bytes()
    truth = _json("DRAW.truth")
    frame = M.split_buffer(reencode.recode_buffer(raw))
    assert len(frame) == 1

    mem = HandMemory()
    assert mem.note(frame[0]) is True
    want = truth["hand"]["0"]
    assert mem.codes[0] == [c["code"] for c in want]
    assert [c["position"] for c in want] == [C.POS_FACEDOWN]
    assert mem.codes[1] == []
    assert mem.known[0] == [False] and mem.slot[0] == [False]  # a private draw pins no opponent slot
    # The direct query at the capture checkpoint has one card in hand 0 and one in hand 1.
    cp = CAPTURE["rows"]["DRAW"]["checkpoint"]
    assert [c["code"] for c in cp["0:2"]] == [c["code"] for c in want]
    assert len(cp["1:2"]) == truth["hand"]["1_size"] == 0  # only player 0's draw is in this buffer
    assert mem.guard((1, 0)) is True  # zero rebuilds; player 1 has not drawn yet


def test_negative_control_wrong_count_triggers_a_rebuild():
    frame = bytearray(M.split_buffer(reencode.recode_buffer((MCARD / "DRAW.bin").read_bytes()))[0])
    frame[2:6] = _u32(2)  # claim two drawn cards without changing the fixture bytes
    mem = HandMemory()
    mem.note(bytes(frame))
    assert mem.codes[0] == []  # the consumer refuses a count that does not match the frame
    assert mem.guard((1, 0)) is False  # ... and the guard reports the rebuild (never a silent pass)


def test_negative_control_wrong_player_does_not_match_the_truth():
    truth = _json("DRAW.truth")
    frame = bytearray(M.split_buffer(reencode.recode_buffer((MCARD / "DRAW.bin").read_bytes()))[0])
    frame[1] = 1
    mem = HandMemory()
    mem.note(bytes(frame))
    assert mem.codes[0] == []
    assert mem.codes[1] == [truth["hand"]["0"][0]["code"]]
    assert mem.guard((1, 0)) is False


# --- public_events: explicit writer-derived rows --------------------------------------------------


def test_summoning_events_match_the_writer_derived_rows():
    raw = _u8(C.MSG_SUMMONING) + _u32(89631139) + _old_loc(0, C.LOCATION_MZONE, 2, C.POS_FACEUP_ATTACK)
    canonical = reencode.recode_one(raw)
    assert len(canonical) == 15
    got = _events_of(canonical)
    # row = [kind, -1, code, desc>>20, desc&0xFFFFF, arg, msg_type, loc_id, con^actor, 0]
    assert [list(e.row) for e in got] == [
        [1, -1, 89631139, 0, 0, 0, C.MSG_SELECT_IDLECMD, 3, 0, 0],  # Kind.SUMMON, MZONE
        [19, -1, 0, 0, 0, 2, C.MSG_SELECT_PLACE, 3, 0, 0],  # Kind.PLACE, zone 2
    ]
    assert [(e.actor, e.turn, e.phase) for e in got] == [(0, 2, C.PHASE_MAIN1)] * 2
    assert [e.public for e in got] == [True, False]


def test_summoning_during_a_chain_has_no_public_event():
    raw = _u8(C.MSG_SUMMONING) + _u32(89631139) + _old_loc(0, C.LOCATION_MZONE, 2, 1)
    assert _events_of(reencode.recode_one(raw))  # control: the same message outside a chain emits rows
    empty = public_events_mod.public_events(
        reencode.recode_one(raw), 2, C.PHASE_MAIN1, 0, chain_open=True, mzone_code=lambda con, seq: 0
    )
    assert empty == []


def test_set_events_and_a_location_negative_control():
    raw = _u8(C.MSG_SET) + _u32(55144522) + _old_loc(0, C.LOCATION_SZONE, 1, C.POS_FACEDOWN)
    canonical = reencode.recode_one(raw)
    got = _events_of(canonical)
    assert [list(e.row) for e in got] == [
        [5, -1, 0, 0, 0, 0, C.MSG_SELECT_IDLECMD, 4, 0, 0],  # Kind.SSET, SZONE, code hidden
        [19, -1, 0, 0, 0, 9, C.MSG_SELECT_PLACE, 4, 0, 0],  # Kind.PLACE, zone 1 + 8
    ]
    assert all(not e.public for e in got)  # a set card is not revealed
    # Negative control: change the canonical location byte only (SZONE -> MZONE).
    mutant = bytearray(canonical)
    mutant[6] = C.LOCATION_MZONE
    assert next(list(e.row) for e in _events_of(bytes(mutant))) != [5, -1, 0, 0, 0, 0, C.MSG_SELECT_IDLECMD, 4, 0, 0]


def test_chaining_events_match_the_writer_derived_rows():
    raw = _u8(C.MSG_CHAINING) + _u32(55144522) + _old_loc(0, C.LOCATION_SZONE, 1, C.POS_FACEUP)
    raw += bytes([0, C.LOCATION_MZONE, 2]) + _u32(0x100000) + _u8(5)
    canonical = reencode.recode_one(raw)
    assert len(canonical) == 33
    got = _events_of(canonical)
    assert [list(e.row) for e in got] == [[6, -1, 55144522, 1, 0, 0, C.MSG_CHAINING, 4, 0, 0]]
    assert got[0].public is True


def test_attack_events_match_the_writer_derived_rows():
    raw = _u8(C.MSG_ATTACK) + _old_loc(0, C.LOCATION_MZONE, 1, C.POS_FACEUP_ATTACK) + b"\0\0\0\0"
    got = public_events_mod.public_events(
        reencode.recode_one(raw), 2, C.PHASE_BATTLE_START, 0, False, mzone_code=lambda con, seq: 777
    )
    assert [list(e.row) for e in got] == [[7, -1, 777, 0, 0, 1, C.MSG_SELECT_BATTLECMD, 3, 0, 0]]
    assert got[0].public is True


# --- record-summary parsers (analysis.events) -----------------------------------------------------


def test_record_summary_parsers_accept_every_recoded_row():
    draw = reencode.recode_one((MCARD / "DRAW.bin").read_bytes())
    assert analysis_events._parse_draw(draw) == (0, [55144522])

    move = _u8(C.MSG_MOVE) + _u32(333)
    move += _old_loc(0, C.LOCATION_HAND, 0, C.POS_FACEDOWN) + _old_loc(0, C.LOCATION_GRAVE, 2, C.POS_FACEUP)
    move += _u32(1)
    assert analysis_events._parse_move(reencode.recode_one(move)) == (333, 0, C.LOCATION_HAND)

    summoning = _u8(C.MSG_SUMMONING) + _u32(89631139) + _old_loc(0, C.LOCATION_HAND, 0, 10)
    assert analysis_events._parse_summoner(reencode.recode_one(summoning)) == 0

    attack = _u8(C.MSG_ATTACK) + _old_loc(1, C.LOCATION_MZONE, 0, 1) + b"\0\0\0\0"
    assert analysis_events._parse_attacker(reencode.recode_one(attack)) == 1

    chaining = _u8(C.MSG_CHAINING) + _u32(444) + _old_loc(0, C.LOCATION_SZONE, 0, 1)
    chaining += bytes([0, C.LOCATION_MZONE, 2]) + _u32(0) + _u8(1)
    assert analysis_events._parse_chaining(reencode.recode_one(chaining)) == (444, 0, 1)

    assert analysis_events._parse_lp((MCARD / "LPUPDATE.bin").read_bytes()) == (0, 7000)


def test_negative_control_the_summary_parser_rejects_a_bad_length():
    draw = reencode.recode_one((MCARD / "DRAW.bin").read_bytes())
    assert analysis_events._parse_draw(draw) == (0, [55144522])
    assert analysis_events._parse_draw(draw[:-1]) is None  # altered count/length must not be read as truth


# --- the new rows: every truth file is checked, not just DRAW ------------------------------------

TRUTH = sorted(p.stem.removesuffix(".truth") for p in MCARD.glob("*.truth.json"))


@pytest.mark.parametrize("fixture", TRUTH)
def test_truth_file_matches_the_independent_consumer(fixture: str):
    truth = _json(f"{fixture}.truth")
    raw = (MCARD / f"{fixture}.bin").read_bytes()
    canonical = reencode.recode_one(raw)
    if isinstance(truth["type"], int):
        assert canonical[0] == truth["type"]
    if "events" in truth:
        got = _events_of(canonical)
        assert [list(e.row) for e in got] == truth["events"]
        assert [e.public for e in got] == truth["public"]
    if "hand" in truth:
        seeded = truth.get("seeded_hands", {"0": [], "1": []})
        mem = HandMemory((list(seeded["0"]), list(seeded["1"])))
        assert mem.note(canonical) is truth.get("note_returns", True)

        def codes(rows):
            return [r["code"] if isinstance(r, dict) else r for r in rows]

        assert mem.codes[0] == codes(truth["hand"]["0"])
        if "1" in truth["hand"]:
            assert mem.codes[1] == codes(truth["hand"]["1"])
        elif "1_size" in truth["hand"]:
            assert len(mem.codes[1]) == truth["hand"]["1_size"]
        if "known" in truth:
            assert mem.known == [truth["known"]["0"], truth["known"]["1"]]
            assert mem.slot == [truth["slot"]["0"], truth["slot"]["1"]]
    if "parse" in truth:
        msg = M.parse_one(canonical)
        assert msg.hint_type == truth["parse"]["hint_type"]
        assert msg.player == truth["parse"]["player"]
        assert msg.data == truth["parse"]["data"]
    if "field" in truth:
        cp = CAPTURE["rows"][fixture]["checkpoint"]
        for key, rows in truth["field"].items():
            got = [None if c is None else {"code": c["code"], "position": c["position"], "sequence": c["sequence"]}
                   for c in cp[key]][: len(rows)]
            assert got == rows
    assert truth.get("negative_control")


def test_every_verified_row_declares_its_edopro_bytes():
    for name, row in MANIFEST["standalone"].items():
        if row["status"] != "verified":
            continue
        for fixture in row.get("fixtures") or [name]:
            spec = (row.get("cpp") or {}).get(fixture)
            if spec is None:
                # No same-decision bytes: the manifest must state the field-level reason.
                assert row.get("cpp_note"), (name, fixture)
                continue
            path = FIX / "cpp" / f"{spec['file']}.bin"
            assert path.is_file(), (name, fixture)
            canonical = reencode.recode_one((MCARD / f"{fixture}.bin").read_bytes())
            if spec["comparable"]:
                assert canonical == path.read_bytes(), (name, fixture)
            else:
                n = spec["shared_prefix"]
                cpp = path.read_bytes()
                assert spec["reason"] and canonical[:n] == cpp[:n] and canonical[n] != cpp[n]
