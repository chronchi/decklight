"""ADR 0013 §7.4 walker gate for the standalone MyCard slice.

The expected lengths come from the hand-derived fixture tables and the writer formulas of
ADR 0013 §2b, never from `legacy._length` itself, so a self-consistently wrong table fails.

The frozen-replay desync gate (D1) is replay-derived and runs in the private tree:
the private test suite.
"""

from __future__ import annotations

import json
import random
import struct
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.mycard import legacy, reencode

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "backend"
MCARD = FIX / "mycard"


def _json(name: str) -> dict:
    return json.loads((MCARD / f"{name}.json").read_text())


def _fixtures() -> list[str]:
    """Raw fixtures with a hand-derived table (ATTACK_direct is captured evidence but its row is pending)."""
    return sorted(p.stem for p in MCARD.glob("*.bin") if (MCARD / f"{p.stem}.json").is_file())


def _writer_length(e: dict) -> int:
    """MyCard writer length from the hand-derived field table (ADR 0013 §2b)."""
    t, f = e["type"], e["mycard_fields"]
    if t in (C.MSG_DRAW, C.MSG_SHUFFLE_EXTRA, C.MSG_SHUFFLE_HAND):
        return 3 + 4 * f["count"]
    if t == C.MSG_SHUFFLE_SET_CARD:
        return 3 + 8 * f["count"]
    if t in (C.MSG_CONFIRM_EXTRATOP, C.MSG_CONFIRM_DECKTOP):
        return 3 + 7 * f["count"]
    if t == C.MSG_CONFIRM_CARDS:
        return 4 + 7 * f["count"]
    if t in (C.MSG_SELECT_OPTION, C.MSG_ANNOUNCE_CARD, C.MSG_ANNOUNCE_NUMBER):
        return 3 + 4 * f["count"]
    if t == C.MSG_SORT_CARD:
        return 3 + 7 * f["count"]
    if t == C.MSG_SELECT_YESNO:
        return 6
    if t == C.MSG_ANNOUNCE_RACE:
        return 7
    return {
        C.MSG_DECK_TOP: 7,
        C.MSG_SWAP_GRAVE_DECK: 2,
        C.MSG_REVERSE_DECK: 1,
        C.MSG_LPUPDATE: 6,
        C.MSG_RETRY: 1,
        C.MSG_MOVE: 17,
        C.MSG_SET: 9,
        C.MSG_SUMMONING: 9,
        C.MSG_SPSUMMONING: 9,
        C.MSG_FLIPSUMMONING: 9,
        C.MSG_ATTACK: 9,
        C.MSG_CHAINING: 17,
        C.MSG_HINT: 7,
        C.MSG_CARD_HINT: 10,
        C.MSG_PLAYER_HINT: 7,
    }[t]


@pytest.mark.parametrize("fixture", _fixtures())
def test_real_fixture_length_matches_the_hand_derived_table(fixture: str):
    expected = _json(fixture)
    raw = (MCARD / f"{fixture}.bin").read_bytes()
    assert _writer_length(expected) == expected["mycard_length"] == len(raw)
    assert reencode.message_length(raw) == len(raw)
    assert legacy._length(raw, 0) == len(raw)


def test_split_consumes_the_whole_buffer_and_reframes_exactly():
    buf = b"".join((MCARD / f"{f}.bin").read_bytes() for f in _fixtures())
    msgs = reencode.split_mycard(buf)
    assert sum(reencode.message_length(m) for m in msgs) == len(buf)
    framed = reencode.recode_buffer(buf, message_context={"position": C.POS_FACEDOWN_DEFENSE, "extra_count": 1})
    assert len(framed) >= len(buf)
    assert sum(len(f) + 4 for f in M.split_buffer(framed)) == len(framed)


# --- independent length table for every message type the core can emit ----------------------------


NON_DUEL = {
    # protocol/lobby or extension frames: not a MyCard process() duel message, so the walker rejects them
    C.MSG_WAITING: "protocol wait frame",
    C.MSG_START: "protocol duel-start frame",
    C.MSG_UPDATE_DATA: "client update",
    C.MSG_UPDATE_CARD: "client update",
    C.MSG_REQUEST_DECK: "client request",
    C.MSG_BE_CHAIN_TARGET: "client extension",
    C.MSG_CREATE_RELATION: "client extension",
    C.MSG_RELEASE_RELATION: "client extension",
    C.MSG_CUSTOM_MSG: "client extension",
    C.MSG_REMOVE_CARDS: "client extension",
    # documented holes in ADR 0013 §2b.4
    C.MSG_TAG_SWAP: "tag duels only (documented hole)",
    C.MSG_RELOAD_FIELD: "debug API only (documented hole)",
    C.MSG_SORT_CHAIN: "never written by MyCard (playerop.cpp:765 always writes SORT_CARD)",
}


def test_every_message_constant_has_a_length_or_is_a_documented_unsupported_type():
    msgs = {name: value for name, value in vars(C).items() if name.startswith("MSG_")}
    for name, t in sorted(msgs.items(), key=lambda kv: kv[1]):
        buf = bytes([t]) + b"\0" * 64
        if t in NON_DUEL:
            with pytest.raises(ValueError):
                legacy._length(buf, 0)
        else:
            n = legacy._length(buf, 0)
            assert isinstance(n, int) and n >= 1, name


def _old_loc(con: int, loc: int, seq: int, pos: int) -> bytes:
    return bytes([con, loc, seq, pos])


def _valid_messages() -> list[bytes]:
    """Real fixtures plus hand-built messages from the writer table (independent of the fixture set)."""
    out = [(MCARD / f"{f}.bin").read_bytes() for f in _fixtures()]
    out += [
        bytes([C.MSG_RETRY]),
        bytes([C.MSG_NEW_TURN]) + b"\0",
        bytes([C.MSG_NEW_PHASE]) + struct.pack("<H", C.PHASE_MAIN1),
        bytes([C.MSG_WIN]) + b"\0\1",
        bytes([C.MSG_SUMMONING]) + struct.pack("<I", 111) + _old_loc(0, C.LOCATION_HAND, 0, 10),
        bytes([C.MSG_SET]) + struct.pack("<I", 222) + _old_loc(0, C.LOCATION_HAND, 1, 10),
        bytes([C.MSG_ATTACK]) + _old_loc(0, C.LOCATION_MZONE, 0, 1) + _old_loc(1, C.LOCATION_MZONE, 0, 4),
        bytes([C.MSG_MOVE]) + struct.pack("<I", 333)
        + _old_loc(0, C.LOCATION_HAND, 0, 10) + _old_loc(0, C.LOCATION_MZONE, 0, 1) + struct.pack("<I", 1),
        bytes([C.MSG_CHAINING]) + struct.pack("<I", 444) + _old_loc(0, C.LOCATION_SZONE, 0, 1) + b"\0\0\0"
        + struct.pack("<I", 0) + b"\1",
        bytes([C.MSG_DRAW]) + b"\0\2" + struct.pack("<II", 555, 666),
        bytes([C.MSG_CONFIRM_CARDS]) + b"\0\0\1" + struct.pack("<I", 777) + bytes([0, C.LOCATION_HAND, 0]),
    ]
    return out


def test_public_walker_terminates_and_only_raises_contextual_valueerror():
    rng = random.Random(20261126)
    rows = _valid_messages()
    for raw in rows:
        for cut in range(len(raw) + 1):
            try:
                msgs = reencode.split_mycard(raw[:cut])
            except ValueError as exc:
                assert "message" in str(exc).lower(), str(exc)
                continue
            assert sum(reencode.message_length(m) for m in msgs) == cut
        for i in range(len(raw)):
            mut = bytearray(raw)
            mut[i] ^= 1 + rng.randrange(255)
            try:
                msgs = reencode.split_mycard(bytes(mut))
            except ValueError:
                continue
            assert sum(reencode.message_length(m) for m in msgs) == len(mut)
    for _ in range(100):
        pieces = [rng.choice(rows) for _ in range(rng.randrange(1, 6))]
        buf = b"".join(pieces)
        assert sum(reencode.message_length(m) for m in reencode.split_mycard(buf)) == len(buf)


def test_truncation_inside_a_required_field_fails():
    for raw in _valid_messages():
        if len(raw) < 2:
            continue
        with pytest.raises(ValueError):
            reencode.split_mycard(raw[:-1])


def test_concatenation_round_trips_message_for_message():
    rows = _valid_messages()
    rng = random.Random(7)
    for _ in range(50):
        parts = [rng.choice(rows) for _ in range(rng.randrange(1, 5))]
        buf = b"".join(parts)
        assert reencode.split_mycard(buf) == parts
        framed = reencode.recode_buffer(buf, message_context={"position": C.POS_FACEDOWN_DEFENSE, "extra_count": 1})
        frames = M.split_buffer(framed)
        assert all(len(f) >= 1 for f in frames)
        assert sum(len(f) + 4 for f in frames) == len(framed)


def test_unknown_type_is_an_error_never_a_silent_skip():
    with pytest.raises(ValueError, match="cannot walk MyCard message"):
        reencode.split_mycard(bytes([C.MSG_RELOAD_FIELD]) + b"\0" * 32)
    with pytest.raises(ValueError, match="cannot walk MyCard message"):
        reencode.split_mycard(b"\xff\x00")
