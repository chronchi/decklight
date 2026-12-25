"""Match memory: each duel's result and the opponent's revealed cards (Rust: its own `tests/match_memory.rs`)."""

import json
import struct
from pathlib import Path

from decklight.edopro.match_memory import MatchMemory
from decklight.engine import constants as C
from decklight.engine.duel import Engine
from decklight.play.stream import StreamState

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/match_memory.json"


def _play(messages, cards) -> MatchMemory:
    memory, state = MatchMemory(), None
    for _, text in messages:
        payload = bytes.fromhex(text)
        if payload[0] == C.MSG_START:
            state = StreamState([], [], cards, payload[1])
        state.feed(payload)
        memory.note(payload, state)
    return memory


def test_two_duels_give_the_expected_record():
    """Also the shared contract with Rust. Copies are the most seen at once, and a match takes the maximum."""
    fixture = json.loads(FIXTURE.read_text())
    assert _play(fixture["messages"], Engine().cards).to_json() == fixture["want"]


def test_a_view_without_a_board_keeps_the_results_only():
    memory = MatchMemory()
    start = bytes([C.MSG_START, 1]) + bytes(20)
    for payload in (start, bytes([C.MSG_NEW_TURN, 0]), bytes([C.MSG_WIN, 1, 0])):
        memory.note(payload)
    assert memory.to_json() == {"revealed": {}, "duels": [
        {"seat": 1, "we_started": False, "winner": 1, "reason": 0, "turns": 1, "revealed": None}]}


def test_a_short_confirm_message_is_ignored():
    state = StreamState([], [], {}, 0)
    memory = MatchMemory()
    memory.note(bytes([C.MSG_START, 0]))
    memory.note(bytes([C.MSG_CONFIRM_DECKTOP, 1]) + struct.pack("<II", 2, 89631139), state)
    assert memory.revealed() == {}
