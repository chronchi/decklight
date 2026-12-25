"""What one seat learned in each duel of a match (best of 3): the result and the opponent's revealed cards.

Rust `decklight_edopro::match_memory` keeps the same record; `tests/fixtures/match_memory.json` checks both.
Nothing plays from it yet.
"""

import struct
from collections import Counter
from dataclasses import dataclass, field

from decklight.engine import constants as C
from decklight.engine.knowledge import source_public

_FIELD = (C.LOCATION_MZONE, C.LOCATION_SZONE)
# Hand, Deck, GY, banished and Extra Deck cards always belong to the player who holds them.
_PILES = (C.LOCATION_GRAVE, C.LOCATION_REMOVED, C.LOCATION_EXTRA)
_CONFIRMS = (C.MSG_CONFIRM_CARDS, C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP)
# The messages after which a new opponent card can be visible: the board is only counted after these.
_REVEALS = (C.MSG_MOVE, C.MSG_DRAW, C.MSG_POS_CHANGE, C.MSG_UPDATE_DATA, C.MSG_UPDATE_CARD, *_CONFIRMS)


@dataclass
class DuelMemory:
    seat: int
    we_started: bool | None = None  # None: no turn began
    winner: int | None = None  # the winning seat, 2 for a draw; None: the duel had no MSG_WIN
    reason: int | None = None
    turns: int = 0
    # Opponent card code -> the most copies seen at the same time, so never more than the deck holds: one card
    # seen twice (returned to the hand or Deck and played again) counts once. None: the view follows no board.
    revealed: dict[int, int] | None = None


@dataclass
class MatchMemory:
    duels: list[DuelMemory] = field(default_factory=list)

    def note(self, payload: bytes, state=None) -> None:
        """Fold one game message in, after the view folded it into `state` (a `StreamState`, or None)."""
        if not payload:
            return
        t = payload[0]
        if t == C.MSG_START:
            if len(payload) >= 2:
                self.duels.append(DuelMemory(payload[1] & 0xF))
            return
        if not self.duels:
            return
        duel = self.duels[-1]
        if t == C.MSG_NEW_TURN and len(payload) >= 2:
            duel.turns += 1
            if duel.we_started is None:
                duel.we_started = payload[1] & 1 == duel.seat
        elif t == C.MSG_WIN and len(payload) >= 3:
            duel.winner, duel.reason = payload[1], payload[2]
        if state is None:
            return
        if duel.revealed is None:
            duel.revealed = {}
        if t in _REVEALS:
            for code, n in visible_opponent_cards(state, payload).items():
                duel.revealed[code] = max(n, duel.revealed.get(code, 0))

    def revealed(self) -> dict[int, int]:
        """Opponent card code -> the most copies seen in one duel (not the sum: the same deck returns)."""
        out: dict[int, int] = {}
        for duel in self.duels:
            for code, n in (duel.revealed or {}).items():
                out[code] = max(n, out.get(code, 0))
        return out

    def to_json(self) -> dict:
        def counts(cards: dict[int, int]) -> dict[str, int]:
            return {str(code): cards[code] for code in sorted(cards)}

        return {
            "duels": [{"seat": d.seat, "we_started": d.we_started, "winner": d.winner, "reason": d.reason,
                       "turns": d.turns, "revealed": None if d.revealed is None else counts(d.revealed)}
                      for d in self.duels],
            "revealed": counts(self.revealed()),
        }


def visible_opponent_cards(state, payload: bytes = b"") -> Counter[int]:
    """The opponent's own cards this seat can name now, plus those `payload` shows if it is a confirm message.

    Left out: tokens, our cards on their field, and Xyz materials (the stream does not name their owner).
    """
    opp = 1 - state.seat
    seen: Counter[int] = Counter()
    rows = [c for p in (0, 1) for loc in _FIELD for c in state.query_location(p, loc)]
    rows += [c for loc in _PILES for c in state.query_location(opp, loc)]
    for c in rows:
        # A face-down card is skipped: after a hand shuffle its remembered code can be another card's.
        if c is not None and c.code and c.owner == opp and source_public(c.location, c.position):
            seen[c.code] += 1
    memory = state.memory
    hand = Counter(code for code, known in zip(memory.codes[opp], memory.known[opp], strict=True)
                   if code and known)
    shown: Counter[int] = Counter()
    for code, loc, seq in _confirmed(payload, opp):
        if loc == C.LOCATION_HAND:
            shown[code] += 1
        elif loc == C.LOCATION_DECK:
            seen[code] += 1
        else:
            places = state.query_location(opp, loc) if loc in _FIELD + _PILES else []
            c = places[seq] if seq < len(places) else None
            if c is not None and c.owner == opp and not source_public(loc, c.position):
                seen[code] += 1  # (a public one is already counted)
    seen += hand | shown  # the hand memory may or may not hold the cards just shown
    for code in list(seen):
        row = state.cards_db.get(code)
        if row is not None and row.type & C.TYPE_TOKEN:
            del seen[code]
    return seen


def _confirmed(payload: bytes, player: int) -> list[tuple[int, int, int]]:
    """(code, location, sequence) of `player`'s cards a confirm message names."""
    if len(payload) < 6 or payload[0] not in _CONFIRMS:
        return []
    (count,) = struct.unpack_from("<I", payload, 2)
    if len(payload) != 6 + 10 * count:
        return []
    refs = [struct.unpack_from("<IBBI", payload, 6 + 10 * i) for i in range(count)]
    return [(code & 0x7FFFFFFF, loc, seq) for code, con, loc, seq in refs
            if con == player and code & 0x7FFFFFFF]
