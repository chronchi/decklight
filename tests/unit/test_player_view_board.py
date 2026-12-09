"""LedgerBoardSource + obs_version=2 (ADR 0013 v2 disposition step 3).

Pure tests: a synthetic board source and hand-built canonical messages, no core, no replay.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

from decklight.engine import actions as A
from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine import obs as O
from decklight.engine.player_view import Delivery, Slot, VisibilityLedger
from decklight.engine.player_view_board import LedgerBoardSource
from decklight.engine.query import CardState


def _card(code: int, loc: int, seq: int, *, pos: int = 0, controller: int = 0, **kw) -> CardState:
    return CardState(
        controller,
        loc,
        seq,
        code=code,
        position=pos,
        type=kw.get("type", 0x21),
        level=kw.get("level", 4),
        attribute=kw.get("attribute", 0x10),
        race=kw.get("race", 0x1),
        attack=kw.get("attack", 1800),
        defense=kw.get("defense", 1200),
        base_attack=kw.get("base_attack", 1800),
        base_defense=kw.get("base_defense", 1200),
        owner=controller,
        status=kw.get("status", 0),
    )


CARD_A, CARD_B, CARD_C = 11111111, 22222222, 33333333


class FakeSource:
    """The board surface `Board` reads, as a plain engine source (no v2 predicates)."""

    def __init__(self, slots: dict[tuple[int, int], list[CardState | None]]) -> None:
        self.slots = slots
        self.turn, self.phase = 3, 4
        self.first_player, self.turn_player = 0, 1

    def query_location(self, player: int, location: int, flags=None):
        return list(self.slots.get((player, location), []))

    def field_state(self):
        return (8000, 7000), []

    @property
    def memory(self):
        class _Memory:
            def __init__(self):
                self.known = [[False] * 8 for _ in range(2)]
                self.slot = [[False] * 8 for _ in range(2)]

        return _Memory()


def _slot_key(rows) -> list[tuple]:
    return [(r.card.controller, r.card.location, r.card.sequence, r.card.overlay_index) for r in rows]


def _digest(obs: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(obs):
        a = np.ascontiguousarray(obs[key])
        h.update(key.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _decision():
    msg = M.SelectYesNo(C.MSG_SELECT_YESNO, b"\x00\x00\x00\x00\x00", 0, 0)
    dec = A.make_decision(msg, {}, lambda: set())
    return dec, dec.options()


def _board(ledger: VisibilityLedger, me: int = 0):
    base = FakeSource({
        (me, C.LOCATION_HAND): [_card(CARD_A, C.LOCATION_HAND, 0, controller=me)],
        (1 - me, C.LOCATION_HAND): [_card(CARD_B, C.LOCATION_HAND, 0, controller=1 - me)],
        (me, C.LOCATION_MZONE): [
            _card(CARD_C, C.LOCATION_MZONE, 0, pos=C.POS_FACEUP_ATTACK, controller=me)
        ],
        (1 - me, C.LOCATION_MZONE): [None],
        (me, C.LOCATION_GRAVE): [],
        (1 - me, C.LOCATION_GRAVE): [
            _card(CARD_A, C.LOCATION_GRAVE, 0, pos=C.POS_FACEUP_ATTACK, controller=1 - me)
        ],
        (me, C.LOCATION_DECK): [_card(CARD_A, C.LOCATION_DECK, 0, controller=me)],
        (1 - me, C.LOCATION_DECK): [],
    })
    src = LedgerBoardSource(base, ledger, me)
    return base, src, O.Board(src, me)


def _empty_ledger() -> VisibilityLedger:
    ledger = VisibilityLedger()
    ledger.begin_duel(deck_counts={0: 1, 1: 1}, extra_counts={0: 0, 1: 0}, hand_sizes={0: 1, 1: 1})
    return ledger


def test_row_order_and_index_are_stable_against_the_base():
    ledger = _empty_ledger()
    base, _src, v2 = _board(ledger)
    v1 = O.Board(base, 0)
    assert _slot_key(v2.rows) == _slot_key(v1.rows)
    assert v2.index == v1.index
    assert v2.counts == v1.counts


def test_hidden_opponent_hand_row_has_code_zero_and_zero_stats():
    ledger = _empty_ledger()
    _base, _src, board = _board(ledger, me=0)
    row = next(r for r in board.rows if r.card.controller == 1 and r.card.location == C.LOCATION_HAND)
    assert row.visible is False
    assert row.card.code == 0
    assert all(getattr(row.card, name) == 0 for name in
               ("type", "level", "rank", "attribute", "race", "attack", "defense", "status"))
    cards, _mask = board.cards()
    i = board.index[(1, C.LOCATION_HAND, 0, 0)]
    assert cards[i, 0] == 0 and not cards[i, 7:].any()


def test_confirmed_face_down_card_is_visible_but_not_public():
    ledger = _empty_ledger()
    # CONFIRM_CARDS (canonical): type, viewer u8, count u32, rows (code u32, con u8, loc u8, seq u32).
    # A private confirm to the seat itself: identity granted, public map untouched.
    raw = bytes([C.MSG_CONFIRM_CARDS, 0]) + struct.pack("<I", 1) + struct.pack(
        "<IBBI", CARD_A, 0, C.LOCATION_MZONE, 0
    )
    ledger.apply(Delivery(backend="canonical", seat=0, index=0, raw=raw, public=False))
    assert ledger.identity(0, Slot(0, C.LOCATION_MZONE, 0)).code == CARD_A
    _base, _src, board = _board(ledger, me=0)
    row = board.rows[board.index[(0, C.LOCATION_MZONE, 0, 0)]]
    assert row.visible is True
    assert row.public_flag() is False
    cards, _ = board.cards()
    i = board.index[(0, C.LOCATION_MZONE, 0, 0)]
    assert cards[i, 0] == CARD_A
    assert cards[i, 6] == 0


def test_public_column_follows_the_shared_ledger():
    ledger = _empty_ledger()
    # seat 0 summons CARD_A face-up: seat 1's copy writes the shared public map.
    raw = bytes([C.MSG_SUMMONING]) + struct.pack("<I", CARD_A) + struct.pack(
        "<BBII", 0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK
    )
    for seat in (0, 1):
        ledger.apply(Delivery(backend="canonical", seat=seat, index=0, raw=raw, public=True))
    _base, _src, board = _board(ledger, me=0)
    row = board.rows[board.index[(0, C.LOCATION_MZONE, 0, 0)]]
    assert row.card.code == CARD_A
    assert row.public_flag() is True


def test_global_version_is_one_or_two():
    ledger = _empty_ledger()
    _base, src, board = _board(ledger)
    dec, opts = _decision()
    v1 = O.build_obs(board, dec, opts, [], src)
    v1b = O.build_obs(board, dec, opts, [], src, obs_version=1)
    v2 = O.build_obs(board, dec, opts, [], src, obs_version=2)
    assert int(v1["global"][23]) == 1 and int(v2["global"][23]) == 2
    assert _digest(v1) == _digest(v1b)
    assert np.array_equal(v1["cards"], v2["cards"])
    assert np.array_equal(v1["global"][:23], v2["global"][:23])


def test_v1_build_obs_is_byte_identical_without_a_ledger():
    """No visibility hook -> the v1 tensors are exactly what the pre-change Board built."""
    base = FakeSource({
        (0, C.LOCATION_HAND): [_card(CARD_A, C.LOCATION_HAND, 0)],
        (1, C.LOCATION_HAND): [_card(CARD_B, C.LOCATION_HAND, 0, controller=1)],
        (0, C.LOCATION_MZONE): [
            _card(CARD_C, C.LOCATION_MZONE, 0, pos=C.POS_FACEUP_ATTACK)
        ],
        (1, C.LOCATION_MZONE): [None],
        (0, C.LOCATION_DECK): [_card(CARD_A, C.LOCATION_DECK, 0)],
        (1, C.LOCATION_DECK): [],
    })
    board = O.Board(base, 0)
    dec, opts = _decision()
    obs = O.build_obs(board, dec, opts, [], base)
    # rows: own hand, own face-up monster, opponent hidden hand, own deck
    assert obs["cards"][:4].tolist() == [
        [CARD_A, 2, 1, 0, 0, 0, 0, 0x21, 0x10, 1, 4, 0, 0, 0, 1800, 1200, 1800, 1200, 0, 0, 0],
        [CARD_C, 3, 1, 0, 0, 1, 1, 0x21, 0x10, 1, 4, 0, 0, 0, 1800, 1200, 1800, 1200, 0, 0, 0],
        [0, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [CARD_A, 1, 0, 0, 0, 0, 0, 0x21, 0x10, 1, 4, 0, 0, 0, 1800, 1200, 1800, 1200, 0, 0, 0],
    ]
    assert int(obs["global"][23]) == 1


# The leak class of EDOPro start 124638: a SPSUMMON option in the actor's own SELECT_IDLECMD (an
# Extra Deck link summon) is recorded public by kind, but the code only reached the actor's private
# command list. v1 kept it for the opponent's history; v2 must blank it until a delivery names it.
CARD_EXTRA = 44444444
PRIVATE_SELECT = (
    bytes([C.MSG_SELECT_IDLECMD, 0]) + struct.pack("<I", 1)
    + struct.pack("<IBBI", CARD_EXTRA, 0, C.LOCATION_EXTRA, 0)
)  # fmt: skip
SUMMONED_PUBLIC = (
    bytes([C.MSG_SPSUMMONING]) + struct.pack("<I", CARD_EXTRA)
    + struct.pack("<BBII", 0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK)
)  # fmt: skip


def _private_spsummon_entry(actor: int = 0) -> O.HistoryEntry:
    row = [int(A.Kind.SPSUMMON), -1, CARD_EXTRA, 0, 0, 0, C.MSG_SELECT_IDLECMD, 7, 0, 0]
    return O.HistoryEntry(row, actor, 3, 4, True)


def _history_codes(ledger: VisibilityLedger, me: int, entry: O.HistoryEntry) -> dict[str, int]:
    _base, src, board = _board(ledger, me=me)
    dec, opts = _decision()
    obs = O.build_obs(board, dec, opts, [entry], src, [entry], obs_version=2)
    return {key: int(obs[key][0, 2]) for key in ("history", "hist_long", "obs_history")}


def test_private_opponent_spsummon_code_is_blanked_in_every_history_window():
    ledger = _empty_ledger()
    # the option was in seat 0's own command list: the ledger holds no identity or event for it
    ledger.apply(Delivery(backend="canonical", seat=0, index=0, raw=PRIVATE_SELECT, public=False))
    entry = _private_spsummon_entry(actor=0)
    assert _history_codes(ledger, me=1, entry=entry) == {
        "history": 0, "hist_long": 0, "obs_history": 0,
    }  # fmt: skip
    # the actor keeps its own decision
    assert _history_codes(ledger, me=0, entry=entry)["history"] == CARD_EXTRA


def test_opponent_spsummon_code_is_kept_once_delivered_or_own():
    entry = _private_spsummon_entry(actor=0)
    delivered = _empty_ledger()
    for seat in (0, 1):  # a face-up special summon is delivered to both seats
        delivered.apply(Delivery(backend="canonical", seat=seat, index=0, raw=SUMMONED_PUBLIC, public=True))
    assert _history_codes(delivered, me=1, entry=entry)["history"] == CARD_EXTRA
    own = _empty_ledger()
    own.begin_duel(deck_lists={1: [CARD_EXTRA]}, deck_counts={0: 1, 1: 1}, extra_counts={0: 0, 1: 1})
    assert _history_codes(own, me=1, entry=entry)["history"] == CARD_EXTRA


def test_v1_history_keeps_the_private_spsummon_code():
    """The v1 windows are untouched: only a ledger source filters history."""
    base = FakeSource({(0, C.LOCATION_HAND): [], (1, C.LOCATION_HAND): []})
    board = O.Board(base, 1)
    dec, opts = _decision()
    entry = _private_spsummon_entry(actor=0)
    obs = O.build_obs(board, dec, opts, [entry], base, [entry])
    assert int(obs["history"][0, 2]) == CARD_EXTRA and int(obs["global"][23]) == 1
