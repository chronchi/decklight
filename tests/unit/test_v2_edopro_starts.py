"""Unit tests for `decklight.edopro.v2_feed` (EDOPro seat feed for the v2 ledger, ADR 0013 step 4).

Smoke-sized and engine-free: canonical packets are built by hand, and a fake duel answers the
host's refresh queries with `CardState`s.
"""

from __future__ import annotations

import struct
from typing import ClassVar

import pytest

from decklight.edopro import v2_feed as VF
from decklight.engine import constants as C
from decklight.engine import player_view_adapter as A
from decklight.engine.player_view import Delivery, Slot, VisibilityLedger
from decklight.engine.query import CardState


def loc(con: int, location: int, seq: int, pos: int = 0) -> bytes:
    return bytes([con, location]) + struct.pack("<II", seq, pos)


def move(code: int, prev, cur, reason: int = 0) -> bytes:
    return bytes([C.MSG_MOVE]) + struct.pack("<I", code) + loc(*prev) + loc(*cur) + struct.pack("<I", reason)


def chaining(code: int, con: int, location: int, seq: int, pos: int, count: int = 1) -> bytes:
    return (bytes([C.MSG_CHAINING]) + struct.pack("<I", code) + loc(con, location, seq, pos)
            + bytes([0, 0]) + struct.pack("<I", 0) + struct.pack("<Q", code << 20) + struct.pack("<I", count))  # fmt: skip


def draw(player: int, rows: list[tuple[int, int]]) -> bytes:
    return bytes([C.MSG_DRAW, player]) + struct.pack("<I", len(rows)) + b"".join(
        struct.pack("<II", code, pos) for code, pos in rows
    )


def confirm(viewer: int, rows: list[tuple[int, int, int, int]]) -> bytes:
    return bytes([C.MSG_CONFIRM_CARDS, viewer]) + struct.pack("<I", len(rows)) + b"".join(
        struct.pack("<I", code) + bytes([con, location]) + struct.pack("<I", seq)
        for code, con, location, seq in rows
    )


def update_data(player: int, location: int, codes: list[int]) -> bytes:
    body = b""
    for code in codes:
        if code == 0:
            body += struct.pack("<H", 0)
        else:
            body += struct.pack("<HI", 8, C.QUERY_CODE) + struct.pack("<I", code)
            body += struct.pack("<HI", 4, C.QUERY_END)
    return bytes([C.MSG_UPDATE_DATA, player, location]) + struct.pack("<I", len(body)) + body


# --- independent payload readers -------------------------------------------------------------------


def test_payload_codes_reads_the_disclosure_columns():
    assert VF.payload_codes(move(1234, (0, C.LOCATION_HAND, 2), (0, C.LOCATION_GRAVE, 0))) == {1234}
    assert VF.payload_codes(chaining(4321, 1, C.LOCATION_MZONE, 3, C.POS_FACEUP)) == {4321}
    assert VF.payload_codes(draw(0, [(11, C.POS_FACEDOWN), (12, C.POS_FACEUP)])) == {11, 12}
    assert VF.payload_codes(confirm(1, [(9, 0, C.LOCATION_HAND, 4)])) == {9}
    packet = update_data(0, C.LOCATION_HAND, [77, 0, 88])
    assert VF.payload_codes(packet) == {77, 88}


def test_payload_codes_reads_a_selects_offered_cards():
    # MSG_SELECT_CARD: player, cancelable u8, min u32, max u32, count u32, then 10-byte rows
    rows = b"".join(struct.pack("<I", code) + bytes([con, location]) + struct.pack("<II", seq, 0)
                    for code, con, location, seq in ((555, 0, C.LOCATION_HAND, 0),
                                                     (666, 1, C.LOCATION_GRAVE, 1)))  # fmt: skip
    raw = (bytes([C.MSG_SELECT_CARD, 0, 0]) + struct.pack("<III", 1, 1, 2) + rows)
    assert VF.payload_codes(raw) == {555, 666}


def test_payload_slots_move_offsets_and_public_rule():
    grave = move(1001, (0, C.LOCATION_HAND, 4), (1, C.LOCATION_GRAVE, 6))
    assert VF.payload_slots(grave) == {(1, C.LOCATION_GRAVE, 6, 1001)}
    # a hidden destination is not a disclosed row
    hidden = move(1002, (0, C.LOCATION_MZONE, 1), (1, C.LOCATION_HAND, 2))
    assert VF.payload_slots(hidden) == set()
    faceup = move(1003, (0, C.LOCATION_HAND, 0), (0, C.LOCATION_MZONE, 2, C.POS_FACEUP_ATTACK))
    assert VF.payload_slots(faceup) == {(0, C.LOCATION_MZONE, 2, 1003)}


def test_payload_slots_confirm_and_chaining():
    assert VF.payload_slots(confirm(1, [(9, 0, C.LOCATION_HAND, 4)])) == {(0, C.LOCATION_HAND, 4, 9)}
    assert VF.payload_slots(chaining(77, 1, C.LOCATION_SZONE, 0, C.POS_FACEUP)) == {
        (1, C.LOCATION_SZONE, 0, 77)
    }


def test_alias_closure_adds_the_base_print_only():
    class Card:
        def __init__(self, alias: int = 0) -> None:
            self.alias = alias

    cards = {14558128: Card(14558127), 14558127: Card(0)}
    assert VF.alias_closure({14558128}, cards) == {14558128, 14558127}
    assert VF.alias_closure({14558127}, cards) == {14558127}
    assert VF.alias_closure({999}, cards) == {999}


# --- the feed --------------------------------------------------------------------------------------


class FakeDuel:
    """`query_location` only: what `filter.refresh_packet` asks the core."""

    def __init__(self, hand: list[CardState | None]) -> None:
        self.hand = hand

    def query_location(self, player: int, location: int, flags=None):
        return list(self.hand) if location == C.LOCATION_HAND and player == 0 else []


def begin(ledger: VisibilityLedger, feed: VF.EdoproV2Feed) -> None:
    feed.begin(deck_lists={0: [77], 1: []}, deck_counts={0: 1, 1: 0}, extra_counts={0: 0, 1: 0})


def test_feed_orders_refreshes_around_the_frame_and_tracks_codes():
    duel = FakeDuel([])
    ledger = VisibilityLedger()
    feed = VF.EdoproV2Feed(duel, ledger)
    begin(ledger, feed)
    feed.feed_frame(bytes([C.MSG_NEW_TURN, 0]))
    assert feed.frames == 1
    assert feed.refresh_packets == 8  # mzone+szone, both players, both viewers
    assert ledger.turn == 1
    feed.feed_frame(chaining(4321, 1, C.LOCATION_MZONE, 3, C.POS_FACEUP))
    assert feed.input_codes(0) == {4321} and feed.input_codes(1) == {4321}
    assert ledger.identity(0, Slot(1, C.LOCATION_MZONE, 3)).code == 4321
    assert sum(1 for item in feed.applied if not item["refresh"]) == 4  # NEW_TURN + CHAINING, both seats


def test_feed_accepts_a_public_hand_refresh_to_the_opponent():
    """The EDOPro host's public hand refresh names an is_public hand card; it is a disclosure."""
    duel = FakeDuel([CardState(0, C.LOCATION_HAND, 0, code=37351133, position=C.POS_FACEDOWN, public=True)])
    ledger = VisibilityLedger()
    feed = VF.EdoproV2Feed(duel, ledger)
    begin(ledger, feed)
    feed.feed_frame(bytes([C.MSG_SHUFFLE_HAND, 0]) + struct.pack("<I", 1) + struct.pack("<I", 37351133))
    slot = Slot(0, C.LOCATION_HAND, 0)
    assert ledger.identity(1, slot).code == 37351133
    assert ledger.public(slot) is True
    assert feed.quarantine is None and feed.refused == []


def test_feed_quarantines_a_hidden_hand_refresh_to_the_opponent():
    """A hand code the core's filter would hide stays a breach (the ledger's own test covers the packet)."""
    ledger = VisibilityLedger()
    ledger.begin_duel(hand_sizes={0: 1})
    packet = (
        bytes([C.MSG_UPDATE_DATA, 0, C.LOCATION_HAND])
        + struct.pack("<I", 12)
        + struct.pack("<HI", 8, C.QUERY_CODE) + struct.pack("<I", 37351133)
        + struct.pack("<HI", 4, C.QUERY_END)
    )
    feed = VF.EdoproV2Feed(FakeDuel([]), ledger)
    with pytest.raises(VF.FeedRefused) as caught:
        feed._offer(Delivery(A.EDOPRO, 1, 1, packet, public=True), refresh=True)
    assert caught.value.reason == "unexpected_identity_disclosure"
    assert feed.quarantine == "unexpected_identity_disclosure"
    assert feed.refused and feed.refused[0]["refresh"] is True


def test_feed_skip_withholds_only_the_target_and_keeps_seen():
    duel = FakeDuel([])
    ledger = VisibilityLedger()
    feed = VF.EdoproV2Feed(duel, ledger, skip=lambda d: d.seat == 1 and d.raw[0] == C.MSG_CHAINING)
    begin(ledger, feed)
    feed.feed_frame(chaining(777, 0, C.LOCATION_MZONE, 1, C.POS_FACEUP))
    assert feed.input_codes(1) == {777}  # the seat was told; the fold withheld it
    assert ledger.identity(1, Slot(0, C.LOCATION_MZONE, 1)) is None
    assert ledger.identity(0, Slot(0, C.LOCATION_MZONE, 1)).code == 777


def test_feed_reports_an_adapter_refusal_as_a_quarantine():
    duel = FakeDuel([])
    ledger = VisibilityLedger()
    feed = VF.EdoproV2Feed(duel, ledger)
    begin(ledger, feed)
    with pytest.raises(VF.FeedRefused) as caught:
        feed.feed_frame(bytes([C.MSG_SHUFFLE_SET_CARD, 0, C.LOCATION_MZONE]))
    assert caught.value.reason == "adapter_no_overlay_row_binding"
    assert feed.quarantine == "adapter_no_overlay_row_binding"


# --- board witness -----------------------------------------------------------------------------------


def test_board_snapshot_shape_and_position_class():
    class Duel:
        rows: ClassVar[dict] = {
            (0, C.LOCATION_MZONE): [CardState(0, C.LOCATION_MZONE, 1, code=5, position=C.POS_FACEUP_ATTACK)],
            (1, C.LOCATION_SZONE): [CardState(1, C.LOCATION_SZONE, 0, code=6, position=C.POS_FACEDOWN)],
            (0, C.LOCATION_GRAVE): [CardState(0, C.LOCATION_GRAVE, 0, code=7)],
            (0, C.LOCATION_DECK): [CardState(0, C.LOCATION_DECK, 0, code=8), CardState(0, C.LOCATION_DECK, 1)],
        }

        def query_location(self, player, location, flags=None):
            return Duel.rows.get((player, location), [])

    board = VF.board_snapshot(Duel())
    assert board[0]["mzone"] == {1: (5, 1)}
    assert board[1]["szone"] == {0: (6, "down")}
    assert board[0]["gy"][7] == 1 and board[0]["deck"] == 2
    assert VF.position_class(C.LOCATION_SZONE, C.POS_FACEUP) == "up"


def test_config_from_start_maps_the_line():
    line = {
        "main0": [1, 2], "extra0": [3], "main1": [4], "extra1": [5], "seed": 7,
        "hand": 5, "draw": 1, "lp": 8000, "setup": [],
    }  # fmt: skip
    config = VF.config_from_start(line)
    assert (config.deck0.main, config.deck0.extra, config.deck1.main) == ([1, 2], [3], [4])
    assert config.seed == 7 and config.shuffle is False and config.setup == ()
