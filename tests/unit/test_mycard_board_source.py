"""The MyCard board source and the mount's observation checks, on hand-derived bytes.

Fixtures in `tests/fixtures/backend/mycard/mount/` are written from the pinned writers
(`core/ocgapi.cpp:310-350`, `core/card.cpp:390-402`, `core/playerop.cpp:345-379`) and from
`docs/design/obs_spec.md`; nothing here reads a parser's own output back as truth.
"""

from __future__ import annotations

import ctypes as ct
import json
import struct
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from decklight.engine import actions as A
from decklight.engine import constants as C
from decklight.engine.obs import Board, build_obs, history_entry
from decklight.mycard import board_source as BS
from decklight.mycard import field_info as FI
from decklight.mycard import legacy

FIX = Path(__file__).resolve().parents[1] / "fixtures/backend/mycard/mount"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


# --- independent writers (from the pinned core, not from the modules under test) ------------------


def pack_record(code: int, con: int, loc: int, seq: int, pos: int, *, type_: int = 0x21,
                level: int = 4, attribute: int = 0x10, race: int = 1, attack: int = 1000,
                defense: int = 1000, overlay: tuple[int, ...] = (), owner: int | None = None,
                status: int = 0) -> bytes:  # fmt: skip
    """One `get_infos` record (`card.cpp:160-260`, `legacy.QUERY_FLAGS` order)."""
    fields = [code, pos << 24, type_, level, 0, attribute, race, attack, defense, attack, defense]
    body = struct.pack("<11I", *[v & 0xFFFFFFFF for v in fields])
    body += struct.pack("<I", len(overlay)) + b"".join(struct.pack("<I", c) for c in overlay)
    body += struct.pack("<6I", con if owner is None else owner, status, 0, 0, 0, 0)
    return struct.pack("<II", 8 + len(body), legacy.QUERY_FLAGS) + body


def pack_location(records: list[bytes | None]) -> bytes:
    return b"".join(struct.pack("<I", 4) if r is None else r for r in records)


class StubLib:
    def __init__(self, data: bytes) -> None:
        self.data = data

        def query_field_info(pd, buf) -> int:  # a plain function accepts `.argtypes` like ctypes
            ct.memmove(buf, data, len(data))
            return len(data)

        self.query_field_info = query_field_info


class StubCore:
    def __init__(self, locations: dict, info: bytes) -> None:
        self.locations = locations
        self.lib = StubLib(info)
        self.asked: list[tuple[int, int]] = []

    def query_field(self, pd, player: int, location: int, flags: int) -> bytes:
        self.asked.append((player, location))
        return self.locations.get((player, location), b"")


class StubState:
    def __init__(self, locations: dict, deck: list[int], extra: list[int]) -> None:
        self.locations = locations
        self.deck_list = Counter(deck)
        self.extra_list = list(extra)

    def query_location(self, player: int, location: int):
        return self.locations.get((player, location), [])


def memory():
    return SimpleNamespace(known=[[0] * 60, [0] * 60], slot=[[True] * 60, [True] * 60])


def source_for(info: bytes, locations: dict) -> tuple[BS.MyCardBoardSource, StubCore]:
    core = StubCore(locations, info)
    fold = FI.MetaFold(turn=2, phase=0x80, first_player=0, turn_player=1)
    return BS.MyCardBoardSource(core, 1, fold, memory()), core


# --- field_info -----------------------------------------------------------------------------------


def test_field_info_fixture_matches_hand_layout():
    fixture = load("field_info.json")
    info = FI.parse_field_info(bytes.fromhex(fixture["hex"]))
    want = fixture["expect"]
    assert info.rule == want["rule"]
    assert list(info.lp) == want["lp"]
    for player in (0, 1):
        for i, zone in enumerate(want["mzone"][player]):
            got = info.mzone[player][i]
            assert (None if got is None else [got.position, got.overlays]) == (
                None if zone is None else [zone["position"], zone["overlays"]]
            )
        for i, zone in enumerate(want["szone"][player]):
            got = info.szone[player][i]
            assert (None if got is None else [got.position, got.overlays]) == (
                None if zone is None else [zone["position"], zone["overlays"]]
            )
        assert list(info.counts[player]) == want["counts"][player]
    assert len(info.chain) == len(want["chain"])
    for got, link in zip(info.chain, want["chain"], strict=True):
        assert {
            "code": got.code, "controller": got.controller, "location": got.location,
            "sequence": got.sequence, "position": got.position,
            "triggering_controller": got.triggering_controller,
            "triggering_location": got.triggering_location,
            "triggering_sequence": got.triggering_sequence, "description": got.description,
        } == link  # fmt: skip


def test_field_info_rejects_truncated_and_wrong_type():
    raw = bytes.fromhex(load("field_info.json")["hex"])
    with pytest.raises(FI.FieldInfoError):
        FI.parse_field_info(raw[:-3])
    with pytest.raises(FI.FieldInfoError):
        FI.parse_field_info(b"\x00" + raw[1:])
    with pytest.raises(FI.FieldInfoError):
        FI.parse_field_info(raw + b"\x00")


def test_meta_fold_turn_phase_first_player():
    fold = FI.MetaFold()
    fold.fold(bytes([C.MSG_NEW_TURN, 1]))
    fold.fold(bytes([C.MSG_NEW_PHASE]) + struct.pack("<H", 0x80))
    assert (fold.turn, fold.phase, fold.first_player, fold.turn_player) == (1, 0x80, 1, 1)
    fold.fold(bytes([C.MSG_NEW_TURN, 0]))
    assert (fold.turn, fold.turn_player, fold.first_player) == (2, 0, 1)


# --- board source ---------------------------------------------------------------------------------


def test_board_source_queries_mycard_layout():
    fixture = load("field_info.json")
    hand = pack_location([pack_record(111, 0, C.LOCATION_HAND, 0, 0)])
    szone = pack_location([pack_record(222, 1, C.LOCATION_SZONE, 1, C.POS_FACEUP, type_=0x20002)])
    src, core = source_for(bytes.fromhex(fixture["hex"]), {(0, C.LOCATION_HAND): hand,
                                                          (1, C.LOCATION_SZONE): szone})  # fmt: skip
    (lp0, lp1), chain = src.field_state()
    assert (lp0, lp1) == (8000, 7000)
    assert len(chain) == 1 and chain[0].code == 11259375 and chain[0].location == C.LOCATION_SZONE
    rows = src.query_location(0, C.LOCATION_HAND)
    assert [(c.code, c.controller, c.location, c.sequence) for c in rows if c] == [
        (111, 0, C.LOCATION_HAND, 0)
    ]
    assert src.turn == 2 and src.phase == 0x80 and src.first_player == 0 and src.turn_player == 1
    assert (0, C.LOCATION_HAND) in core.asked


# --- hidden select / obs --------------------------------------------------------------------------


def hidden_board_and_obs():
    fixture = load("hidden_select.json")
    info = load("field_info.json")["hex"]
    locations = {
        (0, C.LOCATION_HAND): pack_location([pack_record(111, 0, C.LOCATION_HAND, 0, 0)]),
        (1, C.LOCATION_SZONE): pack_location(
            [None, pack_record(222, 1, C.LOCATION_SZONE, 1, C.POS_FACEUP, type_=0x20002)]
        ),
    }
    src, _ = source_for(bytes.fromhex(info), locations)
    board = Board(src, fixture["seat"])
    raw = legacy.parse_select(bytes.fromhex(fixture["hex"]))
    hidden = legacy.hide_select(legacy.parse_select(bytes.fromhex(fixture["hex"])))
    dec = A.make_decision(hidden, {}, lambda: ())
    opts = dec.options()
    state = StubState(locations, [111, 333], [])
    view = SimpleNamespace(state=state)
    own_opt = next(o for o in opts if o.card and o.card.controller == fixture["seat"])
    opp_opt = next(o for o in opts if o.card and o.card.controller != fixture["seat"])
    hist = [history_entry(board, own_opt, hidden.type, 0, 2, 0x80)]
    hist.append(history_entry(board, opp_opt, hidden.type, 0, 2, 0x80))
    obs = build_obs(board, dec, opts, hist, src)
    return fixture, board, raw, hidden, dec, opts, own_opt, opp_opt, view, obs


def test_hidden_select_option_code_is_zero_and_canonical_bytes_equal():
    fixture, board, raw, hidden, _dec, opts, own_opt, opp_opt, _view, obs = hidden_board_and_obs()
    assert [o.kind for o in opts] == [A.Kind.ACTIVATE, A.Kind.ACTIVATE, A.Kind.PASS]
    assert list(hidden.chains[0].card) == list(raw.chains[0].card)  # hide_select leaves chain codes
    assert int(board.option_code(opp_opt)) == 0
    assert int(board.option_code(own_opt)) == fixture["expect"]["codes"][1]
    assert obs["actions"][fixture["expect"]["opponent_option"], 2] == 0
    assert obs["actions"][fixture["expect"]["own_option"], 2] == 222
    # the hidden and raw messages encode to the same native bytes (readers use indices)
    d = A.make_decision(hidden, {}, lambda: ())
    canonical = d.choose(fixture["expect"]["own_option"])
    from decklight.mycard.responses import encode

    assert encode(hidden, canonical).native == encode(raw, canonical).native
    assert BS.code_violations(obs, {222, 111, 333, 11259375}) == []


def test_card_rows_keep_mask_and_zero_hidden_identity():
    _fixture, board, _raw, _hidden, _dec, _opts, own_opt, opp_opt, _view, obs = hidden_board_and_obs()
    opp_row = board.row_of(opp_opt.card)
    own_row = board.row_of(own_opt.card)
    assert opp_row >= 0 and own_row >= 0
    assert obs["card_mask"][opp_row] and obs["card_mask"][own_row]
    assert obs["cards"][opp_row, 0] == 0
    assert obs["cards"][own_row, 0] == 222
    assert obs["cards"][:, 6].max() <= 1
    # a client-visible code outside the allowed set is reported on every code column that holds it
    leaked = {(v["key"], v["col"]) for v in BS.code_violations(obs, {333})}
    assert leaked == {("cards", 0), ("chain", 1), ("actions", 2), ("history", 2), ("obs_history", 2)}


def test_private_history_entries_are_blanked():
    """A foreign private entry loses its code columns; the seat's own entry keeps them."""
    from decklight.engine.obs import HistoryEntry, build_obs, history_entry

    _fixture, board, _raw, hidden, dec, opts, own_opt, opp_opt, _view, _obs = hidden_board_and_obs()
    src, _ = source_for(bytes.fromhex(load("field_info.json")["hex"]), {})
    row = board.option_row(opp_opt, hidden.type, 0)
    row[1] = -1
    foreign = HistoryEntry(row, actor=0, turn=2, phase=0x80, public=False)
    own = history_entry(board, own_opt, hidden.type, 0, 2, 0x80)
    obs = build_obs(board, dec, opts, [foreign, own], src)
    assert obs["history_mask"].sum() == 2
    assert obs["history"][0, 2] == 222  # our own most recent entry
    assert obs["history"][1, 2] == 0 and obs["history"][1, 3] == 0 and obs["history"][1, 4] == 0
    assert obs["obs_history"][1, 2] == 0


def test_history_masking_checked_from_entries():
    from decklight.engine.obs import HistoryEntry, build_obs, history_entry

    _fixture, board, _raw, hidden, dec, opts, own_opt, opp_opt, _view, _obs = hidden_board_and_obs()
    src, _ = source_for(bytes.fromhex(load("field_info.json")["hex"]), {})
    row = board.option_row(opp_opt, hidden.type, 0)
    row[1] = -1
    foreign = HistoryEntry(row, actor=0, turn=2, phase=0x80, public=False)
    own = history_entry(board, own_opt, hidden.type, 0, 2, 0x80)
    obs = build_obs(board, dec, opts, [foreign, own], src)
    assert BS.history_masking_violations(obs, [foreign, own], 1) == []
    obs["history"][1, 2] = 111  # the foreign private entry's code must never survive
    bad = BS.history_masking_violations(obs, [foreign, own], 1)
    assert bad and bad[0]["index"] == 1 and bad[0]["col"] == 2


def test_duplicate_passcode_hidden_row_is_flagged():
    """Slot-level negative control: membership alone cannot tell two copies of one passcode apart."""
    _fixture, board, _raw, _hidden, _dec, _opts, _own, opp_opt, _view, obs = hidden_board_and_obs()
    assert BS.row_identity_violations(board, obs) == []
    opp_row = board.row_of(opp_opt.card)
    obs["cards"][opp_row, 0] = 222  # the same passcode as the visible own card
    assert BS.code_violations(obs, {111, 222, 333, 11259375}) == []  # membership passes
    bad = BS.row_identity_violations(board, obs)
    assert bad and bad[0]["row"] == opp_row and bad[0]["issue"] == "invisible row kept a code"


def test_chain_fixture():
    fixture = load("chain_public.json")
    for case in fixture["cases"]:
        chain = np.array(case["obs_chain"], dtype=np.int32)
        mask = np.array(case["chain_mask"], dtype=bool)
        checked, bad, links = BS.chain_code_mismatches(chain, mask, case["client_trace"])
        assert {"checked": checked, "mismatches": bad, "links": links} == case["expect"]


def test_chain_rows_use_query_codes_and_compare_to_client_trace():
    obs = hidden_board_and_obs()[-1]
    assert obs["chain"][0, 1] == 11259375  # the query_field_info link
    assert BS.chain_code_mismatches(obs["chain"], obs["chain_mask"], [11259375]) == (True, [], 1)
    assert BS.chain_code_mismatches(obs["chain"], obs["chain_mask"], [999]) == (True, [0], 1)


# --- schema / divergence --------------------------------------------------------------------------


def test_schema_fixture_matches_expected_contract():
    fixture = load("obs_schema.json")
    want = {row["key"]: (tuple(row["shape"]), np.dtype(row["dtype"])) for row in fixture["keys"]}
    assert want == BS.EXPECTED
    assert fixture["obs_version"] == 1


def synthetic_obs() -> dict:
    obs = {
        "cards": np.zeros((160, 21), np.int32),
        "card_mask": np.zeros(160, bool),
        "card_known": np.zeros(160, np.uint8),
        "known_code": np.zeros(160, np.int32),
        "global": np.zeros(24, np.int32),
        "chain": np.zeros((16, 5), np.int32),
        "chain_mask": np.zeros(16, bool),
        "actions": np.zeros((64, 10), np.int32),
        "action_mask": np.zeros(64, bool),
        "history": np.zeros((32, 13), np.int32),
        "history_mask": np.zeros(32, bool),
        "hist_long": np.zeros((512, 13), np.int32),
        "hist_long_mask": np.zeros(512, bool),
        "obs_history": np.zeros((32, 13), np.int32),
        "obs_history_mask": np.zeros(32, bool),
    }
    obs["global"][23] = 1
    obs["card_mask"][:3] = True
    obs["action_mask"][:2] = True
    return obs


def test_schema_problems_pass_and_fail_loud():
    obs = synthetic_obs()
    assert BS.schema_problems(obs, 2, 3, 0) == []
    bad = synthetic_obs()
    bad["global"][23] = 2
    bad["global"][22] = 1
    bad["cards"][0, 6] = 2
    bad["action_mask"][:] = True
    problems = BS.schema_problems(bad, 2, 3, 0)
    assert any("OBS_VERSION" in p for p in problems)
    assert any("global[22]" in p for p in problems)
    assert any("cards[...,6]" in p for p in problems)
    assert any("action_mask.sum()" in p for p in problems)


def test_client_codes_and_public_divergence():
    _fixture, board, *_rest = hidden_board_and_obs()
    locations = {
        (0, C.LOCATION_HAND): [legacy.parse_field(
            pack_location([pack_record(111, 0, C.LOCATION_HAND, 0, 0)]), 0, C.LOCATION_HAND)[0]],
        (1, C.LOCATION_SZONE): [legacy.parse_field(
            pack_location([pack_record(222, 1, C.LOCATION_SZONE, 1, C.POS_FACEUP, type_=0x20002)]),
            1, C.LOCATION_SZONE)[0]],
    }
    view = SimpleNamespace(state=StubState(locations, [111, 333], []))
    assert BS.client_codes(view) >= {111, 222, 333}
    divergence = BS.public_divergence(board, view)
    # the message-derived board knows the opponent hand code 111 that the query board hides
    assert divergence["rows"] >= 0
    assert set(divergence) == {"rows", "only_query", "only_client", "detail"}
