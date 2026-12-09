"""Player-view v2 visibility ledger and seat-source checkpoint (ADR 0013 §4.3.1).

Pure tests: no core load, no replay, no eval. The fixtures are the paired writer messages
under `tests/fixtures/backend/mycard/` (canonical `expected_hex` checked by the independent
`pack_expected.pack`) plus explicitly labelled hand-derived writer messages. The scenario
runner expands core frames with `player_view_adapter.deliveries_from_frames`, then folds the
result through the ledger. Private refresh packets are explicit deliveries because they are
host-side, not core frames.
"""

from __future__ import annotations

import importlib.util
import json
import struct
from pathlib import Path

import pytest

from decklight.edopro import filter as F
from decklight.engine import constants as C
from decklight.engine import player_view_adapter as A
from decklight.engine.player_view import (
    AmbiguousRow,
    Delivery,
    Slot,
    StaleGrant,
    UnsupportedVisibility,
    VisibilityLedger,
    fold,
)
from decklight.engine.query import CardState

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests/fixtures/backend/player_view"
SCENARIOS = FIX / "scenarios.json"
MANIFEST = FIX / "manifest.json"


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _pack_module():
    spec = importlib.util.spec_from_file_location(
        "player_view_pack_expected", ROOT / "tests/fixtures/backend/pack_expected.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PACK = _pack_module()


def _slot(row: list[int]) -> Slot:
    return Slot(int(row[0]), int(row[1]), int(row[2]), int(row[3]) if len(row) > 3 else 0)


def _setup_ints(setup: dict) -> dict:
    out = {}
    for key in ("deck_lists", "deck_counts", "extra_counts", "hand_sizes"):
        if key in setup:
            value = setup[key]
            if key == "deck_lists":
                out[key] = {int(s): list(codes) for s, codes in value.items()}
            else:
                out[key] = {int(s): int(n) for s, n in value.items()}
    return out


def _apply_frame(ledger: VisibilityLedger, backend: str, raw: bytes, index: int) -> None:
    for delivery in A.deliveries_from_frames(backend, [(index, raw)]):
        ledger.apply(delivery)


def _check(ledger: VisibilityLedger, check: dict) -> None:
    kind = check["kind"]
    if kind == "identity":
        grant = ledger.identity(check["seat"], _slot(check["slot"]))
        if check["code"]:
            assert grant is not None, check
            assert grant.code == check["code"], check
        else:
            assert grant is None, check
    elif kind == "stats":
        stats = ledger.stats(check["seat"], _slot(check["slot"]))
        assert (stats is not None) is check["present"], check
    elif kind == "public":
        assert ledger.public(_slot(check["slot"])) is check["value"], check
    elif kind == "memory":
        mem = ledger.memory(check["seat"], _slot(check["slot"]))
        if check["code"]:
            assert mem is not None and mem.code == check["code"], check
        else:
            assert mem is None, check
    elif kind == "floating":
        assert ledger.floating(check["seat"], check["location"], check["code"]) == check["count"], check
    elif kind == "deck_list_count":
        assert ledger.deck_list_count(check["seat"], check["code"]) == check["count"], check
    elif kind == "event_public":
        assert ledger.event_public(check["index"]) is check["value"], check
    elif kind == "event_visible":
        assert ledger.event_visible_to(check["seat"], check["index"]) is check["value"], check
    elif kind == "slots_for_code":
        got = [
            [s.controller, s.location, s.sequence]
            for s in ledger.slots_for_code(check["seat"], check["code"], check["location"])
        ]
        assert got == check["slots"], check
    elif kind == "no_code_only":
        with pytest.raises(AmbiguousRow) as exc:
            ledger.grant_for_code(check["seat"], check["code"])
        assert exc.value.reason == check["reason"]
    elif kind == "refusal":
        assert check["reason"] in [r.reason for r in ledger.refusals()], check
    else:  # pragma: no cover - fixture typo
        raise AssertionError(f"unknown check kind {kind}")


def _fold_scenario(scenario: dict, backend: str) -> VisibilityLedger:
    ledger = VisibilityLedger()
    ledger.begin_duel(**_setup_ints(scenario.get("setup", {})))
    checks = scenario["checks"]
    for step_no, step in enumerate(scenario["steps"]):
        if "fields" in step:
            assert PACK.pack(step["fields"]).hex() == step["hex"], step
        raw = bytes.fromhex(step["hex"])
        if step["kind"] == "frame":
            _apply_frame(ledger, backend, raw, step["index"])
        elif step["kind"] == "packet":
            ledger.apply(
                Delivery(
                    backend=step.get("backend", "canonical"),
                    seat=step["seat"],
                    index=step["index"],
                    raw=raw,
                    public=bool(step.get("public", False)),
                    origin=step.get("provenance", ""),
                )
            )
        else:  # pragma: no cover - fixture typo
            raise AssertionError(f"unknown step kind {step['kind']}")
        for check in checks:
            if check.get("after_step") == step_no:
                _check(ledger, check)
    for check in checks:
        if "after_step" not in check:
            _check(ledger, check)
    return ledger


SCENARIOS_DATA = _load(SCENARIOS)


@pytest.mark.unit
@pytest.mark.parametrize("scenario", SCENARIOS_DATA["scenarios"], ids=lambda s: s["id"])
def test_scenarios_hold_for_both_seat_sources(scenario):
    for backend in (A.MYCARD, A.EDOPRO):
        if "expect_raise" in scenario:
            with pytest.raises(UnsupportedVisibility) as exc:
                _fold_scenario(scenario, backend)
            assert exc.value.reason == scenario["expect_raise"]["reason"], (scenario["id"], backend)
        else:
            _fold_scenario(scenario, backend)


@pytest.mark.unit
def test_manifest_pins_evidence_and_native_capture_status():
    manifest = _load(MANIFEST)
    assert manifest["schema"] == "adr13-player-view-v2-fixture-manifest-v1"
    pins = manifest["pins"]
    assert pins["mycard_source_rev"].startswith("1f7769cd")
    assert pins["mycard_oracle_sha256"].startswith("1b949fe5")
    assert pins["edopro_checkout"]
    for name in ("mycard", "edopro"):
        assert manifest["native_capture"][name]["status"] == "absent"
        assert manifest["native_capture"][name]["proof_needed"]
    # a fixture may only claim a native pin when the file is present and hashes as claimed
    for entry in manifest["evidence"]["canonical_messages"]:
        if "native_bin_sha256" in entry:
            import hashlib

            path = ROOT / entry["native_bin"]
            assert path.is_file(), entry
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["native_bin_sha256"], entry
    assert {g["id"] for g in manifest["gaps"]} == {g["id"] for g in A.GAPS}


@pytest.mark.unit
def test_adapter_mapping_covers_both_backends_and_declares_unsupported_classes():
    supported = {
        "START",
        "MOVE",
        "DRAW",
        "CONFIRM_CARDS",
        "CONFIRM_DECKTOP",
        "CONFIRM_EXTRATOP",
        "DECK_TOP",
        "POS_CHANGE",
        "SET",
        "SUMMONING",
        "SPSUMMONING",
        "FLIPSUMMONING",
        "SHUFFLE_HAND",
        "SHUFFLE_EXTRA",
        "SHUFFLE_DECK",
        "REVERSE_DECK",
        "SWAP_GRAVE_DECK",
        "CHAINING",
        "CHAIN_SOLVED",
        "CHAIN_NEGATED",
        "CHAIN_DISABLED",
        "CHAIN_END",
        "UPDATE_DATA",
        "UPDATE_CARD",
        "SHUFFLE_SET_CARD",
        "SWAP",
    }
    assert supported <= set(A.MAPPING)
    for name in supported:
        assert set(A.MAPPING[name]) == {A.MYCARD, A.EDOPRO}, name
        for backend in (A.MYCARD, A.EDOPRO):
            entry = A.MAPPING[name][backend]
            assert entry["source"], (name, backend)
            assert entry["status"] in {
                "native",
                "declared-divergence",
                "reference-unavailable",
                "unsupported",
            }, (name, backend)
    assert A.MAPPING["SWAP_GRAVE_DECK"][A.EDOPRO]["status"] == "unsupported"
    assert A.MAPPING["CONFIRM_CARDS"][A.MYCARD]["status"] == "declared-divergence"
    assert A.MAPPING["CONFIRM_CARDS"][A.EDOPRO]["status"] == "declared-divergence"
    for backend in (A.MYCARD, A.EDOPRO):
        assert A.NATIVE_CAPTURE[backend]["status"] == "absent"
    assert {g["id"] for g in A.GAPS} == {
        "mycard-face-down-sp-spsummon-owner",
        "edopro-effect-public-set",
        "mycard-confirm-extra-both",
        "hand-draw-sequence",
        "summon-set-source-hand",
        "overlay-and-swap",
    }


@pytest.mark.unit
def test_public_disclosure_classes_are_explicit_per_backend():
    summon = bytes.fromhex("3c1a77060000040000000001000000")
    spsummon_down = bytes.fromhex("3e1a77060001040000000008000000")
    confirm_deck = bytes.fromhex("1f00010000001a770600010100000000")
    confirm_hand = bytes.fromhex("1f00010000001a770600010200000000")
    confirm_extra = PACK.pack(
        {
            "type": C.MSG_CONFIRM_CARDS,
            "edopro_fields": {
                "viewer": 0,
                "count": 1,
                "cards": [{"code": 423706, "controller": 1, "location": C.LOCATION_EXTRA, "sequence": 0}],
            },
        }
    )
    pos_down = bytes.fromhex("351a7706000004000108")
    assert A.public_disclosure(summon) is True
    assert A.public_disclosure(spsummon_down) is False
    assert A.public_disclosure(confirm_deck) is False
    assert A.public_disclosure(confirm_hand) is True
    assert A.public_disclosure(confirm_extra, A.MYCARD) is True
    assert A.public_disclosure(confirm_extra, A.EDOPRO) is False
    assert A.public_disclosure(pos_down) is False
    assert A.public_disclosure(bytes.fromhex("2001")) is False


@pytest.mark.unit
def test_adapter_delivers_both_seat_copies_or_native_private_copies():
    summon = bytes.fromhex("3c1a77060000040000000001000000")
    public = list(A.deliveries_from_frames(A.EDOPRO, [(7, summon)]))
    assert [d.seat for d in public] == [0, 1]
    assert all(d.public and d.index == 7 for d in public)
    assert all(struct.unpack_from("<I", d.raw, 1)[0] == 423706 for d in public)

    deck_confirm = bytes.fromhex("1f00010000001a770600010100000000")
    edo = list(A.deliveries_from_frames(A.EDOPRO, [(8, deck_confirm)]))
    assert [d.seat for d in edo] == [0]
    assert edo[0].public is False
    my = list(A.deliveries_from_frames(A.MYCARD, [(8, deck_confirm)]))
    # MyCard's filter would also give the owner the DECK confirm; the adapter drops that
    # non-native copy (A-B3/m-3) rather than letting it create a grant.
    assert [d.seat for d in my] == [0]

    extra = bytearray(deck_confirm)
    extra[11] = C.LOCATION_EXTRA
    edo_extra = list(A.deliveries_from_frames(A.EDOPRO, [(9, bytes(extra))]))
    assert [d.seat for d in edo_extra] == [0]
    assert edo_extra[0].public is False
    my_extra = list(A.deliveries_from_frames(A.MYCARD, [(9, bytes(extra))]))
    assert {d.seat for d in my_extra} == {0, 1}
    owner = next(d for d in my_extra if d.seat == 1)
    assert owner.public is True


@pytest.mark.unit
def test_mycard_extra_self_confirm_synthesises_the_second_native_seat():
    raw = PACK.pack(
        {
            "type": C.MSG_CONFIRM_CARDS,
            "edopro_fields": {
                "viewer": 1,
                "count": 1,
                "cards": [{"code": 55144522, "controller": 1, "location": C.LOCATION_EXTRA, "sequence": 0}],
            },
        }
    )
    my = list(A.deliveries_from_frames(A.MYCARD, [(1, raw)]))
    assert {d.seat for d in my} == {0, 1}
    ledger = fold(my)
    slot = Slot(1, C.LOCATION_EXTRA, 0)
    assert ledger.identity(0, slot).code == 55144522
    assert ledger.identity(1, slot).code == 55144522
    assert ledger.public(slot) is True
    edo = list(A.deliveries_from_frames(A.EDOPRO, [(1, raw)]))
    assert [d.seat for d in edo] == [1]
    edo_ledger = fold(edo)
    assert edo_ledger.identity(0, slot) is None
    assert edo_ledger.public(slot) is False


@pytest.mark.unit
def test_pile_sizes_update_once_and_draw_slots_use_the_pre_draw_length():
    draw = struct.pack("<BBI", C.MSG_DRAW, 0, 1) + struct.pack("<II", 423706, C.POS_FACEDOWN)
    deliveries = list(A.deliveries_from_frames(A.EDOPRO, [(1, draw)]))
    assert [d.seat for d in deliveries] == [0, 1]
    for order in (deliveries, list(reversed(deliveries))):
        ledger = VisibilityLedger()
        ledger.begin_duel(hand_sizes={0: 2, 1: 2}, deck_counts={0: 5, 1: 5})
        for delivery in order:
            ledger.apply(delivery)
        assert ledger.pile_size(0, C.LOCATION_HAND) == 3
        assert ledger.pile_size(1, C.LOCATION_HAND) == 2
        assert ledger.pile_size(0, C.LOCATION_DECK) == 4
        assert ledger.pile_size(1, C.LOCATION_DECK) == 5
        assert ledger.identity(0, Slot(0, C.LOCATION_HAND, 2)).code == 423706
        assert ledger.identity(1, Slot(0, C.LOCATION_HAND, 2)) is None


@pytest.mark.unit
def test_new_turn_increments_once_for_both_seat_copies():
    ledger = fold(
        list(
            A.deliveries_from_frames(
                A.EDOPRO,
                [
                    (1, bytes([C.MSG_NEW_TURN, 0])),
                    (2, bytes([C.MSG_NEW_TURN, 1])),
                ],
            )
        )
    )
    assert ledger.turn == 2
    assert ledger.turn_player == 1


@pytest.mark.unit
def test_move_pile_sizes_update_once_for_both_seat_copies():
    move = PACK.pack(
        {
            "type": C.MSG_MOVE,
            "edopro_fields": {
                "code": 423706,
                "from": {
                    "controller": 0,
                    "location": C.LOCATION_HAND,
                    "sequence": 0,
                    "position": C.POS_FACEDOWN,
                },
                "to": {
                    "controller": 0,
                    "location": C.LOCATION_MZONE,
                    "sequence": 0,
                    "position": C.POS_FACEUP_ATTACK,
                },
                "reason": C.REASON_SUMMON,
            },
        }
    )
    deliveries = list(A.deliveries_from_frames(A.EDOPRO, [(1, move)]))
    assert [d.seat for d in deliveries] == [0, 1]
    for order in (deliveries, list(reversed(deliveries))):
        ledger = VisibilityLedger()
        ledger.begin_duel(hand_sizes={0: 2, 1: 2})
        for delivery in order:
            ledger.apply(delivery)
        assert ledger.pile_size(0, C.LOCATION_HAND) == 1
        assert ledger.pile_size(1, C.LOCATION_HAND) == 2
        assert ledger.identity(0, Slot(0, C.LOCATION_MZONE, 0)).code == 423706
        assert ledger.public(Slot(0, C.LOCATION_MZONE, 0)) is True


@pytest.mark.unit
def test_old_native_bytes_are_not_accepted_as_canonical():
    old_move = (ROOT / "tests/fixtures/backend/mycard/MOVE.bin").read_bytes()
    stream = A.SeatStream(A.MYCARD, 0, [old_move], source="mycard/MOVE.bin")
    with pytest.raises(A.AdapterRefused) as exc:
        for _delivery in A.seat_deliveries(stream):
            pass
    assert exc.value.reason == "not_canonical_layout"

    ledger = VisibilityLedger()
    ledger.begin_duel()
    # even if an adapter is bypassed, the ledger refuses the old bytes, never grants from them
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.MYCARD, 0, 1, old_move))
    assert exc.value.reason == "malformed_message"


@pytest.mark.unit
def test_stale_grant_after_conceal():
    ledger = VisibilityLedger()
    ledger.begin_duel()
    _apply_frame(ledger, A.EDOPRO, bytes.fromhex("3c1a77060000040000000001000000"), 1)
    grant = ledger.identity(0, Slot(0, C.LOCATION_MZONE, 0))
    assert grant is not None and grant.code == 423706
    assert ledger.validate(grant) is grant
    _apply_frame(ledger, A.EDOPRO, bytes.fromhex("351a7706000004000108"), 2)
    with pytest.raises(StaleGrant) as exc:
        ledger.validate(grant)
    assert exc.value.reason == "stale_grant"


@pytest.mark.unit
def test_unsupported_visibility_fails_closed():
    shuffle_set = bytes.fromhex(
        _load(ROOT / "tests/fixtures/backend/mycard/SHUFFLE_SET_CARD.json")["expected_hex"]
    )
    ledger = VisibilityLedger()
    ledger.begin_duel()
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.MYCARD, 0, 1, shuffle_set))
    assert exc.value.reason == "unsupported_shuffle_set_card"

    swap = bytes.fromhex("2300")
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.MYCARD, 0, 2, swap))
    assert exc.value.reason == "unsupported_swap_grave_deck"

    unknown = bytes([0xFE, 0x00])
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.EDOPRO, 0, 3, unknown))
    assert exc.value.reason == "unsupported_message"

    pos_reveal = struct.pack("<BI", C.MSG_POS_CHANGE, 423706) + bytes([0, 4, 0, 8, 0x88])
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.MYCARD, 0, 4, pos_reveal))
    assert exc.value.reason == "unsupported_pos_reveal"

    overlay_move = PACK.pack(
        {
            "type": C.MSG_MOVE,
            "edopro_fields": {
                "code": 423706,
                "from": {
                    "controller": 0,
                    "location": C.LOCATION_MZONE,
                    "sequence": 0,
                    "position": C.POS_FACEUP_ATTACK,
                },
                "to": {"controller": 0, "location": C.LOCATION_OVERLAY, "sequence": 0, "position": 0},
                "reason": C.REASON_MATERIAL,
            },
        }
    )
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.EDOPRO, 0, 5, overlay_move))
    assert exc.value.reason == "unsupported_overlay_binding"


@pytest.mark.unit
def test_draw_without_hand_length_is_row_unbound_not_inferred():
    ledger = VisibilityLedger()  # deliberately no begin_duel: mid-hand prefix, length unknown
    draw = struct.pack("<BBI", C.MSG_DRAW, 0, 1) + struct.pack("<II", 423706, C.POS_FACEDOWN)
    ledger.apply(Delivery(A.EDOPRO, 0, 1, draw))
    assert ledger.identity(0, Slot(0, C.LOCATION_HAND, 0)) is None
    assert ledger.quarantine_reason() == "row_unbound"
    assert [r.reason for r in ledger.refusals()] == ["row_unbound"]


@pytest.mark.unit
def test_refresh_stats_and_private_refresh_do_not_create_public_identity():
    code = 423706
    public_card = CardState(
        0,
        C.LOCATION_MZONE,
        0,
        code=code,
        position=C.POS_FACEUP_ATTACK,
        type=C.TYPE_MONSTER,
        attribute=C.ATTRIBUTE_DARK,
        level=4,
        attack=1800,
        defense=1200,
        public=True,
    )
    packet = F.encode_update_data(0, C.LOCATION_MZONE, [public_card], public_only=True)
    ledger = VisibilityLedger()
    ledger.begin_duel()
    for seat in (0, 1):
        ledger.apply(Delivery(A.EDOPRO, seat, 1, packet, public=True))
    slot = Slot(0, C.LOCATION_MZONE, 0)
    assert ledger.identity(0, slot).code == code
    assert ledger.identity(1, slot).code == code
    assert ledger.public(slot) is True
    assert ledger.stats(1, slot) is not None
    assert ledger.stats(1, slot).attack == 1800

    private_card = CardState(
        1,
        C.LOCATION_HAND,
        0,
        code=55144522,
        position=C.POS_FACEDOWN,
        type=C.TYPE_MONSTER,
        attack=1000,
        defense=1000,
    )
    private = F.encode_update_data(1, C.LOCATION_HAND, [private_card], public_only=False)
    ledger2 = VisibilityLedger()
    ledger2.begin_duel()
    ledger2.apply(Delivery(A.EDOPRO, 1, 2, private, public=False))
    own = Slot(1, C.LOCATION_HAND, 0)
    assert ledger2.identity(1, own).code == 55144522
    assert ledger2.stats(1, own) is not None
    assert ledger2.public(own) is False
    assert ledger2.identity(0, own) is None


@pytest.mark.unit
def test_refresh_identity_without_stat_flags():
    code = 423706
    record = (
        struct.pack("<HI", 8, C.QUERY_CODE)
        + struct.pack("<I", code)
        + struct.pack("<HI", 8, C.QUERY_POSITION)
        + struct.pack("<I", C.POS_FACEUP_ATTACK)
        + struct.pack("<HI", 4, C.QUERY_END)
    )
    packet = bytes([C.MSG_UPDATE_CARD, 0, C.LOCATION_MZONE, 0]) + record
    ledger = VisibilityLedger()
    ledger.begin_duel()
    ledger.apply(Delivery(A.EDOPRO, 0, 1, packet, public=False))
    slot = Slot(0, C.LOCATION_MZONE, 0)
    assert ledger.identity(0, slot).code == code
    assert ledger.stats(0, slot) is None
    assert ledger.public(slot) is False


@pytest.mark.unit
def test_private_deck_confirm_is_identity_without_stats_and_not_public():
    packet = bytes.fromhex("1f00010000001a770600010100000000")
    ledger = VisibilityLedger()
    ledger.begin_duel()
    ledger.apply(Delivery(A.EDOPRO, 0, 1, packet, public=False))
    slot = Slot(1, C.LOCATION_DECK, 0)
    assert ledger.identity(0, slot).code == 423706
    assert ledger.stats(0, slot) is None
    assert ledger.public(slot) is False
    assert ledger.identity(1, slot) is None


def _public_hand_card(code: int = 27204313, *, public: bool = True, seq: int = 0) -> CardState:
    return CardState(
        0, C.LOCATION_HAND, seq, code=code, position=C.POS_FACEDOWN,
        type=C.TYPE_MONSTER, level=3, attack=1500, defense=1500, public=public,
    )  # fmt: skip


def _refresh_hand(ledger: VisibilityLedger, card: CardState, *, seat: int, index: int,
                  public: bool) -> None:  # fmt: skip
    packet = F.encode_update_data(0, C.LOCATION_HAND, [card], public_only=public)
    ledger.apply(Delivery(A.EDOPRO, seat, index, packet, public=public))


def _shuffle_hand(ledger: VisibilityLedger, seat: int, index: int, n: int) -> None:
    raw = bytes([C.MSG_SHUFFLE_HAND, 0]) + struct.pack("<I", n) + struct.pack(f"<{n}I", *([0] * n))
    for d in A.deliveries_from_frames(A.EDOPRO, [(index, raw)]):
        if d.seat == seat:
            ledger.apply(d)


@pytest.mark.unit
def test_public_hand_refresh_grants_the_opponent_a_public_identity():
    """EDOPro names a hidden hand card to the other seat only because the core marked it public."""
    code = 27204313
    ledger = VisibilityLedger()
    ledger.begin_duel(hand_sizes={0: 1})
    _refresh_hand(ledger, _public_hand_card(code), seat=1, index=1, public=True)
    slot = Slot(0, C.LOCATION_HAND, 0)
    assert ledger.identity(1, slot).code == code
    assert ledger.public(slot) is True
    assert ledger.public_code(slot) == code
    assert ledger.quarantine_reason() is None
    # the owner's own copy of the same refresh is private: it grants the owner, not a second public fact
    _refresh_hand(ledger, _public_hand_card(code), seat=0, index=2, public=False)
    assert ledger.identity(0, slot).code == code
    assert ledger.public(slot) is True


@pytest.mark.unit
def test_public_hand_refresh_ends_on_shuffle_and_on_move():
    code = 27204313
    slot = Slot(0, C.LOCATION_HAND, 0)
    shuffled = VisibilityLedger()
    shuffled.begin_duel(hand_sizes={0: 1})
    _refresh_hand(shuffled, _public_hand_card(code), seat=1, index=1, public=True)
    assert shuffled.public(slot) is True
    _shuffle_hand(shuffled, seat=1, index=2, n=1)
    assert shuffled.identity(1, slot) is None
    assert shuffled.public(slot) is False

    moved = VisibilityLedger()
    moved.begin_duel(hand_sizes={0: 1})
    _refresh_hand(moved, _public_hand_card(code), seat=1, index=1, public=True)
    summon = _move(code, (0, C.LOCATION_HAND, 0, C.POS_FACEDOWN),
                   (0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK), C.REASON_SUMMON)  # fmt: skip
    for d in A.deliveries_from_frames(A.EDOPRO, [(2, summon)]):
        if d.seat == 1:
            moved.apply(d)
    assert moved.identity(1, slot) is None
    assert moved.public(slot) is False
    zone = Slot(0, C.LOCATION_MZONE, 0)
    assert moved.identity(1, zone).code == code
    assert moved.public(zone) is True


@pytest.mark.unit
def test_hidden_hand_refresh_still_raises():
    """A code the core would have stripped (private packet, or no QUERY_IS_PUBLIC bit) is a breach."""
    code = 27204313
    slot = Slot(0, C.LOCATION_HAND, 0)
    private = VisibilityLedger()
    private.begin_duel(hand_sizes={0: 1})
    with pytest.raises(UnsupportedVisibility) as exc:
        _refresh_hand(private, _public_hand_card(code, public=False), seat=1, index=1, public=False)
    assert exc.value.reason == "unexpected_identity_disclosure"
    assert private.identity(1, slot) is None

    record = (
        struct.pack("<HI", 8, C.QUERY_CODE) + struct.pack("<I", code)
        + struct.pack("<HI", 8, C.QUERY_POSITION) + struct.pack("<I", C.POS_FACEDOWN)
        + struct.pack("<HI", 5, C.QUERY_IS_PUBLIC) + struct.pack("<B", 0)
        + struct.pack("<HI", 4, C.QUERY_END)
    )  # fmt: skip
    lying = bytes([C.MSG_UPDATE_DATA, 0, C.LOCATION_HAND]) + struct.pack("<I", len(record)) + record
    ledger = VisibilityLedger()
    ledger.begin_duel(hand_sizes={0: 1})
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.EDOPRO, 1, 1, lying, public=True))
    assert exc.value.reason == "unexpected_identity_disclosure"
    assert ledger.identity(1, slot) is None


@pytest.mark.unit
def test_a_b3_cost_redaction_both_backends_and_no_opponent_grant():
    raw = bytes.fromhex("321a7706000002000000000a0000000001000000000800000080000000")
    # the pinned filter really does over-grant the opponent code: this is the A-B3 regression
    assert struct.unpack_from("<I", F.filtered_message(raw, 1), 1)[0] == 423706
    for backend in (A.MYCARD, A.EDOPRO):
        deliveries = list(A.deliveries_from_frames(backend, [(1, raw)]))
        opponent = next(d for d in deliveries if d.seat == 1)
        controller = next(d for d in deliveries if d.seat == 0)
        assert struct.unpack_from("<I", opponent.raw, 1)[0] == 0
        assert "a-b3-cost-material-return" in opponent.redactions
        assert struct.unpack_from("<I", controller.raw, 1)[0] == 423706
        ledger = fold(deliveries)
        slot = Slot(0, C.LOCATION_DECK, 0)
        assert ledger.identity(1, slot) is None
        assert ledger.floating(1, C.LOCATION_DECK, 423706) == 0
        assert ledger.identity(0, slot) is None
        assert ledger.floating(0, C.LOCATION_DECK, 423706) == 1
        assert ledger.public(slot) is False


@pytest.mark.unit
def test_a_b3_cost_can_be_refused_instead_of_redacted():
    raw = bytes.fromhex("321a7706000002000000000a0000000001000000000800000080000000")
    for backend in (A.MYCARD, A.EDOPRO):
        with pytest.raises(A.AdapterRefused) as exc:
            list(A.deliveries_from_frames(backend, [(1, raw)], redact_over_grants=False))
        assert exc.value.reason == "a-b3-cost-material-return"


@pytest.mark.unit
def test_ledger_fails_closed_when_the_adapter_is_bypassed():
    raw = bytes.fromhex("321a7706000002000000000a0000000001000000000800000080000000")
    over_granted = F.filtered_message(raw, 1)  # the known bad opponent copy, no adapter
    ledger = VisibilityLedger()
    ledger.begin_duel()
    with pytest.raises(UnsupportedVisibility) as exc:
        ledger.apply(Delivery(A.EDOPRO, 1, 1, over_granted))
    assert exc.value.reason == "unexpected_identity_disclosure"


@pytest.mark.unit
def test_adapter_refuses_frames_without_complete_per_seat_provenance():
    refresh = F.encode_update_data(0, C.LOCATION_MZONE, [], public_only=True)
    with pytest.raises(A.AdapterRefused) as exc:
        list(A.deliveries_from_frames(A.EDOPRO, [(1, refresh)]))
    assert exc.value.reason == "refresh_is_a_host_packet"
    for raw, reason in (
        (bytes.fromhex("2300"), "no_complete_per_seat_rows"),
        (bytes.fromhex("2408020008010a0008020a0000000000000000"), "no_overlay_row_binding"),
        (bytes([0xFE, 0x00]), "unmapped_frame"),
    ):
        with pytest.raises(A.AdapterRefused) as exc:
            list(A.deliveries_from_frames(A.EDOPRO, [(1, raw)]))
        assert exc.value.reason == reason


@pytest.mark.unit
def test_adapter_drops_the_filter_deck_confirm_owner_over_grant():
    raw = bytes.fromhex("1f00010000001a770600010100000000")
    # the filter's owner clause really does return the owner copy (A-B3 regression)
    assert F.filtered_message(raw, 1) is not None
    for backend in (A.MYCARD, A.EDOPRO):
        delivered = list(A.deliveries_from_frames(backend, [(1, raw)]))
        assert [d.seat for d in delivered] == [0]
        with pytest.raises(A.AdapterRefused) as exc:
            list(A.deliveries_from_frames(backend, [(1, raw)], redact_over_grants=False))
        assert exc.value.reason == "confirm-deck-owner-over-grant"
    stream = A.SeatStream(A.MYCARD, 1, [raw], source="over-granted recorded copy")
    with pytest.raises(A.AdapterRefused) as exc:
        list(A.seat_deliveries(stream))
    assert exc.value.reason == "confirm_deck_non_viewer"


def test_seat_adapter_refuses_incomplete_classes_before_the_ledger():
    for raw, reason in (
        (bytes.fromhex("2300"), "no_complete_per_seat_rows"),
        (bytes.fromhex("2408020008010a0008020a0000000000000000"), "no_overlay_row_binding"),
        (bytes([0xFE, 0x00]), "unmapped_frame"),
    ):
        stream = A.SeatStream(A.EDOPRO, 0, [raw], source="test")
        with pytest.raises(A.AdapterRefused) as exc:
            list(A.seat_deliveries(stream))
        assert exc.value.reason == reason
    # refresh packets are legitimate only through the explicit host-packet path
    refresh = F.encode_update_data(0, C.LOCATION_MZONE, [], public_only=True)
    list(A.seat_deliveries(A.SeatStream(A.EDOPRO, 0, [refresh], source="test"), public=True))


@pytest.mark.unit
def test_adapter_is_diagnostic_and_not_v2_eligible():
    assert A.ADAPTER_MODE == "diagnostic"
    assert A.V2_ELIGIBLE is False
    assert {r["id"] for r in A.RAW_ADAPTER_RESTRICTIONS} >= {
        "a-b3-cost-material-return",
        "refresh-not-a-frame",
        "no-swap-or-set-shuffle",
        "mycard-unsent-card-selected",
        "canonical-only",
        "diagnostic-only",
    }
    for backend in (A.MYCARD, A.EDOPRO):
        assert A.NATIVE_CAPTURE[backend]["status"] == "absent"


@pytest.mark.unit
def test_chain_end_clears_the_link_without_ending_identity_or_event_publicity():
    ledger = VisibilityLedger()
    ledger.begin_duel()
    _apply_frame(
        ledger,
        A.EDOPRO,
        bytes.fromhex("46c8e6000000080000000005000000000800000000000000000000000001000000"),
        1,
    )
    slot = Slot(0, C.LOCATION_SZONE, 0)
    assert ledger.identity(0, slot).code == 59080
    assert ledger.public(slot) is True
    _apply_frame(ledger, A.EDOPRO, bytes([C.MSG_CHAIN_END]), 2)
    # the chain bit ends; the activation identity and its event disclosure survive
    assert ledger.identity(0, slot).code == 59080
    assert ledger.public(slot) is True
    assert ledger.event_public(1) is True
    # a late negation for the old link has no link to revoke
    _apply_frame(ledger, A.EDOPRO, bytes([C.MSG_CHAIN_NEGATED, 1]), 3)
    assert ledger.identity(0, slot).code == 59080
    assert ledger.event_public(1) is True


@pytest.mark.unit
def test_fold_requires_an_ordered_delivery_list():
    # fold is only a convenience; the ordering is the caller's contract, not a set.
    frames = [(1, bytes.fromhex("3c1a77060000040000000001000000"))]
    ledger = fold(list(A.deliveries_from_frames(A.EDOPRO, frames)))
    assert ledger.public(Slot(0, C.LOCATION_MZONE, 0)) is True


def _move(code: int, frm: tuple[int, int, int, int], to: tuple[int, int, int, int], reason: int) -> bytes:
    loc = lambda t: dict(zip(("controller", "location", "sequence", "position"), t))
    return PACK.pack({"type": C.MSG_MOVE, "edopro_fields": {"code": code, "from": loc(frm), "to": loc(to),
                                                            "reason": reason}})  # fmt: skip


def _fold(frames: list[bytes], **setup) -> VisibilityLedger:
    ledger = VisibilityLedger()
    ledger.begin_duel(**setup)
    for i, raw in enumerate(frames):
        for d in A.deliveries_from_frames(A.EDOPRO, [(i, raw)]):
            ledger.apply(d)
    return ledger


def _codes(ledger: VisibilityLedger, seat: int, controller: int, location: int, n: int) -> list[int]:
    return [g.code if (g := ledger.identity(seat, Slot(controller, location, i))) else 0 for i in range(n)]


@pytest.mark.unit
def test_hand_removal_renumbers_the_cards_after_it():
    """Review A-B1: the core compacts the hand; a known card right of a removed one moves left with its identity."""
    draw = [_move(c, (0, C.LOCATION_DECK, 0, C.POS_FACEDOWN), (0, C.LOCATION_HAND, i, C.POS_FACEDOWN), C.REASON_DRAW)
            for i, c in enumerate((111, 222, 333))]  # fmt: skip
    summon = _move(111, (0, C.LOCATION_HAND, 0, C.POS_FACEDOWN), (0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK),
                   C.REASON_SUMMON)  # fmt: skip
    ledger = _fold(draw + [summon], deck_counts={0: 10, 1: 10})
    assert _codes(ledger, 0, 0, C.LOCATION_HAND, 3) == [222, 333, 0]
    assert _codes(ledger, 1, 0, C.LOCATION_HAND, 3) == [0, 0, 0]  # the opponent never saw the hand
    assert ledger.identity(1, Slot(0, C.LOCATION_MZONE, 0)).code == 111


@pytest.mark.unit
def test_public_pile_removal_and_insert_renumber_both_seats_and_the_public_map():
    to_grave = [_move(c, (0, C.LOCATION_MZONE, i, C.POS_FACEUP_ATTACK), (0, C.LOCATION_GRAVE, i, C.POS_FACEUP),
                      C.REASON_DESTROY) for i, c in enumerate((111, 222, 333))]  # fmt: skip
    banish = _move(111, (0, C.LOCATION_GRAVE, 0, C.POS_FACEUP), (0, C.LOCATION_REMOVED, 0, C.POS_FACEUP),
                   C.REASON_COST)  # fmt: skip
    ledger = _fold(to_grave + [banish])
    for seat in (0, 1):
        assert _codes(ledger, seat, 0, C.LOCATION_GRAVE, 3) == [222, 333, 0]
    assert ledger.public(Slot(0, C.LOCATION_GRAVE, 0)) and ledger.public(Slot(0, C.LOCATION_GRAVE, 1))
    assert not ledger.public(Slot(0, C.LOCATION_GRAVE, 2))
    insert = _move(444, (0, C.LOCATION_MZONE, 3, C.POS_FACEUP_ATTACK), (0, C.LOCATION_GRAVE, 0, C.POS_FACEUP),
                   C.REASON_DESTROY)  # fmt: skip
    for d in A.deliveries_from_frames(A.EDOPRO, [(9, insert)]):
        ledger.apply(d)
    for seat in (0, 1):
        assert _codes(ledger, seat, 0, C.LOCATION_GRAVE, 4) == [444, 222, 333, 0]
    assert ledger.public_code(Slot(0, C.LOCATION_GRAVE, 2)) == 333


@pytest.mark.unit
def test_negating_a_link_whose_card_left_its_slot_keeps_the_card_now_there():
    """A hand trap chained from hand 0 and sent to the Graveyard, then negated: hand 0 is now another card."""
    draw = [_move(c, (0, C.LOCATION_DECK, 0, C.POS_FACEDOWN), (0, C.LOCATION_HAND, i, C.POS_FACEDOWN), C.REASON_DRAW)
            for i, c in enumerate((111, 222))]  # fmt: skip
    chaining = PACK.pack({"type": C.MSG_CHAINING, "edopro_fields": {
        "code": 111, "loc": {"controller": 0, "location": C.LOCATION_HAND, "sequence": 0, "position": C.POS_FACEDOWN},
        "controller": 0, "location": C.LOCATION_HAND, "sequence": 0, "desc": 0, "chain_count": 1}})
    cost = _move(111, (0, C.LOCATION_HAND, 0, C.POS_FACEDOWN), (0, C.LOCATION_GRAVE, 0, C.POS_FACEUP), C.REASON_COST)
    disabled = bytes([C.MSG_CHAIN_DISABLED, 1])
    ledger = _fold(draw + [chaining, cost, disabled], deck_counts={0: 10, 1: 10})
    assert _codes(ledger, 0, 0, C.LOCATION_HAND, 2) == [222, 0]
    assert ledger.identity(1, Slot(0, C.LOCATION_GRAVE, 0)).code == 111


@pytest.mark.unit
def test_negating_a_graveyard_activation_keeps_the_public_card():
    """A Graveyard effect negated: the card stays face-up in the Graveyard, known to both seats."""
    send = _move(111, (0, C.LOCATION_HAND, 0, C.POS_FACEDOWN), (0, C.LOCATION_GRAVE, 0, C.POS_FACEUP), C.REASON_DISCARD)
    chaining = PACK.pack({"type": C.MSG_CHAINING, "edopro_fields": {
        "code": 111, "loc": {"controller": 0, "location": C.LOCATION_GRAVE, "sequence": 0, "position": C.POS_FACEUP},
        "controller": 0, "location": C.LOCATION_GRAVE, "sequence": 0, "desc": 0, "chain_count": 1}})
    ledger = _fold([send, chaining, bytes([C.MSG_CHAIN_NEGATED, 1])], deck_counts={0: 10, 1: 10})
    for seat in (0, 1):
        assert ledger.identity(seat, Slot(0, C.LOCATION_GRAVE, 0)).code == 111


@pytest.mark.unit
def test_negating_a_hand_activation_that_stays_in_hand_conceals_it_again():
    """The activation showed the hand card; negated and still in hand, it is a remembered, not a current, identity."""
    draw = _move(111, (0, C.LOCATION_DECK, 0, C.POS_FACEDOWN), (0, C.LOCATION_HAND, 0, C.POS_FACEDOWN), C.REASON_DRAW)
    chaining = PACK.pack({"type": C.MSG_CHAINING, "edopro_fields": {
        "code": 111, "loc": {"controller": 0, "location": C.LOCATION_HAND, "sequence": 0, "position": C.POS_FACEDOWN},
        "controller": 0, "location": C.LOCATION_HAND, "sequence": 0, "desc": 0, "chain_count": 1}})
    ledger = _fold([draw, chaining, bytes([C.MSG_CHAIN_NEGATED, 1])], deck_counts={0: 10, 1: 10})
    assert ledger.identity(1, Slot(0, C.LOCATION_HAND, 0)) is None
    assert ledger.memory(1, Slot(0, C.LOCATION_HAND, 0)).code == 111


@pytest.mark.unit
def test_control_swap_moves_each_code_to_the_other_cards_slot():
    """MSG_SWAP names each card with its slot before the swap (`field.cpp:405,464-468`); both seats see both."""
    summons = [_move(c, (p, C.LOCATION_HAND, 0, C.POS_FACEDOWN), (p, C.LOCATION_MZONE, s, C.POS_FACEUP_ATTACK),
                     C.REASON_SUMMON) for c, p, s in ((111, 0, 2), (222, 1, 4))]  # fmt: skip
    swap = (bytes([C.MSG_SWAP]) + struct.pack("<I", 111) + bytes([0, C.LOCATION_MZONE]) + struct.pack("<II", 2, 1)
            + struct.pack("<I", 222) + bytes([1, C.LOCATION_MZONE]) + struct.pack("<II", 4, 1))  # fmt: skip
    ledger = _fold(summons + [swap], deck_counts={0: 10, 1: 10}, hand_sizes={0: 1, 1: 1})
    for seat in (0, 1):
        assert ledger.identity(seat, Slot(1, C.LOCATION_MZONE, 4)).code == 111
        assert ledger.identity(seat, Slot(0, C.LOCATION_MZONE, 2)).code == 222
    assert ledger.public(Slot(1, C.LOCATION_MZONE, 4))


# --- delivered stats survive a stat-less grant of the same card --------------------------------


def _stat_card(code: int, *, controller: int = 0, loc: int = C.LOCATION_MZONE, seq: int = 0,
               attack: int = 1800, pos: int = C.POS_FACEUP_ATTACK) -> CardState:  # fmt: skip
    return CardState(
        controller, loc, seq, code=code, position=pos, type=C.TYPE_MONSTER,
        attribute=C.ATTRIBUTE_DARK, level=4, rank=0, race=0x1, attack=attack, defense=1200,
        base_attack=1800, base_defense=1200, owner=controller,
    )  # fmt: skip


def _refresh(ledger: VisibilityLedger, index: int, card: CardState, *, seat: int = 0,
             public: bool = True) -> None:  # fmt: skip
    packet = F.encode_update_card(card.controller, card.location, card.sequence, card, public_only=public)
    ledger.apply(Delivery(A.EDOPRO, seat, index, packet, public=public))


def _frame(ledger: VisibilityLedger, index: int, raw: bytes) -> None:
    for d in A.deliveries_from_frames(A.EDOPRO, [(index, raw)]):
        ledger.apply(d)


@pytest.mark.unit
def test_same_code_renew_keeps_delivered_stats():
    """A summon/set/activation re-binds the same card; the seat already holds its stats."""
    ledger = VisibilityLedger()
    ledger.begin_duel()
    slot = Slot(0, C.LOCATION_MZONE, 0)
    _refresh(ledger, 1, _stat_card(423706))
    first = ledger.stats(0, slot)
    assert first is not None and first.attack == 1800
    assert first.position == C.POS_FACEUP_ATTACK  # the refresh carries position

    summon = PACK.pack({"type": C.MSG_SUMMONING, "edopro_fields": {
        "code": 423706, "loc": {"controller": 0, "location": C.LOCATION_MZONE, "sequence": 0,
                                "position": C.POS_FACEUP_ATTACK}}})
    _frame(ledger, 2, summon)
    assert ledger.identity(0, slot).code == 423706
    assert ledger.identity(0, slot).stats == first
    assert ledger.stats(0, slot) == first

    # an even later stat-less refresh of the same code keeps the last delivered values too
    record = (struct.pack("<HI", 8, C.QUERY_CODE) + struct.pack("<I", 423706)
              + struct.pack("<HI", 8, C.QUERY_POSITION) + struct.pack("<I", C.POS_FACEUP_ATTACK)
              + struct.pack("<HI", 4, C.QUERY_END))  # fmt: skip
    ledger.apply(Delivery(A.EDOPRO, 0, 3, bytes([C.MSG_UPDATE_CARD, 0, C.LOCATION_MZONE, 0]) + record,
                          public=True))  # fmt: skip
    assert ledger.stats(0, slot) == first


@pytest.mark.unit
def test_code_change_clears_delivered_stats():
    ledger = VisibilityLedger()
    ledger.begin_duel()
    slot = Slot(0, C.LOCATION_MZONE, 0)
    _refresh(ledger, 1, _stat_card(423706))
    assert ledger.stats(0, slot) is not None
    # another card is summoned to the same zone: the old stats do not belong to it
    summon = PACK.pack({"type": C.MSG_SUMMONING, "edopro_fields": {
        "code": 55144522, "loc": {"controller": 0, "location": C.LOCATION_MZONE, "sequence": 0,
                                  "position": C.POS_FACEUP_ATTACK}}})
    _frame(ledger, 2, summon)
    assert ledger.identity(0, slot).code == 55144522
    assert ledger.identity(0, slot).stats is None
    assert ledger.stats(0, slot) is None


@pytest.mark.unit
def test_move_clears_delivered_stats():
    ledger = VisibilityLedger()
    ledger.begin_duel()
    source, dest = Slot(0, C.LOCATION_MZONE, 0), Slot(0, C.LOCATION_MZONE, 1)
    _refresh(ledger, 1, _stat_card(423706))
    assert ledger.stats(0, source) is not None
    move = _move(423706, (0, C.LOCATION_MZONE, 0, C.POS_FACEUP_ATTACK),
                 (0, C.LOCATION_MZONE, 1, C.POS_FACEUP_ATTACK), C.REASON_EFFECT)  # fmt: skip
    _frame(ledger, 2, move)
    assert ledger.stats(0, source) is None
    assert ledger.identity(0, dest).code == 423706
    # the new slot gets only what is delivered there: nothing yet
    assert ledger.stats(0, dest) is None


@pytest.mark.unit
def test_swap_clears_delivered_stats():
    ledger = VisibilityLedger()
    ledger.begin_duel()
    one, two = Slot(0, C.LOCATION_MZONE, 0), Slot(0, C.LOCATION_MZONE, 1)
    _refresh(ledger, 1, _stat_card(111, seq=0))
    _refresh(ledger, 2, _stat_card(222, seq=1))
    assert ledger.stats(0, one) is not None and ledger.stats(0, two) is not None
    swap = (bytes([C.MSG_SWAP]) + struct.pack("<I", 111) + bytes([0, C.LOCATION_MZONE])
            + struct.pack("<II", 0, 1) + struct.pack("<I", 222) + bytes([0, C.LOCATION_MZONE])
            + struct.pack("<II", 1, 1))  # fmt: skip
    _frame(ledger, 3, swap)
    assert ledger.identity(0, one).code == 222 and ledger.identity(0, two).code == 111
    assert ledger.stats(0, one) is None and ledger.stats(0, two) is None


@pytest.mark.unit
def test_chain_negation_clears_delivered_stats():
    """A negated activation whose card stays hidden in hand ends its grant, and its stats with it."""
    ledger = VisibilityLedger()
    ledger.begin_duel(hand_sizes={0: 1, 1: 1})
    slot = Slot(0, C.LOCATION_HAND, 0)
    _refresh(ledger, 1, _stat_card(423706, loc=C.LOCATION_HAND, pos=C.POS_FACEDOWN), public=False)
    assert ledger.stats(0, slot) is not None
    chaining = PACK.pack({"type": C.MSG_CHAINING, "edopro_fields": {
        "code": 423706, "loc": {"controller": 0, "location": C.LOCATION_HAND, "sequence": 0,
                                "position": C.POS_FACEDOWN},
        "controller": 0, "location": C.LOCATION_HAND, "sequence": 0, "desc": 0, "chain_count": 1}})
    _frame(ledger, 2, chaining)
    assert ledger.stats(0, slot) is not None  # the same-code activation keeps them
    _frame(ledger, 3, bytes([C.MSG_CHAIN_NEGATED, 1]))
    assert ledger.identity(0, slot) is None
    assert ledger.stats(0, slot) is None
    assert ledger.memory(0, slot).code == 423706
