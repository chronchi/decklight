"""The MyCard response encoder against a hand-derived table and the pinned reader's exact rules.

The expected native bytes in `tests/fixtures/backend/mycard/responses/*.json` are derived by hand from
`data/cache/mycard/src/core/playerop.cpp` (the reader) and the client writers in
`data/cache/mycard/src/ygopro/gframe/` (the independent writer), not from `mycard/responses.py`. The
canonical bytes come from `engine.responses.*`, the same functions `Decision.choose()` returns.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine import responses as R
from decklight.engine.messages import CardRef, ChainOption
from decklight.engine.random_agent import _sum_check_exact
from decklight.mycard.responses import CARD_LIST_TYPE, SIZE_RETURN_VALUE, Encoded, ResponseError, encode

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/backend/mycard/responses"

# default old message type per class; a fixture may override it (DISFIELD vs PLACE)
DEFAULT_TYPE = {
    "SelectIdleCmd": C.MSG_SELECT_IDLECMD, "SelectBattleCmd": C.MSG_SELECT_BATTLECMD,
    "SelectEffectYn": C.MSG_SELECT_EFFECTYN, "SelectYesNo": C.MSG_SELECT_YESNO,
    "SelectOption": C.MSG_SELECT_OPTION, "SelectCard": C.MSG_SELECT_CARD,
    "SelectUnselectCard": C.MSG_SELECT_UNSELECT_CARD, "SelectChain": C.MSG_SELECT_CHAIN,
    "SelectPlace": C.MSG_SELECT_PLACE, "SelectPosition": C.MSG_SELECT_POSITION,
    "SelectTribute": C.MSG_SELECT_TRIBUTE, "SelectCounter": C.MSG_SELECT_COUNTER,
    "SelectSum": C.MSG_SELECT_SUM, "SortCards": C.MSG_SORT_CARD,
    "AnnounceRace": C.MSG_ANNOUNCE_RACE, "AnnounceAttrib": C.MSG_ANNOUNCE_ATTRIB,
    "AnnounceCard": C.MSG_ANNOUNCE_CARD, "AnnounceNumber": C.MSG_ANNOUNCE_NUMBER,
    "RockPaperScissors": C.MSG_ROCK_PAPER_SCISSORS,
}  # fmt: skip


def ref(spec: list) -> CardRef:
    return CardRef(*spec)


def chain(spec: list) -> ChainOption:
    return ChainOption(ref(spec[0]), spec[1], spec[2])


def build(spec: dict) -> M.Select:
    """Build the `engine.messages` dataclass a fixture describes (raw bytes only for SELECT_PLACE)."""
    cls, p = spec["class"], spec["player"]
    t = spec.get("msg_type", DEFAULT_TYPE[cls])
    if cls == "SelectPlace":
        raw = bytes([t, p, spec["raw_count"]]) + struct.pack("<I", spec["flag"])
        return M.SelectPlace(t, raw, p, spec["count"], spec["flag"])
    raw = b""
    match cls:
        case "SelectIdleCmd":
            return M.SelectIdleCmd(
                t,
                raw,
                p,
                [ref(c) for c in spec["summonable"]],
                [ref(c) for c in spec["spsummonable"]],
                [ref(c) for c in spec["repositionable"]],
                [ref(c) for c in spec["msetable"]],
                [ref(c) for c in spec["ssetable"]],
                [chain(c) for c in spec["activatable"]],
                spec["can_battle_phase"],
                spec["can_end_phase"],
                spec["can_shuffle"],
            )
        case "SelectBattleCmd":
            return M.SelectBattleCmd(
                t,
                raw,
                p,
                [chain(c) for c in spec["activatable"]],
                [(ref(c), d) for c, d in spec["attackable"]],
                spec["can_main2"],
                spec["can_end_phase"],
            )
        case "SelectEffectYn":
            return M.SelectEffectYn(t, raw, p, ref(spec["card"]), spec["description"])
        case "SelectYesNo":
            return M.SelectYesNo(t, raw, p, spec["description"])
        case "SelectOption":
            return M.SelectOption(t, raw, p, list(spec["options"]))
        case "SelectCard":
            return M.SelectCard(
                t, raw, p, spec["cancelable"], spec["min"], spec["max"], [ref(c) for c in spec["cards"]]
            )
        case "SelectUnselectCard":
            return M.SelectUnselectCard(
                t,
                raw,
                p,
                spec["finishable"],
                spec["cancelable"],
                spec["min"],
                spec["max"],
                [ref(c) for c in spec["selectable"]],
                [ref(c) for c in spec["unselectable"]],
            )
        case "SelectChain":
            return M.SelectChain(
                t,
                raw,
                p,
                spec["spe_count"],
                spec["forced"],
                spec["hint_timing"],
                spec["hint_timing_other"],
                [chain(c) for c in spec["chains"]],
            )
        case "SelectPosition":
            return M.SelectPosition(t, raw, p, spec["code"], spec["positions"])
        case "SelectTribute":
            return M.SelectTribute(
                t,
                raw,
                p,
                spec["cancelable"],
                spec["min"],
                spec["max"],
                [(ref(c), v) for c, v in spec["cards"]],
            )
        case "SelectCounter":
            return M.SelectCounter(
                t, raw, p, spec["counter_type"], spec["count"], [(ref(c), n) for c, n in spec["cards"]]
            )
        case "SelectSum":
            return M.SelectSum(
                t,
                raw,
                p,
                spec["at_least"],
                spec["acc"],
                spec["min"],
                spec["max"],
                [(ref(c), v) for c, v in spec["must"]],
                [(ref(c), v) for c, v in spec["cards"]],
            )
        case "SortCards":
            return M.SortCards(t, raw, p, [ref(c) for c in spec["cards"]])
        case "AnnounceRace":
            return M.AnnounceRace(t, raw, p, spec["count"], spec["available"])
        case "AnnounceAttrib":
            return M.AnnounceAttrib(t, raw, p, spec["count"], spec["available"])
        case "AnnounceCard":
            return M.AnnounceCard(t, raw, p, list(spec["opcodes"]))
        case "AnnounceNumber":
            return M.AnnounceNumber(t, raw, p, list(spec["options"]))
        case "RockPaperScissors":
            return M.RockPaperScissors(t, raw, p)
    raise AssertionError(cls)


def canonical_of(spec: dict) -> bytes:
    fn, args = spec["fn"], spec["args"]
    return R.CANCEL if fn == "CANCEL" else getattr(R, fn)(*args)


def fixture_rows() -> list[tuple[str, dict]]:
    return [(p.stem, json.loads(p.read_text())) for p in sorted(FIXTURES.glob("*.json"))]


FIXTURE_PARAMS = fixture_rows()


def expect(reason: str, msg: M.Select, canonical: bytes, **kw) -> ResponseError:
    with pytest.raises(ResponseError) as e:
        encode(msg, canonical, **kw)
    assert e.value.reason == reason, e.value
    return e.value


def card(player: int = 0, cancelable: bool = False, mn: int = 1, mx: int = 1, n: int = 2) -> M.SelectCard:
    return build(
        {
            "class": "SelectCard",
            "player": player,
            "cancelable": cancelable,
            "min": mn,
            "max": mx,
            "cards": [[100 + i, 0, 2, i] for i in range(n)],
        }
    )


def idle(**over) -> M.SelectIdleCmd:
    base = {
        "class": "SelectIdleCmd",
        "player": 0,
        "summonable": [[101, 0, 2, 0]],
        "spsummonable": [],
        "repositionable": [],
        "msetable": [],
        "ssetable": [],
        "activatable": [],
        "can_battle_phase": True,
        "can_end_phase": True,
        "can_shuffle": False,
    }
    return build(base | over)


def battle(**over) -> M.SelectBattleCmd:
    base = {
        "class": "SelectBattleCmd",
        "player": 0,
        "activatable": [],
        "attackable": [[[401, 0, 4, 0], False]],
        "can_main2": True,
        "can_end_phase": True,
    }
    return build(base | over)


def place(raw_count: int | None = None, count: int = 1, flag: int = 0, player: int = 0) -> M.SelectPlace:
    return build(
        {
            "class": "SelectPlace",
            "player": player,
            "count": count,
            "flag": flag,
            "raw_count": count if raw_count is None else raw_count,
        }
    )


def race(available: int = 0b111, count: int = 1) -> M.AnnounceRace:
    return build({"class": "AnnounceRace", "player": 0, "count": count, "available": available})


# --- the hand-derived table ----------------------------------------------------------------------------------------


def test_fixtures_exist_and_cover_every_form() -> None:
    forms = {json.loads(p.read_text())["form"] for p in FIXTURES.glob("*.json")}
    assert forms == {
        "int32",
        "command",
        "card_list",
        "sum",
        "unselect",
        "place",
        "counter",
        "sort",
        "sort_keep",
        "announce_race",
        "announce_attrib",
    }


@pytest.mark.parametrize(("name", "spec"), FIXTURE_PARAMS, ids=[n for n, _ in FIXTURE_PARAMS])
def test_hand_derived_table(name: str, spec: dict) -> None:
    canonical = canonical_of(spec["canonical"])
    assert canonical.hex() == spec["canonical_hex"], f"{name}: canonical builder drifted"
    enc = encode(build(spec["message"]), canonical, raw_count=spec["message"].get("raw_count"))
    assert isinstance(enc, Encoded)
    assert enc.form == spec["form"], name
    assert enc.native.hex() == spec["native_hex"], f"{name}: native bytes"
    assert len(enc.payload) == SIZE_RETURN_VALUE
    assert enc.payload == enc.native.ljust(SIZE_RETURN_VALUE, b"\0"), f"{name}: padding"
    assert enc.call() == ("set_responseb", enc.payload)


@pytest.mark.parametrize(("name", "spec"), FIXTURE_PARAMS, ids=[n for n, _ in FIXTURE_PARAMS])
def test_payload_is_zero_padded_to_the_fixed_core_copy(name: str, spec: dict) -> None:
    enc = encode(
        build(spec["message"]), canonical_of(spec["canonical"]), raw_count=spec["message"].get("raw_count")
    )
    assert len(enc.payload) == 256
    assert enc.payload[: len(enc.native)] == enc.native
    assert enc.payload[len(enc.native) :] == bytes(256 - len(enc.native))


def test_index_identity_is_message_order_not_card_code() -> None:
    same = build(
        {
            "class": "SelectCard",
            "player": 0,
            "cancelable": False,
            "min": 1,
            "max": 1,
            "cards": [[555, 0, 2, 3], [555, 0, 2, 7]],
        }
    )
    assert same.cards[0].code == same.cards[1].code == 555  # identity is the index, not the code
    assert encode(same, R.cards([0])).native == b"\x01\x00"
    assert encode(same, R.cards([1])).native == b"\x01\x01"


def test_int32_forms() -> None:
    assert (
        encode(build({"class": "SelectYesNo", "player": 0, "description": 1}), R.int32(0)).native == b"\0" * 4
    )
    assert encode(build({"class": "SelectOption", "player": 0, "options": [5, 6]}), R.int32(1)).native == (
        b"\x01\x00\x00\x00"
    )
    assert (
        encode(
            build({"class": "SelectPosition", "player": 0, "code": 1, "positions": 0x3}), R.int32(0x2)
        ).native
        == b"\x02\x00\x00\x00"
    )
    assert encode(build({"class": "AnnounceNumber", "player": 0, "options": [9, 8]}), R.int32(0)).native == (
        b"\0" * 4
    )


def test_int32_rejects_out_of_range() -> None:
    expect("bad_yes_no", build({"class": "SelectYesNo", "player": 0, "description": 1}), R.int32(2))
    expect("bad_option", build({"class": "SelectOption", "player": 0, "options": [5]}), R.int32(1))
    expect(
        "bad_chain",
        build(
            {
                "class": "SelectChain",
                "player": 0,
                "spe_count": 0,
                "forced": False,
                "hint_timing": 0,
                "hint_timing_other": 0,
                "chains": [[[1, 0, 4, 0], 0, 0]],
            }
        ),
        R.int32(1),
    )
    expect(
        "bad_position",
        build({"class": "SelectPosition", "player": 0, "code": 1, "positions": 0x5}),
        R.int32(0x2),
    )
    expect("bad_rps", build({"class": "RockPaperScissors", "player": 0}), R.int32(0))
    expect("bad_announce_number", build({"class": "AnnounceNumber", "player": 0, "options": [9]}), R.int32(1))
    expect("bad_announce_card", build({"class": "AnnounceCard", "player": 0, "opcodes": [0]}), R.int32(0))
    expect(
        "bad_canonical", build({"class": "SelectYesNo", "player": 0, "description": 1}), R.int32(1) + b"\0"
    )


def test_forced_chain_cannot_pass() -> None:
    msg = build(
        {
            "class": "SelectChain",
            "player": 0,
            "spe_count": 0,
            "forced": True,
            "hint_timing": 0,
            "hint_timing_other": 0,
            "chains": [[[1, 0, 4, 0], 0, 0]],
        }
    )
    expect("bad_cancel", msg, R.CANCEL)


# --- commands ------------------------------------------------------------------------------------------------------


def test_idle_command_native_semantics() -> None:
    assert encode(idle(), R.command(R.IDLE_SUMMON, 0)).native == b"\0" * 4
    assert encode(idle(can_shuffle=True), R.command(R.IDLE_SHUFFLE)).native == b"\x08\0\0\0"
    msg = idle(activatable=[[[9, 0, 4, 0], 0, 0], [[10, 0, 4, 1], 0, 0]])
    assert encode(msg, R.command(R.IDLE_ACTIVATE, 1)).native == b"\x05\0\x01\0"


def test_battle_command_native_semantics() -> None:
    msg = battle(attackable=[[[1, 0, 4, 0], False], [[2, 0, 4, 1], True]])
    assert encode(msg, R.command(R.BATTLE_ATTACK, 1)).native == b"\x01\0\x01\0"
    assert encode(msg, R.command(R.BATTLE_MAIN2)).native == b"\x02\0\0\0"
    assert encode(msg, R.command(R.BATTLE_END)).native == b"\x03\0\0\0"


def test_command_rejects_unoffered_and_stray_index() -> None:
    expect("bad_command", idle(), R.command(R.IDLE_SUMMON, 1))
    expect("bad_command", idle(can_shuffle=False), R.command(R.IDLE_SHUFFLE))
    expect("bad_command", idle(can_battle_phase=False), R.command(R.IDLE_BATTLE))
    expect("bad_command", idle(), R.command(R.IDLE_END, 1))
    expect("bad_command", idle(), R.command(9))
    expect("bad_command", battle(can_main2=False), R.command(R.BATTLE_MAIN2))
    expect("bad_command", battle(), R.command(R.BATTLE_ATTACK, 1))


# --- card lists ----------------------------------------------------------------------------------------------------


def test_card_list_counts_and_indices() -> None:
    assert encode(card(mn=1, mx=2), R.cards([1])).native == b"\x01\x01"
    assert encode(card(mn=2, mx=2), R.cards([1, 0])).native == b"\x02\x01\x00"
    expect("bad_card_count", card(mn=1, mx=2), R.cards([]))
    expect("bad_card_count", card(mn=1, mx=2), R.cards([0, 1, 2]))
    expect("bad_card_index", card(mn=1, mx=2), R.cards([0, 0]))
    expect("bad_card_index", card(n=2), R.cards([2]))
    bad_type = struct.pack("<iI", 1, 1) + b"\0"
    expect("bad_canonical", card(), bad_type)
    expect("bad_canonical", card(), b"\x02")
    truncated = struct.pack("<iI", CARD_LIST_TYPE, 3) + b"\0\0"
    expect("bad_canonical", card(), truncated)


def test_cancel_only_when_the_prompt_is_cancelable() -> None:
    assert encode(card(cancelable=True), R.CANCEL).native == b"\xff\xff\xff\xff"
    expect("bad_cancel", card(cancelable=False), R.CANCEL)


def test_tribute_release_total_and_limit() -> None:
    msg = build(
        {
            "class": "SelectTribute",
            "player": 0,
            "cancelable": False,
            "min": 3,
            "max": 2,
            "cards": [[[21, 0, 4, 0], 2], [[22, 0, 4, 1], 1]],
        }
    )
    assert encode(msg, R.cards([0, 1])).native == b"\x02\x00\x01"
    expect("bad_tribute_total", msg, R.cards([1]))
    six = build(
        {
            "class": "SelectTribute",
            "player": 0,
            "cancelable": False,
            "min": 0,
            "max": 6,
            "cards": [[[30 + i, 0, 4, i], 1] for i in range(6)],
        }
    )
    expect("bad_card_count", six, R.cards([0, 1, 2, 3, 4, 5]))
    expect("bad_card_index", msg, R.cards([0, 0]))


# --- SELECT_SUM ----------------------------------------------------------------------------------------------------


def sum_msg(**over) -> M.SelectSum:
    base = {
        "class": "SelectSum",
        "player": 0,
        "at_least": False,
        "acc": 6,
        "min": 1,
        "max": 1,
        "must": [[[31, 0, 4, 0], 2]],
        "cards": [[[32, 0, 4, 1], 2], [[33, 0, 4, 2], 4]],
    }
    return build(base | over)


def test_sum_emits_must_placeholders() -> None:
    enc = encode(sum_msg(), R.cards([1]))
    assert enc.form == "sum"
    assert enc.native == bytes([2, 0, 1])  # total = must 1 + pick 1; one zero placeholder; index 1
    two = encode(
        sum_msg(must=[[[41, 0, 4, 0], 1], [[42, 0, 4, 1], 2]], acc=6, cards=[[[43, 0, 4, 2], 3]]),
        R.cards([0]),
    )
    assert two.native == bytes([3, 0, 0, 0])


def test_sum_rejects_counts_it_cannot_represent() -> None:
    expect("bad_card_count", sum_msg(min=2, max=2), R.cards([1]))
    expect("bad_card_count", sum_msg(min=0, max=1), R.cards([0, 1]))
    expect("bad_card_index", sum_msg(), R.cards([1, 1]))
    expect("bad_card_index", sum_msg(), R.cards([2]))
    expect("bad_cancel", sum_msg(), R.CANCEL)


def test_sum_rejects_picks_that_only_our_core_accepts() -> None:
    """B3: EDOPro's check has no opmin; MyCard's last-card test is `acc + opmin > o1`.

    A must card with sum_param 0 makes `opmin` 0 along the path: EDOPro accepts acc == o1 on the last
    card, MyCard requires acc > o1. The canonical pick must be rejected, not silently fed (RETRY).
    """
    msg = sum_msg(must=[[[31, 0, 4, 0], 0]], acc=3, cards=[[[32, 0, 4, 1], 3]])
    assert _sum_check_exact([0, 3], 3) is True  # our action layer would offer it
    expect("native_sum_check", msg, R.cards([0]))


def test_sum_at_least_follows_the_native_branch() -> None:
    msg = sum_msg(at_least=True, acc=5, min=0, max=0, must=[], cards=[[[32, 0, 4, 1], 1]])
    expect("native_sum_check", msg, R.cards([0]))


# --- unselect ------------------------------------------------------------------------------------------------------


def unselect(finishable: bool = True, cancelable: bool = False) -> M.SelectUnselectCard:
    return build(
        {
            "class": "SelectUnselectCard",
            "player": 0,
            "finishable": finishable,
            "cancelable": cancelable,
            "min": 1,
            "max": 1,
            "selectable": [[51, 0, 2, 0], [52, 0, 2, 1]],
            "unselectable": [[53, 0, 8, 0]],
        }
    )


def test_unselect_pick_and_cancel() -> None:
    assert encode(unselect(), R.unselect_card(2)).native == b"\x01\x02"
    assert encode(unselect(), R.CANCEL).native == b"\xff\xff\xff\xff"
    assert encode(unselect(finishable=False, cancelable=True), R.CANCEL).native == b"\xff\xff\xff\xff"


def test_unselect_rejects_bad_shape_and_range() -> None:
    expect("bad_unselect", unselect(), R.unselect_card(3))
    expect("bad_unselect", unselect(), struct.pack("<ii", 2, 0))
    expect("bad_canonical", unselect(), struct.pack("<i", 1))
    expect("bad_cancel", unselect(finishable=False, cancelable=False), R.CANCEL)
    # combined lists 257 long: index 256 is in range but cannot be a native u8
    big = build(
        {
            "class": "SelectUnselectCard",
            "player": 0,
            "finishable": False,
            "cancelable": False,
            "min": 1,
            "max": 1,
            "selectable": [[i, 0, 2, i] for i in range(255)],
            "unselectable": [[255, 0, 2, 0], [256, 0, 2, 1]],
        }
    )
    expect("bad_unselect", big, struct.pack("<ii", 1, 256))


# --- place ---------------------------------------------------------------------------------------------------------


def test_place_native_semantics() -> None:
    assert encode(place(), R.place([(0, 4, 2)])).native == b"\x00\x04\x02"
    assert encode(place(count=2), R.place([(0, 4, 2), (1, 8, 3)])).native == b"\x00\x04\x02\x01\x08\x03"
    assert encode(place(raw_count=0, count=1), R.place([(0, 0, 0)])).native == b"\x00\x00\x00"
    assert encode(place(raw_count=0, count=1, player=1), R.place([(1, 0, 0)])).native == b"\x01\x00\x00"
    # the count comes from the raw message when the caller does not pass it
    assert encode(place(raw_count=0, count=1), R.place([(0, 0, 0)])).native == b"\x00\x00\x00"


def test_place_rejects_unknown_or_malformed_zones() -> None:
    expect("bad_place_count", place(count=2), R.place([(0, 4, 2)]))
    expect("bad_place_count", place(count=1), R.place([(0, 4, 2), (1, 4, 3)]))
    expect("bad_place_zone", place(), R.place([(2, 4, 0)]))
    expect("bad_place_zone", place(), R.place([(0, 2, 0)]))
    expect("bad_place_zone", place(), R.place([(0, 4, 7)]))
    expect("bad_place_zone", place(), R.place([(0, 8, 8)]))
    expect("bad_place_zone", place(count=2), R.place([(0, 4, 2), (0, 4, 2)]))
    expect("bad_place_flag", place(flag=1 << 2), R.place([(0, 4, 2)]))
    # a count-0 prompt is one zone with cancel allowed: a real zone is legal, the cancel is the l=0 triple
    assert encode(place(raw_count=0, count=1), R.place([(0, 4, 0)])).native == b"\x00\x04\x00"
    assert encode(place(raw_count=0, count=1), R.place([(0, 8, 1)])).native == b"\x00\x08\x01"
    expect("bad_place_zone", place(raw_count=0, count=1), R.place([(0, 0, 1)]))
    expect("bad_place_count", place(raw_count=0, count=1), R.place([(0, 4, 0), (1, 4, 1)]))
    # a count-1 prompt cannot be turned into the cancel triple
    expect("bad_place_zone", place(raw_count=1, count=1), R.place([(0, 0, 0)]))
    # an explicit raw_count that disagrees with the message is an error, never a silent choice
    expect("bad_place_count", place(raw_count=2, count=2), R.place([(0, 4, 2), (1, 4, 3)]), raw_count=1)


# --- counters ------------------------------------------------------------------------------------------------------


def counter(count: int = 3, cards: list | None = None) -> M.SelectCounter:
    return build(
        {
            "class": "SelectCounter",
            "player": 0,
            "counter_type": 1,
            "count": count,
            "cards": cards or [[[61, 0, 4, 0], 3], [[62, 0, 4, 1], 2]],
        }
    )


def test_counter_native_semantics() -> None:
    assert encode(counter(), R.counters([1, 2])).native == b"\x01\x00\x02\x00"
    assert encode(counter(count=0), R.counters([0, 0])).native == b"\0" * 4


def test_counter_rejects_bad_totals_and_lengths() -> None:
    expect("bad_canonical", counter(), R.counters([1]))
    expect("bad_counter", counter(), R.counters([1, 1]))
    expect("bad_counter", counter(), R.counters([4, 0]))
    expect("bad_counter", counter(), R.counters([-1, 4]))
    expect("bad_counter", counter(cards=[[[61, 0, 4, i], 1] for i in range(129)]), R.counters([0] * 129))


# --- sort ----------------------------------------------------------------------------------------------------------


def sort_msg(n: int = 3) -> M.SortCards:
    return build({"class": "SortCards", "player": 0, "cards": [[70 + i, 0, 2, i] for i in range(n)]})


def test_sort_permutation_and_keep_order() -> None:
    assert encode(sort_msg(), R.sort([2, 0, 1])).native == b"\x02\x00\x01"
    assert encode(sort_msg(), R.sort(None)).native == b"\xff"
    assert encode(sort_msg(), R.sort(None)).form == "sort_keep"


def test_sort_rejects_non_permutations() -> None:
    expect("bad_sort", sort_msg(), R.sort([0, 0, 1]))
    expect("bad_sort", sort_msg(), R.sort([3, 0, 1]))
    expect("bad_sort", sort_msg(), R.sort([0, 1]))


def test_sort_chain_is_unsupported() -> None:
    msg = build({"class": "SortCards", "player": 0, "msg_type": C.MSG_SORT_CHAIN, "cards": [[70, 0, 2, 0]]})
    expect("unsupported_sort_chain", msg, R.sort([0]))


# --- announce race / attribute -------------------------------------------------------------------------------------


def test_announce_native_bits() -> None:
    assert encode(race(available=0b111, count=2), R.announce_race(0b011)).native == b"\x03\0\0\0"
    attrib = build({"class": "AnnounceAttrib", "player": 0, "count": 1, "available": 0x30})
    assert encode(attrib, R.announce_attrib(0x10)).native == b"\x10\0\0\0"


def test_announce_rejects_width_bits_and_count() -> None:
    expect("race_width", race(), R.announce_race(1 << 32))
    expect("race_bits", race(available=0b11, count=1), R.announce_race(0b100))
    expect("race_bits", race(available=0b111, count=1), R.announce_race(0b11))
    expect(
        "attrib_bits",
        build({"class": "AnnounceAttrib", "player": 0, "count": 1, "available": 0x10}),
        R.announce_attrib(0x20),
    )
    expect(
        "attrib_bits",
        build({"class": "AnnounceAttrib", "player": 0, "count": 2, "available": 0x30}),
        R.announce_attrib(0x10),
    )


# --- dispatch ------------------------------------------------------------------------------------------------------


def test_unknown_message_is_named() -> None:
    with pytest.raises(ResponseError) as e:
        encode(M.Message(C.MSG_WIN, b""), R.int32(0))
    assert e.value.reason == "unknown_select"


def test_every_form_fits_the_core_buffer() -> None:
    for _name, spec in FIXTURE_PARAMS:
        enc = encode(
            build(spec["message"]),
            canonical_of(spec["canonical"]),
            raw_count=spec["message"].get("raw_count"),
        )
        assert len(enc.native) <= SIZE_RETURN_VALUE
