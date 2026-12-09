"""ADR 0013 §7.5 layout oracle for the standalone MyCard walker/non-select slice.

Three independent statements per verified fixture, none of which is the re-encoder compared with itself:

1. the raw `.bin` is real MyCard writer output (pinned by `capture.json`);
2. the expected canonical bytes are packed here from a hand-derived field table written off the
   **MyCard and EDOPro writer lines** in ADR 0013 §2b (`<fixture>.json`), not from
   `legacy.translate`;
3. the consumer differential lives in `test_backend_consumer_fold.py`.

`messages.py` decodes only the select/loop types; every other type falls through to
`Message(type, raw)`, so comparing dataclasses for the non-select rows would prove nothing. Those
rows are checked by exact bytes (here) and the consumer fold, never by a dataclass
(`test_non_select_parse_one_is_vacuous` pins that fact).
"""

from __future__ import annotations

import ast
import json
import struct
import sys
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.mycard import reencode, to_record

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "backend"
MCARD = FIX / "mycard"
MANIFEST = json.loads((FIX / "manifest.json").read_text())
CAPTURE = json.loads((MCARD / "capture.json").read_text())

sys.path.insert(0, str(FIX))
import pack_expected  # noqa: E402  (struct-only hand packer, the declared `derived_by`)

ORACLE_SHA256 = "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65"


def _json(name: str) -> dict:
    return json.loads((MCARD / f"{name}.json").read_text())


def _raw(name: str) -> bytes:
    return (MCARD / f"{name}.bin").read_bytes()


# --- hand packers: our writer layout (third_party/ygopro-core), not legacy.translate ---------------


def _u8(v: int) -> bytes:
    return struct.pack("<B", int(v))


def _u32(v: int) -> bytes:
    return struct.pack("<I", int(v))


def _loc(con: int, loc: int, seq: int, pos: int) -> bytes:
    """EDOPro loc_info (10 B), the layout named in ADR 0013 §2b."""
    return _u8(con) + _u8(loc) + _u32(seq) + _u32(pos)


def _pack_draw(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + b"".join(
        _u32(c["code"]) + _u32(c["position"]) for c in f["cards"]
    )


def _pack_deck_top(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + _u32(f["code"]) + _u32(f["position"])


def _pack_reverse_deck(e: dict) -> bytes:
    return _u8(e["type"])


def _pack_shuffle_extra(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["count"]) + b"".join(_u32(c) for c in f["codes"])


def _pack_swap_grave_deck(e: dict) -> bytes:
    f = e["edopro_fields"]
    mask = bytes.fromhex(f["mask"])
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["extra_count"]) + _u32(len(mask)) + mask


def _pack_confirm_extratop(e: dict) -> bytes:
    f = e["edopro_fields"]
    rows = b"".join(
        _u32(c["code"]) + _u8(c["controller"]) + _u8(c["location"]) + _u32(c["sequence"]) for c in f["cards"]
    )
    return _u8(e["type"]) + _u8(f["viewer"]) + _u32(f["count"]) + rows


def _pack_shuffle_set_card(e: dict) -> bytes:
    f = e["edopro_fields"]
    out = _u8(e["type"]) + _u8(f["location"]) + _u8(f["count"])
    for row in f["old"] + f["overlay_hosts"]:
        out += _loc(0, 0, 0, 0) if row is None else _loc(
            row["controller"], row["location"], row["sequence"], row["position"]
        )
    return out


def _pack_lpupdate(e: dict) -> bytes:
    f = e["edopro_fields"]
    return _u8(e["type"]) + _u8(f["player"]) + _u32(f["lp"])


def _pack_retry(e: dict) -> bytes:
    return _u8(e["type"])


PACKERS = {
    "DRAW": _pack_draw,
    "DECK_TOP": _pack_deck_top,
    "REVERSE_DECK": _pack_reverse_deck,
    "SHUFFLE_EXTRA": _pack_shuffle_extra,
    "SWAP_GRAVE_DECK": _pack_swap_grave_deck,
    "CONFIRM_EXTRATOP": _pack_confirm_extratop,
    "SHUFFLE_SET_CARD": _pack_shuffle_set_card,
    "SHUFFLE_SET_CARD_overlay": _pack_shuffle_set_card,
    "LPUPDATE": _pack_lpupdate,
    "RETRY": _pack_retry,
}


def _verified_fixtures() -> list[tuple[str, str]]:
    out = []
    for section in ("standalone", "additional"):
        for name, row in MANIFEST[section].items():
            if row.get("status") == "verified":
                out.extend((name, fx) for fx in row.get("fixtures") or [name])
    return sorted(out)


@pytest.mark.parametrize(("row", "fixture"), _verified_fixtures())
def test_verified_fixture_matches_hand_derived_layout(row: str, fixture: str):
    expected = _json(fixture)
    raw = _raw(fixture)
    assert expected["type"] == raw[0]
    assert expected["mycard_length"] == len(raw)
    row_obj = MANIFEST["standalone"].get(row) or MANIFEST["additional"][row]
    assert row_obj["type"] == raw[0]

    context = expected.get("context")
    got = reencode.recode_one(raw, message_context=context)
    assert got is not None
    want = PACKERS[fixture](expected) if fixture in PACKERS else pack_expected.pack(expected)
    assert want.hex() == expected["expected_hex"]
    assert got == want
    assert got.hex() == expected["expected_hex"]
    assert len(got) == len(want)
    # The declared struct-only packer is a second, independent statement of the same layout.
    assert expected["derived_by"] == pack_expected.PACKER
    assert pack_expected.pack(expected) == want


def test_declared_hand_packer_imports_struct_only():
    tree = ast.parse((FIX / "pack_expected.py").read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module not in ("__future__",):
            names.add(node.module)
    assert names == {"struct"}, names


def test_raw_bin_is_the_hand_offset_slice_of_the_untouched_buffer():
    for fixture in sorted(PACKERS):
        raw = _raw(fixture)
        row = CAPTURE["rows"][fixture]
        buf = bytes.fromhex(row["buffer_hex"])
        assert buf[row["offset"] : row["offset"] + len(raw)] == raw
        assert _json(fixture)["mycard_length"] == len(raw)
        assert CAPTURE["mycard_core"]["sha256"] == ORACLE_SHA256


def test_manifest_enumerates_every_d_row():
    d_standalone = {
        "MSG_MOVE", "MSG_DRAW", "MSG_CONFIRM_CARDS", "MSG_SHUFFLE_HAND", "MSG_SHUFFLE_EXTRA",
        "MSG_CHAINING", "MSG_SUMMONING", "MSG_SPSUMMONING", "MSG_FLIPSUMMONING", "MSG_SET", "MSG_ATTACK",
        "MSG_HINT", "MSG_CARD_HINT", "MSG_PLAYER_HINT", "MSG_SHUFFLE_SET_CARD", "MSG_DECK_TOP",
        "MSG_SWAP_GRAVE_DECK",
    }  # fmt: skip
    d_select = {
        "MSG_SELECT_BATTLECMD", "MSG_SELECT_IDLECMD", "MSG_SELECT_EFFECTYN", "MSG_SELECT_YESNO",
        "MSG_SELECT_OPTION", "MSG_SELECT_CARD", "MSG_SELECT_UNSELECT_CARD", "MSG_SELECT_CHAIN",
        "MSG_SELECT_TRIBUTE", "MSG_SELECT_COUNTER", "MSG_SELECT_SUM", "MSG_SORT_CARD", "MSG_ANNOUNCE_RACE",
        "MSG_ANNOUNCE_CARD", "MSG_ANNOUNCE_NUMBER",
    }  # fmt: skip
    assert set(MANIFEST["standalone"]) == d_standalone
    assert set(MANIFEST["select"]) == d_select
    for section, names in (("standalone", d_standalone), ("select", d_select)):
        for name in names:
            row = MANIFEST[section][name]
            assert row["type"] == getattr(C, name), name
            assert row["status"] in ("verified", "pending"), name
            assert row["writer"], name
            if row["status"] == "pending":
                assert row.get("obligation"), name
    # The six recorded-wire select rows need no introspection; the nine card-list selects and both
    # live metadata rows remain dependent work and must not claim verification.
    independent = {
        "MSG_ANNOUNCE_CARD", "MSG_ANNOUNCE_NUMBER", "MSG_ANNOUNCE_RACE",
        "MSG_SELECT_OPTION", "MSG_SELECT_YESNO", "MSG_SORT_CARD",
    }  # fmt: skip
    for name, row in MANIFEST["select"].items():
        if name in independent:
            assert row["status"] == "verified", name
            assert row["requires"] == "select_independent", name
        else:
            assert row["status"] == "pending", name
            assert row["requires"] == "select_info", name
    assert all(row["status"] == "pending" for row in MANIFEST["live"].values())


# --- MSG_ATTACK: three writer variants and the real redirect battle --------------------------------


def _attack_scenario() -> dict:
    return CAPTURE["scenarios"]["P1-redirect"]


def test_attack_row_names_three_variants_and_pins_trap_provenance():
    row = MANIFEST["standalone"]["MSG_ATTACK"]
    assert row["status"] == "verified"
    assert row["fixtures"] == ["ATTACK_direct", "ATTACK_monster", "ATTACK_redirect"]
    spec = row["attack"]
    trap = _attack_scenario()["trap"]
    assert trap["code"] == spec["trap"] == 10045474
    for engine in ("mycard", "edopro"):
        assert trap[engine]["alias"] == 0  # alias-zero in both DBs
        assert trap[engine]["type"] == C.TYPE_TRAP
    script = FIX / spec["script"]
    assert script.is_file()
    import hashlib

    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    assert trap["script"]["sha256"] == sha
    for fixture in ("ATTACK_monster", "ATTACK_redirect"):
        assert CAPTURE["rows"][fixture]["script_sha256"] == sha
    for fixture in row["fixtures"]:
        assert row["cpp"][fixture]["comparable"] is True
        assert (FIX / "cpp" / f"{fixture}.bin").read_bytes() == reencode.recode_one(
            (MCARD / f"{fixture}.bin").read_bytes())


def test_attack_redirect_is_one_battle_with_the_trap_chain_between_the_attacks():
    spec = MANIFEST["standalone"]["MSG_ATTACK"]["attack"]
    scenario = _attack_scenario()
    attacks = [t for t in scenario["trace"] if t["type"] == C.MSG_ATTACK]
    assert len(attacks) == 2
    normal, redirect = attacks
    chain = next(t for t in scenario["trace"] if t["type"] == C.MSG_CHAINING)
    assert (normal["target"]["controller"], normal["target"]["location"],
            normal["target"]["sequence"]) == (1, C.LOCATION_MZONE, 0)
    assert (redirect["target"]["controller"], redirect["target"]["location"],
            redirect["target"]["sequence"]) == (1, C.LOCATION_MZONE, 1)
    assert chain["code"] == spec["trap"]
    assert normal["step"] < chain["step"] < redirect["step"]
    assert normal["attacker"] == redirect["attacker"]  # the same attack stayed in the battle
    # The direct attack is its own normal-writer run.
    direct = [t for t in CAPTURE["scenarios"]["P1-direct"]["trace"] if t["type"] == C.MSG_ATTACK]
    assert len(direct) == 1 and not any(direct[0]["target"][k] for k in ("controller", "location", "sequence"))


def test_attack_redirect_target_was_legal_and_both_canonical_targets_match():
    normal = reencode.recode_one((MCARD / "ATTACK_monster.bin").read_bytes())
    redirect = reencode.recode_one((MCARD / "ATTACK_redirect.bin").read_bytes())
    direct = reencode.recode_one((MCARD / "ATTACK_direct.bin").read_bytes())
    assert direct[11:21] == bytes(10)
    for canonical, seq in ((normal, 0), (redirect, 1)):
        assert canonical[11] == 1 and canonical[12] == C.LOCATION_MZONE
        assert struct.unpack_from("<I", canonical, 13)[0] == seq
        assert struct.unpack_from("<I", canonical, 17)[0] == C.POS_FACEUP_ATTACK
        assert len(canonical) == 21
    want = {"code": 423706, "position": C.POS_FACEUP_ATTACK, "sequence": 1}
    for fixture in ("ATTACK_monster", "ATTACK_redirect"):
        assert CAPTURE["rows"][fixture]["checkpoint"]["1:4"][1] == want


def test_attack_select_format_names_the_trap_and_the_seq0_monster_on_both_cores():
    from decklight.mycard import legacy

    scenario = _attack_scenario()
    for key, parser in (("selects", legacy.parse_select), ("cpp_selects", M.parse_one)):
        rows = scenario[key]
        card = next(r for r in rows if r["type"] == C.MSG_SELECT_CARD and r["chosen"] >= 0)
        parsed = parser(bytes.fromhex(card["raw_hex"]))
        offered = parsed.cards[card["chosen"]]
        assert (offered.controller, offered.location, offered.sequence) == (1, C.LOCATION_MZONE, 0), key
        chain = next(r for r in rows if r["type"] == C.MSG_SELECT_CHAIN and r["chosen"] >= 0)
        parsed = parser(bytes.fromhex(chain["raw_hex"]))
        trap = parsed.chains[chain["chosen"]].card
        assert (trap.code, trap.controller, trap.location, trap.sequence) == (
            10045474, 1, C.LOCATION_SZONE, 0), key
        assert len(parsed.chains) == 1  # the only allowed response was this trap



def test_shuffle_set_card_keeps_both_lists_and_both_producer_paths():
    sset = _json("SHUFFLE_SET_CARD")
    overlay = _json("SHUFFLE_SET_CARD_overlay")
    for fixture, e in (("SHUFFLE_SET_CARD", sset), ("SHUFFLE_SET_CARD_overlay", overlay)):
        # Native and canonical projections stay separate: the native table is what MyCard wrote,
        # the EDOPro table is what our consumers get.
        assert set(e["mycard_fields"]) == set(e["edopro_fields"])
        assert "old" in e["mycard_fields"] and "overlay_hosts" in e["mycard_fields"]
        n = e["mycard_fields"]["count"]
        assert e["mycard_length"] == 3 + 8 * n
        canonical = reencode.recode_one(_raw(fixture))
        # Both lists are retained: n old locations + n overlay hosts, each 10 bytes in our layout.
        assert len(canonical) == 3 + 20 * n
    assert sset["mycard_fields"]["overlay_hosts"] == [None, None]  # Duel.SSet: zero sentinels
    hosts = overlay["mycard_fields"]["overlay_hosts"]
    assert hosts[0] is None and hosts[1] is not None  # ShuffleSetCard: one overlay host, one sentinel
    assert hosts[1] == {
        "controller": 0,
        "location": C.LOCATION_MZONE,
        "sequence": 1,
        "position": C.POS_FACEDOWN_DEFENSE,
    }



def test_verified_rows_have_their_own_fixture_evidence():
    for name, row in MANIFEST["standalone"].items():
        if row["status"] != "verified":
            continue
        fixtures = row.get("fixtures") or [name]
        assert fixtures
        for fx in fixtures:
            assert (MCARD / f"{fx}.bin").is_file()
            assert (MCARD / f"{fx}.json").is_file()
            assert fx in PACKERS or MANIFEST["standalone"][name]["type"] in pack_expected.supported()
            if row.get("truth", True) is not False:
                assert (MCARD / f"{fx}.truth.json").is_file()



# --- independent size gates from ADR 0013 §2b writer lines ----------------------------------------


def _old_loc(con: int, loc: int, seq: int, pos: int) -> bytes:
    """MyCard packed location: con u8, loc u8, seq u8, pos/overlay u8."""
    return bytes([con, loc, seq, pos])


def test_move_gate_is_29_bytes():
    code, reason = 0x12345678, 0x10
    raw = _u8(C.MSG_MOVE) + _u32(code) + _old_loc(0, C.LOCATION_DECK, 3, 8) + _old_loc(0, C.LOCATION_HAND, 2, 10)
    raw += _u32(reason)
    got = reencode.recode_one(raw)
    want = (
        _u8(C.MSG_MOVE) + _u32(code)
        + _loc(0, C.LOCATION_DECK, 3, 8) + _loc(0, C.LOCATION_HAND, 2, 10) + _u32(reason)
    )
    assert got == want and len(got) == 29


def test_draw_gate_is_6_plus_8n_and_keeps_writer_positions():
    raw = _u8(C.MSG_DRAW) + _u8(1) + _u8(2) + _u32(0x80000000 | 111) + _u32(222)
    got = reencode.recode_one(raw)
    assert len(got) == 6 + 8 * 2
    assert got == (
        _u8(C.MSG_DRAW) + _u8(1) + _u32(2) + _u32(111) + _u32(C.POS_FACEUP) + _u32(222) + _u32(C.POS_FACEDOWN)
    )


def test_confirm_cards_gate_is_6_plus_10n():
    raw = _u8(C.MSG_CONFIRM_CARDS) + _u8(1) + _u8(0) + _u8(2)
    raw += _u32(111) + bytes([0, C.LOCATION_HAND, 3]) + _u32(222) + bytes([1, C.LOCATION_HAND, 0])
    got = reencode.recode_one(raw)
    assert len(got) == 6 + 10 * 2
    assert got == (
        _u8(C.MSG_CONFIRM_CARDS) + _u8(1) + _u32(2)
        + _u32(111) + _u8(0) + _u8(C.LOCATION_HAND) + _u32(3)
        + _u32(222) + _u8(1) + _u8(C.LOCATION_HAND) + _u32(0)
    )


def test_chaining_gate_is_33_bytes():
    raw = _u8(C.MSG_CHAINING) + _u32(0x1234) + _old_loc(0, C.LOCATION_SZONE, 1, 1)
    raw += bytes([1, C.LOCATION_MZONE, 2]) + _u32(0x100000) + _u8(5)
    got = reencode.recode_one(raw)
    assert len(got) == 33
    assert got == (
        _u8(C.MSG_CHAINING) + _u32(0x1234) + _loc(0, C.LOCATION_SZONE, 1, 1)
        + _u8(1) + _u8(C.LOCATION_MZONE) + _u32(2) + struct.pack("<Q", 0x100000) + _u32(5)
    )


def test_placements_gate_is_15_bytes():
    for t in (C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING, C.MSG_SET):
        raw = _u8(t) + _u32(0x1234) + _old_loc(0, C.LOCATION_HAND, 2, C.POS_FACEUP_ATTACK)
        got = reencode.recode_one(raw)
        assert got == _u8(t) + _u32(0x1234) + _loc(0, C.LOCATION_HAND, 2, C.POS_FACEUP_ATTACK)
        assert len(got) == 15


def test_face_down_sp_summoning_redacts_the_code_like_edopro():
    """MyCard writes the code; EDOPro writes 0 for a face-down special summon (operations.cpp:3144-3148)."""
    raw = _u8(C.MSG_SPSUMMONING) + _u32(0x1234) + _old_loc(0, C.LOCATION_MZONE, 1, C.POS_FACEDOWN_DEFENSE)
    got = reencode.recode_one(raw)
    assert got == _u8(C.MSG_SPSUMMONING) + _u32(0) + _loc(0, C.LOCATION_MZONE, 1, C.POS_FACEDOWN_DEFENSE)
    face_up = _u8(C.MSG_SPSUMMONING) + _u32(0x1234) + _old_loc(0, C.LOCATION_MZONE, 1, C.POS_FACEUP_ATTACK)
    assert reencode.recode_one(face_up)[1:5] == _u32(0x1234)


def test_attack_gate_is_21_bytes():
    raw = _u8(C.MSG_ATTACK) + _old_loc(0, C.LOCATION_MZONE, 1, 1) + _old_loc(1, C.LOCATION_MZONE, 0, 4)
    got = reencode.recode_one(raw)
    assert got == (
        _u8(C.MSG_ATTACK) + _loc(0, C.LOCATION_MZONE, 1, 1) + _loc(1, C.LOCATION_MZONE, 0, 4)
    )
    assert len(got) == 21


# --- typed, contextual failures -------------------------------------------------------------------


def test_deck_top_requires_writer_time_position():
    raw = _raw("DECK_TOP")
    with pytest.raises(ValueError, match="DECK_TOP needs the writer-time top-card position"):
        reencode.recode_one(raw)
    assert reencode.recode_one(raw, message_context={"position": C.POS_FACEDOWN_DEFENSE})


def test_deck_top_face_up_bit_is_only_face_up_defense():
    code = 62966332
    face_up = _u8(C.MSG_DECK_TOP) + _u8(0) + _u8(0) + _u32(code | 0x80000000)
    with pytest.raises(ValueError, match="POS_FACEUP_DEFENSE"):
        reencode.recode_one(face_up, message_context={"position": C.POS_FACEDOWN_DEFENSE})
    assert reencode.recode_one(face_up)[-4:] == struct.pack("<I", C.POS_FACEUP_DEFENSE)
    face_down = _u8(C.MSG_DECK_TOP) + _u8(0) + _u8(0) + _u32(code)
    with pytest.raises(ValueError, match="high bit is clear"):
        reencode.recode_one(face_down, message_context={"position": C.POS_FACEUP_DEFENSE})



def test_swap_grave_deck_requires_extra_count():
    raw = _raw("SWAP_GRAVE_DECK")
    with pytest.raises(ValueError, match="extra_count"):
        reencode.recode_one(raw)
    got = reencode.recode_one(raw, message_context={"extra_count": 1})
    assert got == PACKERS["SWAP_GRAVE_DECK"](_json("SWAP_GRAVE_DECK"))
    with pytest.raises(ValueError, match="out of u32 range"):
        reencode.recode_one(raw, message_context={"extra_count": -1})
    with pytest.raises(ValueError, match="mapping"):
        reencode.recode_one(raw, message_context=[1])


def test_unsupported_types_raise_contextually_and_are_never_dropped():
    for t in (C.MSG_RELOAD_FIELD, C.MSG_TAG_SWAP, C.MSG_CUSTOM_MSG, C.MSG_REMOVE_CARDS):
        with pytest.raises(ValueError, match="unsupported MyCard message"):
            reencode.recode_one(bytes([t]))
    # Direct recode_one of the debug-only RELOAD_FIELD frame, with a body, is still rejected.
    with pytest.raises(ValueError, match="RELOAD_FIELD|unsupported MyCard message"):
        reencode.recode_one(bytes([C.MSG_RELOAD_FIELD]) + b"\0" * 32)
    with pytest.raises(ValueError, match="unsupported MyCard message"):
        reencode.recode_one(bytes([0xFF]) + b"\0" * 8)


def test_protocol_drops_are_counted_not_encoder_output():
    ai = _u8(C.MSG_AI_NAME) + struct.pack("<H", 2) + b"me" + b"\0"
    hint = _u8(C.MSG_SHOW_HINT) + struct.pack("<H", 1) + b"x" + b"\0"
    refresh = _u8(C.MSG_REFRESH_DECK) + b"\0"
    assert reencode.recode_one(ai) is None
    assert reencode.recode_one(hint) is None
    assert reencode.recode_one(refresh) is None
    buf = ai + refresh + _raw("DRAW")
    framed, dropped = reencode.recode_report(buf)
    assert dropped == {C.MSG_AI_NAME: 1, C.MSG_REFRESH_DECK: 1}
    assert M.split_buffer(framed) == [reencode.recode_one(_raw("DRAW"))]


def test_length_and_empty_contract():
    with pytest.raises(ValueError, match="empty"):
        reencode.recode_one(b"")
    with pytest.raises(ValueError, match="empty"):
        reencode.message_length(b"")
    with pytest.raises(TypeError):
        reencode.message_length("not bytes")  # type: ignore[arg-type]
    draw = _raw("DRAW")
    with pytest.raises(ValueError, match="walker reads"):
        reencode.recode_one(draw + b"\0")
    with pytest.raises(ValueError, match="truncated"):
        reencode.message_length(draw[:2])


def test_recode_buffer_frames_every_message_and_no_zero_length_frame():
    buf = _raw("DRAW") + _raw("SHUFFLE_SET_CARD") + _raw("SHUFFLE_EXTRA")
    out = reencode.recode_buffer(buf)
    frames = M.split_buffer(out)
    expected = [reencode.recode_one(m) for m in reencode.split_mycard(buf)]
    assert frames == expected
    assert all(len(f) >= 1 for f in frames)
    assert sum(len(f) + 4 for f in frames) == len(out)


def test_context_can_be_keyed_by_raw_offset():
    buf = _raw("DECK_TOP") + _raw("DRAW")  # DECK_TOP's buffer fixture is one message
    with pytest.raises(ValueError, match="position"):
        reencode.recode_buffer(buf)
    framed = reencode.recode_buffer(buf, message_context={0: {"position": C.POS_FACEDOWN_DEFENSE}})
    assert len(M.split_buffer(framed)) == 2


def test_no_second_select_encoder():
    assert reencode.pack_select is to_record.pack_select
    assert reencode.pack_select.__module__ == "decklight.mycard.to_record"


def test_non_select_parse_one_is_vacuous():
    """The reason these rows are checked by bytes and the consumer fold, not by a dataclass."""
    for name in ("DRAW", "SHUFFLE_SET_CARD", "MOVE"):
        raw = _raw(name) if (MCARD / f"{name}.bin").is_file() else None
        if raw is None:
            continue
        got = reencode.recode_one(raw)
        msg = M.parse_one(got)
        assert type(msg) is M.Message
        assert msg.raw == got
