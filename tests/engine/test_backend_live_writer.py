"""ADR 0013 stage 1a `live-writer` mechanism checkpoint (not acceptance of the two `live` rows).

The committed batches are the three retained synthetic writer duels.  This module states, without
using the encoder as its own oracle:

1. the hand `struct` packer reproduces every canonical frame (`pack_expected.py`);
2. the original whole batch is framed at the same offsets by an independent writer-length splitter
   (`metadata_context.split_writer_batch`) and by the production walker;
3. the recode context is built **only** from the ordered rows, and the recoded canonical frames equal
   the hand-packed list; without rows a clear-bit DECK_TOP or SWAP cannot recode;
4. DECK_TOP canonical bytes equal EDOPro exactly; SWAP shares the first six bytes and the canonical
   mask is the documented empty projection (byte 6 is the first difference).

The negative controls are independent of the fixture's expected table: wrong offset, interior
offset, wrong kind, missing row, extra row, swapped slot values, high-bit/clear-bit value confusion,
out-of-range positions, duplicate offsets and a trailing partial metadata row each fail.

The `live` rows stay pending; 3 of 12 DECK_TOP sites plus the one SWAP site are witnessed, the
other nine are explicitly pending and fail closed.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.mycard import reencode

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "backend"
MCARD = FIX / "mycard"
MANIFEST = json.loads((FIX / "manifest.json").read_text())
CAPTURE = json.loads((MCARD / "capture.json").read_text())

sys.path.insert(0, str(FIX))
from scripts.data.mycard import metadata_adapter as A  # noqa: E402
from scripts.data.mycard import metadata_context as MCX  # noqa: E402
import pack_expected  # noqa: E402

LIVE = {
    "DECK_TOP_live_clear": {"rows": [(1, 38, 1), (8, 38, 8)], "types": [37, 38, 38]},
    "DECK_TOP_live_high": {"rows": [(0, 38, 4)], "types": [38]},
    "SWAP_GRAVE_DECK_live": {"rows": [(0, 35, 1)], "types": [35]},
}
ORACLE_SHA256 = "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65"
METADATA_SHA256 = "f91f0fcabdb880239d02d1569610bb9d068d2099696d316dd69395faea146705"
EDOPRO_SHA256 = "e738d31556cb66673a3e2aef59194a12f520fd03ac7d4dad959df7b8cfe0e408"


def _json(name: str) -> dict:
    return json.loads((MCARD / f"{name}.json").read_text())


def _raw(name: str) -> bytes:
    return (MCARD / f"{name}.bin").read_bytes()


# --- the three committed batches ---------------------------------------------------------------


@pytest.mark.parametrize("fixture", sorted(LIVE))
def test_hand_packer_and_independent_framing(fixture: str):
    expected = _json(fixture)
    raw = _raw(fixture)
    assert "context" not in expected  # never a hand-supplied position
    assert expected["mycard_length"] == len(raw)
    assert expected["raw_sha256"] == CAPTURE["rows"][fixture]["raw_sha256"]
    frames = expected["frames"]
    assert [f["type"] for f in frames] == LIVE[fixture]["types"]
    offset = 0
    for frame in frames:
        assert frame["offset"] == offset
        assert raw[offset] == frame["type"]
        assert len(bytes.fromhex(frame["expected_hex"])) >= 1
        assert pack_expected.pack(frame).hex() == frame["expected_hex"]
        offset += frame["mycard_length"]
    assert offset == len(raw)
    independent = MCX.split_writer_batch(raw)
    assert independent == [(f["offset"], raw[f["offset"]:f["offset"] + f["mycard_length"]]) for f in frames]
    assert list(reencode._walk(raw)) == independent


@pytest.mark.parametrize("fixture", sorted(LIVE))
def test_row_derived_context_reproduces_the_hand_canonical_frames(fixture: str):
    expected = _json(fixture)
    raw = _raw(fixture)
    rows = [tuple(r) for r in expected["rows"]]
    context = MCX.context_for_batch(raw, rows)
    assert set(context) == {row[0] for row in rows}
    assert reencode.recode_buffer(raw, message_context=context).hex() == "".join(
        struct.pack("<I", len(bytes.fromhex(f["expected_hex"]))).hex() + f["expected_hex"]
        for f in expected["frames"])
    got = M.split_buffer(reencode.recode_buffer(raw, message_context=context))
    assert got == [bytes.fromhex(f["expected_hex"]) for f in expected["frames"]]


def test_two_clear_slots_and_the_high_bit_sentinel():
    clear = _json("DECK_TOP_live_clear")
    high = _json("DECK_TOP_live_high")
    assert [r[2] for r in clear["rows"]] == [1, 8]
    # Both clear-bit frames have the bit clear and the row value is the canonical position.
    raw = _raw("DECK_TOP_live_clear")
    got = M.split_buffer(reencode.recode_buffer(raw, message_context=MCX.context_for_batch(raw, clear["rows"])))
    for i, (frame, value) in enumerate(zip(clear["frames"][1:], (1, 8), strict=True), start=1):
        code = struct.unpack_from("<I", raw, frame["offset"] + 3)[0]
        assert not code & 0x80000000
        assert struct.unpack_from("<I", got[i], 10)[0] == value
    # The high-bit frame carries the sentinel 0x80000000 in the raw code and row value 0x4.
    hraw = _raw("DECK_TOP_live_high")
    code = struct.unpack_from("<I", hraw, 3)[0]
    assert code & 0x80000000 and code & 0x7FFFFFFF == 423706
    hgot = M.split_buffer(reencode.recode_buffer(hraw, message_context=MCX.context_for_batch(hraw, high["rows"])))
    assert hgot == [bytes.fromhex(high["frames"][0]["expected_hex"])]
    assert struct.unpack_from("<I", hgot[0], 10)[0] == C.POS_FACEUP_DEFENSE
    # A high-bit row is optional for the consumer/encoder; when present it must be 0x4.
    assert MCX.context_for_batch(hraw, []) == {}
    assert reencode.recode_buffer(hraw, message_context={}).hex() == (
        struct.pack("<I", 14).hex() + high["frames"][0]["expected_hex"])


def test_swap_pre_insert_count_and_empty_canonical_mask():
    expected = _json("SWAP_GRAVE_DECK_live")
    raw = _raw("SWAP_GRAVE_DECK_live")
    assert expected["rows"] == [[0, 35, 1]]
    got = M.split_buffer(reencode.recode_buffer(raw, message_context=MCX.context_for_batch(raw, expected["rows"])))
    assert got == [bytes.fromhex("23000100000000000000")]
    assert len(got[0]) == 10
    assert struct.unpack_from("<I", got[0], 2)[0] == 1
    assert struct.unpack_from("<I", got[0], 6)[0] == 0  # empty canonical mask
    # The receipt records the pre-insert count with one face-down Extra present and one face-up
    # Pendulum excluded; a post-insert value (2) is not what the row says.
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(raw, [(0, 35, 1), (0, 35, 2)])


@pytest.mark.parametrize("fixture", sorted(LIVE))
def test_edopro_comparison_is_exact_for_deck_top_and_six_bytes_for_swap(fixture: str):
    expected = _json(fixture)
    for frame in expected["frames"]:
        if frame["type"] not in MCX.WRITER_KINDS:
            continue
        spec = expected["cpp"][str(frame["offset"])]
        cpp = (FIX / "cpp" / f"{spec['file']}.bin").read_bytes()
        assert len(cpp) > 0
        canonical = bytes.fromhex(frame["expected_hex"])
        if spec["comparable"]:
            assert canonical == cpp
        else:
            assert spec["shared_prefix"] == 6
            assert canonical[:6] == cpp[:6]
            assert canonical[6] != cpp[6]
            assert canonical[0] == cpp[0] == C.MSG_SWAP_GRAVE_DECK


# --- independent negatives ----------------------------------------------------------------------


def test_negative_wrong_offset_kind_missing_and_extra_rows():
    raw = _raw("DECK_TOP_live_clear")
    walked = MCX.split_writer_batch(raw)
    good = [(1, 38, 1), (8, 38, 8)]
    assert MCX.metadata_context(good, walked) == {1: {"position": 1}, 8: {"position": 8}}
    for bad in (
        [(0, 38, 8), (8, 38, 8)],      # REVERSE_DECK frame start, wrong kind
        [(2, 38, 1), (8, 38, 8)],      # interior offset
        [(7, 38, 1), (8, 38, 8)],      # interior offset
        [(1, 38, 1)],                  # missing slot 8
        [],                            # both clear rows missing
        [(1, 38, 1), (8, 38, 8), (15, 38, 8)],  # past the batch end
        [(1, 38, 1), (1, 38, 8)],      # duplicate offset
        [(8, 38, 8), (1, 38, 1)],      # unordered
    ):
        with pytest.raises(A.MetadataError):
            MCX.metadata_context(bad, walked)
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(raw, [(1, 35, 1), (8, 38, 8)])  # wrong kind on a DECK_TOP frame
    # A SWAP row is mandatory, and its frame cannot take a DECK_TOP-kind row.
    swap = _raw("SWAP_GRAVE_DECK_live")
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(swap, [])
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(swap, [(0, 38, 1)])


def test_negative_swapped_slot_values_only_fail_with_the_hand_table():
    raw = _raw("DECK_TOP_live_clear")
    expected = [tuple(r) for r in _json("DECK_TOP_live_clear")["rows"]]
    swapped = [(1, 38, 8), (8, 38, 1)]
    # The adapter alone accepts both clear-bit values; the swapped pair is structurally legal.
    A.validate(raw, swapped)
    # The exact hand table rejects the permutation.
    with pytest.raises(A.MetadataError):
        A.validate(raw, swapped, expected=expected)
    # And the row-derived canonical bytes are not the hand list.
    got = M.split_buffer(reencode.recode_buffer(raw, message_context=MCX.context_for_batch(raw, swapped)))
    want = [bytes.fromhex(f["expected_hex"]) for f in _json("DECK_TOP_live_clear")["frames"]]
    assert got != want
    # Wrong value on one clear slot (8 for the 0x1 slot) is accepted by the adapter without a
    # table and rejected with it.
    A.validate(raw, [(1, 38, 8), (8, 38, 8)])
    with pytest.raises(A.MetadataError):
        A.validate(raw, [(1, 38, 8), (8, 38, 8)], expected=expected)


def test_negative_high_bit_and_clear_bit_value_confusion():
    high = _raw("DECK_TOP_live_high")
    clear = _raw("DECK_TOP_live_clear")
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(high, [(0, 38, 8)])       # high-bit row must be 0x4
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(clear, [(1, 38, 4), (8, 38, 8)])  # clear-bit row cannot claim 0x4
    for value in (0, 0x10, 0x1F):
        with pytest.raises(A.MetadataError):
            MCX.context_for_batch(high, [(0, 38, value)])
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(_raw("SWAP_GRAVE_DECK_live"), [(0, 35, -1)])
    with pytest.raises(A.MetadataError):
        MCX.context_for_batch(_raw("SWAP_GRAVE_DECK_live"), [(0, 35, 0x1_0000_0000)])


def test_negative_malformed_metadata_stream():
    for meta in (b"\x00" * 8, struct.pack("<IBI", 0, 99, 0),
                 struct.pack("<IBI", 0, 38, 4) + struct.pack("<IBI", 0, 38, 4)):
        with pytest.raises(A.MetadataError):
            A.parse_rows(meta)


# --- manifest and phase gates -------------------------------------------------------------------


def test_manifest_records_12_plus_1_sites_and_does_not_close_live():
    for name, row in MANIFEST["live"].items():
        assert row["status"] == "pending", name
    sites = MANIFEST["live-writer"]["MSG_DECK_TOP"]["coverage"]
    assert len(sites["sites"]) == 12
    assert sites["witnessed"] == 3 and sites["unwitnessed"] == 9
    witnessed = {(s["file"], s["line"]) for s in sites["sites"] if s["status"] == "witnessed"}
    assert witnessed == {("processor.cpp", 5075), ("processor.cpp", 5085), ("libcard.cpp", 3358)}
    swap = MANIFEST["live-writer"]["MSG_SWAP_GRAVE_DECK"]["coverage"]
    assert len(swap["sites"]) == 1 and swap["witnessed"] == 1
    assert swap["sites"][0]["file"] == "field.cpp" and swap["sites"][0]["line"] == 1105
    for row in MANIFEST["live-writer"].values():
        assert row["closes_live"] is False


def test_capture_rows_state_what_was_and_was_not_measured():
    for fixture in LIVE:
        row = CAPTURE["rows"][fixture]
        assert row["rows"] == _json(fixture)["rows"]
        assert row["meta_hex"] == _json(fixture)["meta_hex"]
        assert row["buffer_sha256"] == row["raw_sha256"] == _json(fixture)["raw_sha256"]
        arms = row["arms"]
        if arms == "open":
            assert row["provenance"] == "retained-receipt"
        else:
            assert arms["A"]["core_sha256"] == ORACLE_SHA256
            assert arms["B"]["core_sha256"] == arms["C"]["core_sha256"] == METADATA_SHA256
            assert row["raw_equal"] is True and row["second_drain"] == "0/0"
            assert row["process_size"] == len(_raw(fixture))
        spec = _json(fixture)["core"]
        assert spec["oracle"]["sha256"] == ORACLE_SHA256
        assert spec["metadata"]["sha256"] == METADATA_SHA256
        assert spec["edopro"]["sha256"] == EDOPRO_SHA256


def test_board_checkpoints_prove_the_row_semantics():
    clear = CAPTURE["rows"]["DECK_TOP_live_clear"]["checkpoint"]
    # MyCard's deck top is list_main.back(), the last direct-query row.
    assert clear["deck_0_top"][0]["position"] == 1
    assert clear["deck_1_top"][0]["position"] == 8
    high = CAPTURE["rows"]["DECK_TOP_live_high"]["checkpoint"]
    assert high["deck_0_top"][0]["position"] == 4
    extra = CAPTURE["rows"]["SWAP_GRAVE_DECK_live"]["checkpoint"]["extra_0"]
    face_down = [c for c in extra if c["code"] == 84013237 and c["position"] & 0x8]
    pendulum = [c for c in extra if c["code"] == 16178681 and not c["position"] & 0x8]
    assert len(face_down) == 2 and len(pendulum) == 1
    # The row is the pre-insert face-down count (1), not the post-swap count (2).
    assert CAPTURE["rows"]["SWAP_GRAVE_DECK_live"]["rows"][0][2] == 1 != len(face_down)
