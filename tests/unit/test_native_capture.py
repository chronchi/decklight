"""Native EDOPro two-seat capture: the receipt and its negatives (ADR 0013 §4.3.1).

The fixture in `tests/fixtures/backend/native/edopro/` is the real traffic two scripted seats
received from the pinned local Multirole server (the server behind EDOPro's public lobbies) in one
synthetic duel: `seat0.stream.jsonl.gz` and `seat1.stream.jsonl.gz`, keyed by the engine seat that
`MSG_START` names, in arrival order.

These tests do three things:

  * run the receipt on the frozen bytes: the same draw is delivered to both seats, the owner's copy
    names the card and the other seat's copy carries zero in exactly those 4-byte fields, and the
    owner's private hand refresh carries `QUERY_CODE` where the other seat's does not;
  * require every fixture negative to fail with its specified reason (a negative that cannot fail
    is a failure of the fixture, not a pass);
  * prove the interpreter is independent: `native_capture_parse` imports no `decklight` module, and
    the receipt still passes when `decklight.edopro.filter.filtered_message`/`refresh_packet` are
    replaced by functions that raise.

No server, no build, no network: the fixture is the input.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/backend/native/edopro"
PARSE = ROOT / "scripts/eval/audit/native_capture_parse.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


NC = _load("native_capture_parse_under_test", PARSE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def fixture():
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    expected = json.loads((FIXTURE / "expected.json").read_text())
    seats = {s: NC.load_stream(FIXTURE / f"seat{s}.stream.jsonl.gz") for s in (0, 1)}
    roles = {s: manifest["seats"][s]["role"] for s in (0, 1)}
    return manifest, expected, seats, roles


def test_fixture_streams_match_the_manifest_pins(fixture):
    manifest, _expected, _seats, _roles = fixture
    for s in (0, 1):
        path = FIXTURE / f"seat{s}.stream.jsonl.gz"
        assert manifest["streams"][f"seat{s}"]["sha256"] == sha256(path)
    # the fixture must name the artifacts it was produced from, with real hashes
    pins = manifest["pins"]
    assert len(pins["server"]["binary_sha256"]) == 64
    assert pins["core"]["loaded_by_server"]["sha256"] == pins["core"]["built"]["sha256"]
    assert pins["parse_module"]["imports_decklight"] is False


def test_receipt_holds_and_counts_are_the_measured_ones(fixture):
    manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    for key in ("draw_pairs", "identity_pairs", "identity_directions", "code_fields_checked"):
        assert receipt["counts"][key] == manifest["counts"][key]
    assert receipt["counts"]["draw_pairs"] >= expected["identity_pairs_min"]
    assert receipt["counts"]["identity_directions"] == [0, 1]
    assert receipt["counts"]["code_fields_checked"] > 0
    assert receipt["room"]["same"] is True


def test_seat_role_evidence(fixture):
    _manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    by_role = {s["role"]: s for s in receipt["seats"]}
    assert sorted(by_role) == ["create", "join"]
    assert sorted(s["engine_seat"] for s in receipt["seats"]) == [0, 1]
    assert sorted(s["room_seat"] for s in receipt["seats"]) == [0, 1]
    assert by_role["create"]["host_bit"] is True and by_role["join"]["host_bit"] is False
    # both connections really played the duel, and each submitted the deck MSG_START reports
    for s in receipt["seats"]:
        assert s["game_msgs"] > 0
        start = s["start"]
        own = (start["deck0"], start["extra0"]) if s["engine_seat"] == 0 else (start["deck1"], start["extra1"])
        assert s["submitted"]["main_plus_extra"] == own[0] + own[1]
    # the team swap is recorded, not glossed over: the engine seat and the room seat differ here
    assert all(s["team_swapped"] == (s["engine_seat"] != s["room_seat"]) for s in receipt["seats"])


def test_private_owner_versus_other_seat_identity(fixture):
    _manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    seen_players = set()
    for d in receipt["draws"]:
        seen_players.add(d["player"])
        assert d["owner_seat"] == d["player"]
        assert all(c != 0 for c in d["owner_codes"]), "the owner's copy must name the drawn cards"
        assert d["other_codes_all_zero"] is True
        allowed = set()
        for k in range(d["count"]):
            allowed.update(range(6 + 8 * k, 6 + 8 * k + 4))
        assert set(d["differing_offsets"]) <= allowed, "the two copies differ outside the code fields"
        assert d["differing_offsets"], "the copies are identical: the draw carries no identity"
        assert d["owner_refresh"]["present"] and d["other_refresh"]["present"]
        assert "code" in d["owner_refresh"]["fields_per_card"][-1]
        assert d["other_refresh"]["has_query_code"] is False
        assert all("code" not in fields for fields in d["other_refresh"]["fields_per_card"])
        # the public position survives the strip: the row is hidden, not missing
        assert all("position" in fields for fields in d["other_refresh"]["fields_per_card"])
    assert seen_players == {0, 1}, "the control needs both directions (each seat as owner)"


def test_drawn_identity_belongs_to_the_owners_own_submission(fixture):
    _manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    submissions = {}
    for stream in seats.values():
        deck = next(f for f in stream.outbound() if f.proto == NC.CTOS_UPDATE_DECK)
        main, side = NC.parse_update_deck_codes(deck.payload)
        submissions[stream.header["role"]] = main + side
    role_of = {s["engine_seat"]: s["role"] for s in receipt["seats"]}
    for d in receipt["draws"]:
        own = submissions[role_of[d["owner_seat"]]]
        for code in d["owner_codes"]:
            assert code in own, f"seat {d['owner_seat']} drew a card it never submitted"
        assert any(code in own for code in d["owner_codes"])


def test_extra_deck_identity_is_own_only(fixture):
    """Second identity class: the seat's own extra deck, and nothing of the other seat's."""
    _manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    for key in ("0", "1"):
        e = receipt["extras"][key]
        assert e["own_extra_received"] is True
        assert e["own_extra_cards"] > 0
        assert e["matches_submitted_extra"] is True
        assert e["other_seat_extra_identities_in_this_stream"] == 0


def test_every_fixture_negative_fails_with_its_specified_reason(fixture):
    manifest, expected, seats, roles = fixture
    measured = NC.negative_checks(seats, roles, expected)
    recorded = {n["name"]: n for n in manifest["negatives"]}
    assert {n["name"] for n in measured} == set(recorded)
    for n in measured:
        assert n["effective"], f"negative {n['name']} did not fail: expected {n['expected']}, got {n['got']}"
        assert n["got"] == n["expected"]
        assert recorded[n["name"]]["expected"] == n["expected"]
    assert len(measured) >= 8


def test_malformed_bytes_are_refused():
    payload = bytes([NC.MSG_DRAW, 0, 5, 0, 0, 0]) + b"\x01\x00\x00\x00\x0a\x00\x00\x00"
    with pytest.raises(NC.ParseError) as bad_count:
        NC.parse_draw(payload)  # count 5, one card
    assert bad_count.value.reason == "malformed_message"
    with pytest.raises(NC.ParseError) as bad_frame:
        NC.split_frames(b"\x10\x00\x01\x02")  # declares 16 bytes, holds 2
    assert bad_frame.value.reason == "malformed_frame"
    with pytest.raises(NC.ParseError) as bad_start:
        NC.parse_start(b"\x04\x00")
    assert bad_start.value.reason == "malformed_message"
    # a location query without QUERY_END must not be read as cards
    blob = bytes([NC.MSG_UPDATE_DATA, 0, NC.LOCATION_HAND]) + (8).to_bytes(4, "little") + \
        (8).to_bytes(2, "little") + NC.QUERY_CODE.to_bytes(4, "little") + (123).to_bytes(4, "little")
    with pytest.raises(NC.ParseError) as unterminated:
        NC.parse_update_data(blob)
    assert unterminated.value.reason == "malformed_message"


def test_decoder_imports_nothing_from_decklight():
    """Structural independence: a fresh interpreter that imports the decoder imports no decklight."""
    code = (
        "import sys; sys.path.insert(0, 'scripts/eval/audit');"
        "import native_capture_parse;"
        "bad = sorted(m for m in sys.modules if m == 'decklight' or m.startswith('decklight.'));"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == "", f"the decoder pulled in {out.stdout.strip()}"
    assert "decklight" not in [line for line in PARSE.read_text().splitlines()
                               if line.strip().startswith(("import ", "from "))]


def test_receipt_passes_with_the_python_filter_disabled(fixture, monkeypatch):
    """The receipt must not call the code it judges: make `filtered_message` raise and re-run it."""
    import decklight.edopro.filter as F

    def boom(*_a, **_k):
        raise AssertionError("the Python filter was used as the authority")

    monkeypatch.setattr(F, "filtered_message", boom)
    monkeypatch.setattr(F, "refresh_packet", boom)
    _manifest, expected, seats, roles = fixture
    receipt = NC.check_capture(seats, roles, expected)
    assert receipt["counts"]["draw_pairs"] >= 2


def test_flags_declare_what_this_receipt_does_not_claim(fixture):
    manifest, _expected, _seats, _roles = fixture
    flags = manifest["flags"]
    assert flags["native_server_packets"] is True
    assert flags["python_filter_used_as_authority"] is False
    assert flags["native_client_decoder"] is False
    assert flags["real_replay_compared"] is False
    assert "absent" in flags["untreated_continuation"]
    assert "absent" in flags["full_fixture_matrix"]
    assert "blocked" in flags["mycard_backend"]
    assert flags["synthetic"] and flags["train_only"] and flags["no_eval"]
    # the server-sent .yrpX is the same file to both seats: a core stream, not a seat view
    assert manifest["replays"]["identical_across_seats"] is True
    assert manifest["replays"]["server_sent_replay_per_seat"] is True
