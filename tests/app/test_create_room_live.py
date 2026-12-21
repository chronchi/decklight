"""The G3 live gate's pure helpers (plan `docs/plans/2026-12-13-create-room.md` rev 2, R10/G3).

No server, no Multirole, no network: redaction of the room password from every dict and string written, the
marker/id match on a fake `/api/getrooms` listing with the stranger guard, the flags, and `--dry-run` connecting
nowhere (sockets and `websockets` are patched to raise).
"""

from __future__ import annotations

import gzip
import json
import socket
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.app import create_room_live as G

SECRET = "s3cret-pass-word"

MARKER = "dl-create-1700000000"
LISTING = {
    "rooms": [
        {"roomid": 41, "roomnotes": MARKER, "needpass": True, "users": [{"pos": 0, "name": "dl-gate"}]},
        {"roomid": 42, "roomnotes": "", "needpass": False, "users": [{"pos": 0, "name": "someone"}]},
    ]
}
OWN_SEATS = {
    "seats": [
        {"name": "dl-gate", "you": True, "ready": False},
        {"name": "dl-guest", "you": False, "ready": True},
    ]
}


# ------------------------------------------------------------------------------------ the password never leaves
def test_redact_masks_password_keys_and_scrubs_strings():
    sent = {
        "t": "room_create",
        "password": SECRET,
        "notes": f"marker with {SECRET} inside",
        "nested": [{"password": SECRET}, {"error": {"text": f"bad {SECRET}"}}],
    }
    out = G.redact(sent, SECRET)
    assert out["password"] == G.MASK
    assert out["nested"][0]["password"] == G.MASK
    assert SECRET not in json.dumps(out)
    assert out["t"] == "room_create" and out["nested"][1]["error"]["text"] == "bad <redacted>"
    assert sent["password"] == SECRET, "the message actually sent is not altered"


def test_redact_keeps_the_lock_boolean_and_other_values():
    assert G.redact({"password": True, "notes": "x", "n": 3}, SECRET) == {"password": True, "notes": "x", "n": 3}
    assert G.redact([SECRET, 1, None], SECRET) == [G.MASK, 1, None]


def test_scrub_is_identity_without_a_secret():
    assert G.scrub("nothing here", "") == "nothing here"
    assert G.scrub(f"a {SECRET} b", SECRET) == f"a {G.MASK} b"


def test_sink_never_writes_the_password(tmp_path):
    sink = G.Sink(tmp_path, SECRET)
    sink({"page": "A", "sent": {"t": "room_create", "password": SECRET, "notes": "kept"}})
    sink({"page": "A", "frame": {"t": "room", "password": True, "error": {"text": f"no {SECRET}"}}})
    sink.close()
    assert sink.path == tmp_path / "frames.jsonl.gz" and sink.n == 2
    with gzip.open(sink.path, "rt") as handle:
        lines = [json.loads(line) for line in handle]
    assert lines[0]["sent"]["password"] == G.MASK
    assert lines[0]["sent"]["notes"] == "kept"
    assert lines[1]["frame"]["password"] is True
    assert SECRET not in sink.path.read_bytes().decode("utf-8", "replace")


# ------------------------------------------------------------------------------- the listing and the stranger guard
def test_marked_room_by_notes_and_by_id():
    assert G.marked_room(LISTING, MARKER)["roomid"] == 41
    assert G.marked_room(LISTING, "no such marker", 42)["roomid"] == 42
    assert G.marked_room(LISTING, "no such marker", 99) is None
    assert G.marked_room(None, MARKER) is None
    assert G.marked_room({"rooms": None}, MARKER) is None


def test_marked_room_tolerates_a_string_id():
    listing = {"rooms": [{"roomid": "41", "roomnotes": "", "needpass": True}]}
    assert G.marked_room(listing, "no such marker", 41) is not None


def test_listing_problems_names_the_lock_and_the_id():
    assert G.listing_problems(LISTING["rooms"][0], 41) == []
    problems = G.listing_problems(LISTING["rooms"][1], 41)
    assert any("needpass" in problem for problem in problems)
    assert any("room id" in problem for problem in problems)
    assert G.listing_problems(None, 41) == ["the room is not listed"]


def test_strangers_sees_seats_and_listing_users():
    assert G.strangers(OWN_SEATS, LISTING["rooms"][0], ("dl-gate", "dl-guest")) == []
    listed = {"users": [{"pos": 0, "name": "dl-gate"}, {"pos": 1, "name": "intruder"}]}
    assert G.strangers(OWN_SEATS, listed, ("dl-gate", "dl-guest")) == ["intruder"]
    seats = {"seats": [{"name": "dl-gate"}, {"name": "someone-else"}]}
    assert G.strangers(seats, None, ("dl-gate", "dl-guest")) == ["someone-else"]
    assert G.strangers(None, {"users": ["dl-gate", "x"]}, ("dl-gate", "dl-guest")) == ["x"]
    assert G.strangers({"seats": [None, {"name": " "}]}, None, ("dl-gate",)) == []


def test_rules_problems_compares_the_g3_fields():
    requested = dict(G.RULES, lflist=390338427)
    acknowledged = {"lflist": 390338427, "mode": "mr5", "pool": "tcg", "best_of": 1, "start_lp": 8000}
    assert G.rules_problems(acknowledged, requested) == []
    problems = G.rules_problems({"lflist": 0, "mode": "mr4", "pool": "both", "best_of": 3}, requested)
    assert len(problems) == 4
    assert any("lflist" in problem for problem in problems)


# -------------------------------------------------------------------------------------- servers, URLs and flags
def test_server_names_match_both_spellings():
    assert G.server_key("EU Central · Casual") == G.server_key("EU Central (Casual)")
    entry = G.server_entry("EU Central · Casual")
    assert entry is not None and entry["id"] == "edopro-eu-casual"
    assert G.server_entry("edopro-eu-casual") == entry
    assert G.server_entry("No Such Server") is None
    assert G.find_server_row([{"id": "edopro-eu-casual", "name": "EU Central (Casual)"}],
                             "EU Central · Casual") is not None
    assert G.find_server_row([], "EU Central · Casual") is None


def test_list_url_uses_the_list_address_of_the_entry():
    entry = G.server_entry("EU Central · Casual")
    assert G.list_url(entry) == "http://eu.projectignis.org:7923/api/getrooms"


def test_entry_problems_names_what_a_room_list_needs():
    assert G.entry_problems(G.server_entry("EU Central · Casual")) == []
    problems = G.entry_problems({"kind": "manual", "roomaddress": "", "roomlistport": 0})
    assert any("edopro" in problem for problem in problems)
    assert any("room-list" in problem for problem in problems)


def test_argument_parsing_defaults_and_flags():
    args = G.parse_args([])
    assert args.server == "EU Central · Casual"
    assert args.deck is None
    assert args.out == G.DEFAULT_OUT
    assert Path(args.rust_bin) == ROOT / "rust/target/release/decklight-serve"
    assert args.dry_run is False
    args = G.parse_args(["--dry-run", "--server", "EU Central (Competitive)", "--deck", "/tmp/x.ydk",
                         "--out", "/tmp/out", "--rust-bin", "/tmp/serve"])
    assert args.dry_run is True
    assert args.server == "EU Central (Competitive)"
    assert args.deck == Path("/tmp/x.ydk")
    assert args.out == Path("/tmp/out")


# ------------------------------------------------------------------------------- the owner journal's password arm
def owner_journal(tmp_path, lines: list[dict], role: str = "owner"):
    head = {
        "v": 1, "session": "20261213-101500-owner-0001", "kind": "edopro", "role": role,
        "backend": {"id": "edopro", "server": "eu.projectignis.org:7912", "as_of": "2026-12-13"},
        "server": "eu.projectignis.org:7912", "gameid": 41, "name": "dl-gate",
        "decks": [{"v": 0, "main": [100], "extra": [], "side": [], "name": "blue-eyes"}],
        "started_at": "2026-12-13T10:15:00Z",
    }
    body = b"\n".join(json.dumps(row).encode() for row in [head, *lines]) + b"\n"
    path = tmp_path / "s.journal.jsonl.gz"
    path.write_bytes(gzip.compress(body))
    return G.read_journal(path)


CREATE = {"t": 1.0, "dir": "out", "proto": 0x11, "hex": "00" * 348, "redacted": ["password"]}
JOIN = {"t": 1.0, "dir": "out", "proto": 0x12, "hex": "00" * 52, "redacted": ["password"]}


def test_owner_journal_passes_with_its_create_packet(tmp_path):
    journal = owner_journal(tmp_path, [CREATE, {"t": 1.1, "dir": "in", "proto": 0x12, "hex": "00" * 68}])
    assert journal.head["role"] == "owner"
    assert G.journal_password_problems(journal, SECRET) == []
    assert G.room_gate.password_problems(journal, SECRET) != [], "the guest arm still wants a JOIN_GAME packet"


def test_owner_journal_with_the_password_inside_fails(tmp_path):
    leak = {"t": 2.0, "ev": "note", "text": f"leaked {SECRET}"}
    journal = owner_journal(tmp_path, [CREATE, leak])
    problems = G.journal_password_problems(journal, SECRET)
    assert any("the password string" in problem for problem in problems)


def test_journal_without_a_redacted_packet_keeps_the_join_findings(tmp_path):
    journal = owner_journal(tmp_path, [{"t": 1.1, "dir": "in", "proto": 0x12, "hex": "00" * 68}])
    problems = G.journal_password_problems(journal, SECRET)
    assert "no CTOS_JOIN_GAME in the journal" in problems


def test_guest_journal_with_its_join_packet_passes(tmp_path):
    journal = owner_journal(tmp_path, [JOIN], role="guest")
    assert G.journal_password_problems(journal, SECRET) == []


# --------------------------------------------------------------------------------------------------- --dry-run
def _boom(*_args, **_kwargs):
    raise AssertionError("--dry-run must start nothing and connect nowhere")


def test_dry_run_connects_nowhere(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(socket, "socket", _boom)
    monkeypatch.setattr(socket, "create_connection", _boom)
    fake = types.ModuleType("websockets")
    fake.connect = _boom
    monkeypatch.setitem(sys.modules, "websockets", fake)
    monkeypatch.setattr(G, "Sink", _boom)  # a run directory is a run, not a plan
    monkeypatch.setattr(G, "run_gate", _boom)
    out = tmp_path / "run"
    assert G.main(["--dry-run", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "dry-run" in printed
    for step, _what in G.PLAN:
        assert step in printed
    assert not out.exists()


def test_dry_run_names_an_unknown_server(capsys):
    assert G.main(["--dry-run", "--server", "Nowhere"]) == 1
    assert "Nowhere" in capsys.readouterr().err


def test_dry_run_reports_a_missing_deck(capsys):
    assert G.main(["--dry-run", "--deck", "/nonexistent/deck.ydk"]) == 1
    assert "deck.ydk" in capsys.readouterr().err
