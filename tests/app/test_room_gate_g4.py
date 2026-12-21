"""The G4 gate's journal/packet-log helpers on a synthetic journal (plan §13 G4, §8.1, §8.3).

No server, no Multirole, no network: every case builds the bytes the app's journal and the peer's packet log would
carry and checks the assertion helpers the gate reports its arms with.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.app import room_gate as G


def pack_deck(main: list[int], extra: list[int], side: list[int]) -> bytes:
    codes = main + extra + side
    return struct.pack("<II", len(main) + len(extra), len(side)) + struct.pack(f"<{len(codes)}I", *codes)


def hexs(payload: bytes) -> str:
    return payload.hex()


HEAD = {
    "v": 1,
    "session": "20261211-101500-guest-0001",
    "kind": "edopro",
    "role": "guest",
    "server": "127.0.0.1:7911",
    "name": "Kai",
    "decks": [{"v": 0, "main": [100, 101, 102, 103], "extra": [900], "side": [700], "name": ""}],
    "started_at": "2026-12-11T10:15:00Z",
}

JOIN = pack_deck([100, 101, 102, 103], [900], [700])
SWAP = pack_deck([100, 101, 102, 700], [900], [103])
PASSWORD = "g4pw-abc123"


def journal_lines() -> list[bytes]:
    join = {"t": 1.0, "dir": "out", "proto": G.CTOS_JOIN_GAME, "hex": hexs(bytes(52)), "redacted": ["password"]}
    join_ack = {"t": 1.1, "dir": "in", "proto": G.STOC_JOIN_GAME, "hex": hexs(b"\x00" * 68)}
    join_deck = {"t": 1.2, "dir": "out", "proto": G.CTOS_UPDATE_DECK, "hex": hexs(JOIN)}
    start1 = {"t": 2.0, "dir": "in", "proto": G.STOC_GAME_MSG, "hex": hexs(bytes([G.MSG_START, 0, 0, 0, 0, 0]))}
    win1 = {"t": 30.0, "dir": "in", "proto": G.STOC_GAME_MSG, "hex": hexs(bytes([G.MSG_WIN, 0, 1]))}
    side = {"t": 30.1, "dir": "in", "proto": G.STOC_CHANGE_SIDE, "hex": ""}
    swap_deck = {"t": 31.0, "dir": "out", "proto": G.CTOS_UPDATE_DECK, "hex": hexs(SWAP)}
    deck_event = {"t": 31.0, "ev": "deck", "v": 1, "main": [100, 101, 102, 700], "extra": [900], "side": [103]}
    side_ack = {"t": 31.1, "dir": "in", "proto": G.STOC_DUEL_START, "hex": ""}
    start2 = {"t": 32.0, "dir": "in", "proto": G.STOC_GAME_MSG, "hex": hexs(bytes([G.MSG_START, 1, 0, 0, 0, 0]))}
    return [json.dumps(v, separators=(",", ":")).encode() for v in
            [HEAD, join, join_ack, join_deck, start1, win1, side, swap_deck, deck_event, side_ack, start2]]


def journal_bytes(lines: list[bytes]) -> bytes:
    return gzip.compress(b"\n".join(lines) + b"\n", mtime=0)


def test_lflist_hash_is_edopros():
    # The two vectors from decklight-rooms' own tests, and the local Multirole's banlist file (no entries: the seed).
    assert G.lflist_hash("!four\n10000000 4\n") == 665_888_584
    assert G.lflist_hash("!x\n10000000 -26\n") == 651_018_504
    assert G.lflist_hash("#[No limit]\n!No limit\n") == G.LFLIST_SEED
    assert G.lflist_hash("# only comments\n") == 0
    # Multirole's parser does not register a list whose hash is still the seed: an empty list is "no banlist".
    assert G.multirole_lflist_hash("#[No limit]\n!No limit\n") == 0
    assert G.multirole_lflist_hash("!x\n100 3\n") == G.lflist_hash("!x\n100 3\n") != 0


def test_banlist_refusal_requires_the_real_join_and_no_deck_upload():
    name = "2026.10 TCG"
    known_hash = 390_338_427
    error = {
        "msg": "online.why.banlist_illegal",
        "args": {"list": name, "code": "60682203"},
        "text": f"Your deck is illegal on {name}: card 60682203 breaks the list.",
    }
    head, join, _, upload, *_ = journal_lines()
    accepted = struct.pack("<I", known_hash) + bytes(64)
    ack = json.dumps({"dir": "in", "proto": G.STOC_JOIN_GAME, "hex": accepted.hex()}).encode()
    lines = [head, join, ack]
    refusal = G.decode_journal(journal_bytes(lines))
    assert G.banlist_refusal_problems(error, refusal, name, known_hash) == []
    assert G.banlist_refusal_problems(error, None, name, known_hash)
    assert G.banlist_refusal_problems(error, refusal, name, 0)
    assert G.banlist_refusal_problems(dict(error, msg="other"), refusal, name, known_hash)
    incomplete = G.decode_journal(journal_bytes(lines)[:-8])
    assert G.banlist_refusal_problems(error, incomplete, name, known_hash)
    bad = G.decode_journal(journal_bytes([*lines, upload]))
    assert G.banlist_refusal_problems(error, bad, name, known_hash) == ["the app sent CTOS_UPDATE_DECK"]


def test_a_complete_journal_decodes_and_finds_the_duels():
    j = G.decode_journal(journal_bytes(journal_lines()))
    assert not j.abrupt and not j.torn
    assert j.head["v"] == 1
    assert len(j.lines) == 10
    assert len(G.duel_starts(j)) == 2
    assert len(G.journal_frames(j, "in", G.STOC_CHANGE_SIDE)) == 1
    assert len(G.journal_decks(j)) == 1


def test_a_kill_keeps_every_flushed_line_and_drops_the_torn_tail():
    lines = journal_lines()
    full = journal_bytes(lines)
    before = G.decode_journal(full)
    # A SIGKILL: the footer is gone and the last line was cut mid-write.
    torn_line = b'{"t":33.0,"dir":"in","pro'
    cut = gzip.compress(b"\n".join(lines) + b"\n" + torn_line, mtime=0)[:-8]
    after = G.decode_journal(cut)
    assert after.abrupt, "a member without its footer reads as abruptly ended"
    assert after.torn == torn_line, "the torn line is not counted as a logged line"
    assert after.lines == before.lines, "every flushed line is still decodable"
    assert G.kill_tail_problems(before, after) == []


def test_the_tail_check_catches_a_lost_line_and_a_clean_footer():
    lines = journal_lines()
    before = G.decode_journal(journal_bytes(lines))
    lost = G.decode_journal(gzip.compress(b"\n".join(lines[:-1]) + b"\n", mtime=0)[:-8])
    assert G.kill_tail_problems(before, lost), "a lost line is a failure"
    clean = G.decode_journal(journal_bytes(lines))
    assert G.kill_tail_problems(before, clean), "a footer after SIGKILL means the writer finished"


def test_the_side_deck_checks_guest_acceptance_and_the_peers_own_uploads():
    j = G.decode_journal(journal_bytes(journal_lines()))
    sends = G.journal_deck_sends(j)
    assert len(sends) == 1
    assert sends[0]["main_extra"] == [100, 101, 102, 700, 900]
    assert sends[0]["side"] == [103]

    swap = {"main": [100, 101, 102, 700], "extra": [900], "side": [103]}
    assert G.payload_problems(sends[0], swap, "journal") == []
    wrong = {"main": [100, 101, 102, 999], "extra": [900], "side": [103]}
    assert G.payload_problems(sends[0], wrong, "journal")
    original = {"main": [100, 101, 102, 103], "extra": [900], "side": [700]}
    assert G.payload_problems(sends[0], original, "journal"), "the combined card multiset alone misses the swap"
    assert G.side_ack_problems(j) == []
    without_ack = G.decode_journal(journal_bytes(journal_lines()[:-2] + journal_lines()[-1:]))
    assert G.side_ack_problems(without_ack)

    log = [
        {"dir": "s", "p": G.CTOS_UPDATE_DECK, "x": hexs(JOIN)},
        {"dir": "r", "p": G.STOC_CHANGE_SIDE, "x": ""},
        {"dir": "s", "p": G.CTOS_UPDATE_DECK, "x": hexs(JOIN)},
        {"dir": "r", "p": G.STOC_DUEL_START, "x": ""},
        # A receive with the same numeric ID is STOC_ERROR_MSG.
        {"dir": "r", "p": G.CTOS_UPDATE_DECK, "x": hexs(SWAP)},
    ]
    peer = G.peer_deck_sends(log)
    assert len(peer) == 2 and peer[0] == peer[1]
    assert G.payload_problems(peer[1], original, "peer") == []


def test_the_gap_count_and_rematch_check():
    j = G.decode_journal(journal_bytes(journal_lines()))
    assert G.change_side_problems(j, 1) == []
    assert G.change_side_problems(j, 2), "two duels need one CHANGE_SIDE, not two"
    assert G.rematch_problems(j) == []
    rematch = {"t": 33.0, "dir": "in", "proto": G.STOC_REMATCH, "hex": ""}
    j2 = G.decode_journal(journal_bytes(journal_lines() + [json.dumps(rematch).encode()]))
    assert G.rematch_problems(j2)


def test_the_password_is_absent_and_the_join_says_redacted():
    j = G.decode_journal(journal_bytes(journal_lines()))
    assert G.password_problems(j, PASSWORD) == []
    leaked = json.loads(journal_lines()[1])
    leaked.pop("redacted")
    leaked["hex"] = PASSWORD.encode("utf-16-le").hex() + "00" * 12
    j2 = G.decode_journal(journal_bytes([journal_lines()[0], json.dumps(leaked).encode(), *journal_lines()[2:]]))
    problems = G.password_problems(j2, PASSWORD)
    assert any("UTF-16" in p for p in problems), problems
    assert any("redacted" in p for p in problems), problems


def test_the_derived_deck_is_the_swap_and_the_duel2_head_deck_is_version_0():
    j = G.decode_journal(journal_bytes(journal_lines()))
    starts = G.duel_starts(j)
    v1 = G.deck_in_force(j, starts[1])
    assert v1["v"] == 1 and v1["side"] == [103] and 700 in v1["main"]
    head = G.deck_in_force(j, starts[0])
    assert head["v"] == 0 and head["side"] == [700]


def test_the_app_deck_gets_a_legal_swap():
    ydk = "#main\n100\n100\n101\n#extra\n900\n"
    text, side_card, removed = G.with_side_deck(ydk)
    assert G.ydk_sections(text)["side"] == [side_card]
    original = {"main": [100, 100, 101], "extra": [900], "side": [side_card]}
    swapped = G.swapped_deck(original, side_card, removed)
    assert len(swapped["main"]) == 3 and swapped["side"] == [removed]
    assert sorted(swapped["main"] + swapped["side"]) == sorted(original["main"] + original["side"])


def test_incomplete_record_checks_reason_and_last_turn():
    incomplete = {
        "kind": "seat",
        "source": "stream",
        "id": "0190f0f0-0000-7000-8000-000000000000",
        "journal": {"file": "x.journal.jsonl.gz", "duel": 0},
        "table": [{"turn": 1}],
        "result": {"winner": None, "turns": 3},
        "end": {"kind": "incomplete", "winner": None, "lp": [8000, 7200], "turn": 3, "reason": "ended abruptly"},
        "incomplete": {"reason": "ended abruptly", "last_turn": 3, "last_event": "frame 0x1"},
    }
    assert G.record_problems(incomplete, incomplete=True) == []
    broken = json.loads(json.dumps(incomplete))
    broken["incomplete"]["last_turn"] = 1
    assert G.record_problems(broken, incomplete=True)

    complete = json.loads(json.dumps(incomplete))
    complete["result"] = {"winner": 1, "turns": 9}
    complete["end"] = {"kind": "win_msg", "winner": 1, "lp": [0, 1200], "turn": 9}
    complete.pop("incomplete")
    assert G.record_problems(complete, incomplete=False) == []
    complete["end"]["winner"] = 0
    assert G.record_problems(complete, incomplete=False)


def test_record_reads_gunzip_the_match_file(tmp_path: Path):
    rec = {"kind": "seat", "source": "stream", "id": "x", "journal": {"duel": 0}, "table": [1]}
    path = tmp_path / "r.match.json.gz"
    path.write_bytes(gzip.compress(json.dumps(rec).encode(), mtime=0))
    assert G.read_record(path)["id"] == "x"


def test_main_app_errors_report_accepts_expected_errors_and_fails_on_unexpected():
    report = G.Report()
    report.app_errors(["it is not your turn to choose", "side refused"], "side refused")
    report.app_errors(["socket closed"], "side refused")
    assert [r["ok"] for r in report.rows] == [True, False]
    assert "socket closed" in report.rows[1]["why"]


def test_match_end_reads_finished_duels_from_the_room_frame():
    j = G.decode_journal(journal_bytes(journal_lines()))
    score = {"needed": 2, "you": 2, "opponent": 0, "duel": 2, "duels": 2, "phase": "match_over"}
    info = {"ended": {"state": "ended", "match": score}, "duels": 2, "siding_steps": 1, "early_result_frames": []}
    assert G.match_end_problems(j, info) == []
    score.update(you=0, duels=0)
    assert len(G.match_end_problems(j, info)) == 2


def test_live_disconnect_fails_the_gate_even_when_the_app_reports_it():
    lines = journal_lines()
    assert G.live_disconnect_problems(G.decode_journal(journal_bytes(lines)), None) == []
    game_msg = {"dir": "in", "proto": G.STOC_GAME_MSG, "hex": "050104"}
    lines.append(json.dumps(game_msg).encode())
    journal = G.decode_journal(journal_bytes(lines))
    report = G.Report(gate="G4b")
    report.check("opponent-disconnect", G.live_disconnect_problems(journal, {"winner": "you", "reason": "disconnect"}))
    assert report.failed()
    assert report.rows[0]["why"] == "the opponent disconnected (MSG_WIN reason 4, winning seat 1)"
    assert "the app did not report the disconnect" in G.live_disconnect_problems(journal, {"reason": "win"})[-1]


def test_peer_wins_are_counted_using_each_duels_seat():
    games = [{"seat": 1, "winner": 1}, {"seat": 0, "winner": 2}, {"seat": 0, "winner": 0}]
    assert G.peer_game_score(games) == (2, 1, [])
    assert G.peer_game_score([{"winner": 0}])[2]


class RecordedPage:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.sent = []

    async def recv(self, timeout):
        return next(self.frames)

    async def send(self, msg):
        self.sent.append(msg)


def state(duel, turn, you=None, prompt=None):
    return {"t": "state", "match": {"duel": duel, "phase": "duel"},
            "view": {"turn": turn, "you": you}, "prompt": prompt}


def test_duel_two_samples_the_opening_after_the_extra_deck_query():
    page = RecordedPage([
        state(2, 0, {"deck": 40, "hand": [], "extra_count": 0}),
        state(2, 1, {"deck": 35, "hand": [0] * 5, "extra_count": 15}),
        state(2, 2, {"deck": 34, "hand": [0] * 5, "extra_count": 14}),
        {"t": "room", "state": "ended"},
    ])
    info = asyncio.run(G.drive_match(page, SimpleNamespace(seed=0)))
    assert info["duel2_deck_counts"] == {"deck": 35, "hand": 5, "extra": 15}


def test_mid_duel_kill_waits_for_a_completed_branching_choice():
    page = RecordedPage([
        state(1, 2),
        state(1, 2, prompt={"id": 1, "options": [{}]}),
        state(1, 3, prompt={"id": 2, "options": [{}, {}]}),
        state(1, 3, prompt={"id": 3, "options": [{}, {}]}),
        state(1, 4, prompt={"id": 4, "options": [{}, {}]}),
    ])
    info = asyncio.run(G.drive_match(page, SimpleNamespace(seed=0), stop_at_turn=2))
    assert info["stopped_at_turn"]["turn"] == 4
    assert [msg["prompt"] for msg in page.sent] == [1, 2, 3]


def test_rebuild_can_find_the_main_journal_after_a_main_exception(tmp_path, monkeypatch):
    async def main(_args, run, _report, summary):
        journal = run / "main.journal.jsonl.gz"
        journal.write_bytes(journal_bytes(journal_lines()))
        summary.update(journal=str(journal), duels=2)
        raise RuntimeError("failed main")

    async def rebuild(_args, _run, summary, _report):
        path = Path(summary["journal"])
        assert len(G.duel_starts(G.read_journal(path))) == summary["duels"] == 2
        return {"journal": path.name}

    async def other_arm(*_args):
        return {}

    monkeypatch.setattr(G, "arm_main", main)
    monkeypatch.setattr(G, "arm_rebuild", rebuild)
    monkeypatch.setattr(G, "arm_version", other_arm)
    monkeypatch.setattr(G, "arm_kill", other_arm)
    monkeypatch.setattr(G, "arm_banlists", other_arm)
    args = SimpleNamespace(out=tmp_path, pair="a:b", seed=0, vs="multirole", best_of=3, lflist=0)
    summary, report = asyncio.run(G.gate_multirole_bo3(args))
    assert summary["rebuild"] == {"journal": "main.journal.jsonl.gz"}
    assert report.failed() and summary["main"]["error"] == "failed main"


def test_live_marker_search_does_not_select_foreign_rooms():
    marker = "dl-g4b-1234"
    foreign = {"id": 7, "notes": marker + "5"}
    owned = {"id": 8, "notes": marker}
    page = RecordedPage([])

    async def wait(predicate, *_args):
        other_server = {"type": "online_rooms", "server": "elsewhere", "rooms": [owned]}
        assert not predicate(other_server)
        return {"type": "online_rooms", "server": "casual", "rooms": [foreign, owned]}

    page.wait = wait
    _, room = asyncio.run(G.find_marker_room(page, "casual", marker, 1))
    assert room == owned
    assert G.raw_room({"rooms": [{"roomid": 7, "roomnotes": foreign["notes"]}]}, marker) is None


def test_live_leaves_and_checks_cleanup_after_match_exception(tmp_path, monkeypatch, capsys):
    import websockets

    config = G.live_server(G.LIVE_SERVER)
    calls = []
    secret = PASSWORD
    peer_args = {}

    class Peer:
        def poll(self):
            return None

        def kill(self):
            calls.append("peer-kill")

        def wait(self, timeout):
            calls.append("peer-wait")

    class Socket:
        def __init__(self):
            self.frames = asyncio.Queue()
            self.frames.put_nowait({"t": "lobby"})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            pass

        async def send(self, message):
            msg = json.loads(message)
            calls.append(msg["t"])
            if msg["t"] == "online_servers":
                self.frames.put_nowait({"type": "online_servers", "servers": [config]})
            elif msg["t"] == "online_rooms":
                self.frames.put_nowait({
                    "type": "online_rooms", "server": config["id"], "rooms": [
                        {"id": 7, "notes": "foreign room"},
                        {"id": 8, "notes": peer_args["marker"], "best_of": 3, "needpass": True,
                         "players": ["Ren"], "state": "waiting",
                         "banlist": {"known": True, "name": G.LIVE_LIST_NAME}},
                    ],
                })
            elif msg["t"] == "room_join":
                assert msg["address"] == "eu.projectignis.org:7912#8"
                assert msg["password"] == secret
                self.frames.put_nowait({"t": "room", "state": "waiting", "seats": ["Ren", "Kai"]})
            elif msg["t"] == "room_leave":
                self.frames.put_nowait({"t": "lobby"})

        async def recv(self):
            return json.dumps(await self.frames.get())

    async def preflight(*_args):
        calls.append("preflight")
        return True

    def start_app(_bin, out_dir, _tag):
        out_dir.mkdir()
        return object(), 42, "token"

    def spawn_peer(argv, **_kwargs):
        calls.append("peer-create")
        assert argv[argv.index("--password") + 1] == secret
        assert argv[argv.index("--rule") + 1] == str(G.LIVE_RULE)
        peer_args["marker"] = argv[argv.index("--room-notes") + 1]
        return Peer()

    def raw(_url):
        calls.append("raw-list")
        foreign = {"roomid": 7, "roomnotes": "foreign room"}
        if "peer-wait" in calls:
            return {"rooms": [foreign]}
        owned = {"roomid": 8, "roomnotes": peer_args["marker"], "banlist_hash": G.LIVE_LIST_HASH,
                 "rule": G.LIVE_RULE, "no_check": False}
        return {"rooms": [foreign, owned]}

    async def drive(_page, _args, **kwargs):
        assert kwargs["illegal"] is None
        assert kwargs["swap"] == (38517737, 10045474)
        raise RuntimeError(f"forced error {secret} {secret.encode('utf-16-le').hex()}")

    monkeypatch.setattr(websockets, "connect", lambda *_args, **_kwargs: Socket())
    monkeypatch.setattr(G, "preflight_live_decks", preflight)
    monkeypatch.setattr(G, "start_server", start_app)
    monkeypatch.setattr(G, "_stop", lambda _: calls.append("app-stop"))
    monkeypatch.setattr(G.subprocess, "Popen", spawn_peer)
    monkeypatch.setattr(G, "raw_listing", raw)
    monkeypatch.setattr(G, "drive_match", drive)
    monkeypatch.setattr(G.secrets, "token_hex", lambda _: secret)
    out = tmp_path / "gate"
    args = SimpleNamespace(out=out, vs="live", pair=G.LIVE_PAIR, server=G.LIVE_SERVER, best_of=3, seed=0,
                           rust_bin=Path("decklight-serve"), lflist=G.LIVE_LIST_HASH, expect_duels=0,
                           list_timeout=1, match_timeout=1)
    summary, report = asyncio.run(G.gate_live(args))
    assert calls.count("peer-create") == 1 and calls.index("preflight") < calls.index("peer-create")
    assert calls[-5:] == ["room_leave", "peer-kill", "peer-wait", "raw-list", "app-stop"]
    assert report.failed() and not summary["ok"]
    assert any(arm["arm"] == "cleanup" and arm["ok"] for arm in report.rows)
    stdout, stderr = capsys.readouterr()
    frames = gzip.decompress((out / "main/frames.jsonl.gz").read_bytes()).decode()
    assert "foreign room" not in frames
    for output in (stdout, stderr, frames, (out / "summary.json").read_text()):
        assert secret not in output
        assert secret.encode().hex() not in output
        assert secret.encode("utf-16-le").hex() not in output


@pytest.mark.parametrize("listing, why", [
    (None, "could not verify removal"),
    ({"rooms": [{"roomid": 99, "roomnotes": "dl-g4b-123"}]}, "room is still listed, room id=99"),
])
def test_live_cleanup_requires_successful_fetch_without_marker(listing, why, monkeypatch, capsys):
    async def skip_wait(_seconds):
        pass

    monkeypatch.setattr(G.asyncio, "sleep", skip_wait)
    times = iter((0, 10))
    monkeypatch.setattr(G, "time", SimpleNamespace(monotonic=lambda: next(times)))
    monkeypatch.setattr(G, "raw_listing", lambda _: listing)
    report = G.Report(gate="G4b")
    asyncio.run(G.check_live_cleanup(G.live_server(G.LIVE_SERVER), "dl-g4b-123", 8, report))
    assert report.failed()
    assert why in capsys.readouterr().err
