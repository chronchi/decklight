"""G5 helpers on fixtures (plan §13 G5, U2, U5): JSON type sets, the joinable count, the privacy filter, exit rules.

No server, no network: the fixtures are the shapes `/api/getrooms` and the app's `online_rooms` row carry.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.app import online_g5 as G

ROOMS = [
    {
        "roomid": 7,
        "roomname": "Host Room",
        "roomnotes": "note one",
        "istart": "waiting",
        "needpass": False,
        "no_check": True,
        "no_shuffle": False,
        "duel_flag": 190464,
        "ratio": 1.5,
        "extra": None,
        "users": [{"pos": 0, "name": "Alice"}, {"pos": 1, "name": "Bob"}],
    },
    {
        "roomid": 8,
        "roomname": "",
        "roomnotes": "",
        "istart": "start",
        "needpass": True,
        "no_check": False,
        "no_shuffle": True,
        "duel_flag": 0,
        "users": [{"pos": 0, "name": "Carol"}],
    },
]

SERVERS = [
    {"id": "edopro-eu-casual", "address": "eu.example.org", "roomaddress": "eu.example.org"},
    {"id": "edopro-asia", "address": "ignis.example.cn", "roomaddress": "ignis.example.cn"},
]


def app_frame() -> dict:
    return {
        "type": "online_rooms",
        "server": "edopro-eu-casual",
        "total": 4,
        "error": None,
        "rooms": [
            {"join": {"kind": "joinable"}, "state": "waiting"},
            {"join": {"kind": "after_join"}, "state": "waiting"},
            {"join": {"kind": "refused"}, "state": "started"},
            {"join": {"kind": "surprise"}, "state": "unknown"},
        ],
    }


def server_result(
    *,
    sid: str = "edopro-eu-casual",
    app_error: dict | None = None,
    app_rooms: int = 1,
    direct_rooms: int | None = 1,
    direct_ok: bool = True,
    json_error: str | None = None,
) -> dict:
    return {
        "id": sid,
        "app": {
            "ok": app_error is None,
            "rooms": app_rooms,
            "joinable": 0,
            "latency_ms": 100,
            "error": app_error,
            "error_clear": G.error_is_clear(app_error),
        },
        "direct": {
            "ok": direct_ok,
            "rooms": direct_rooms,
            "json_error": json_error,
            "bytes": 10,
            "latency_ms": 90,
            "tls": {"applicable": False, "verified": None, "error": None},
        },
        "limits": {
            "plan": G.limits_report(100, 10, G.PLAN_LIMITS),
            "source": G.limits_report(100, 10, {"timeout_s": 10, "body_bytes": 3 * 1024 * 1024}),
        },
    }


def test_field_type_sets_name_every_json_type():
    types = G.field_type_sets(ROOMS)
    assert types["roomid"] == ["integer"]
    assert types["roomname"] == ["string"]
    assert types["roomnotes"] == ["string"]
    assert types["istart"] == ["string"]
    assert types["needpass"] == ["boolean"]
    assert types["no_check"] == ["boolean"]
    assert types["no_shuffle"] == ["boolean"]
    assert types["duel_flag"] == ["integer"]
    assert types["ratio"] == ["number"]
    assert types["extra"] == ["null"]
    assert types["users"] == ["array"]
    assert types["users[].pos"] == ["integer"]
    assert types["users[].name"] == ["string"]
    presence = G.field_presence(ROOMS)
    assert presence["roomid"] == [2, 2]
    assert presence["ratio"] == [1, 2]
    assert presence["users[].name"] == [2, 2]


def test_direct_result_parses_rooms_and_an_empty_body():
    body = json.dumps({"rooms": ROOMS}).encode()
    parsed = G.direct_result(200, body, 123, 1, False, None)
    assert parsed["ok"] and parsed["rooms"] == 2 and parsed["bytes"] == len(body)
    assert parsed["field_types"]["roomid"] == ["integer"]
    assert parsed["tls"] == {"applicable": False, "verified": None, "error": None}
    empty = G.direct_result(200, b"", 10, 1, False, None)
    assert empty["ok"] and empty["empty_body"] and empty["rooms"] == 0
    bad = G.direct_result(200, b'{"rooms":', 10, 1, False, None)
    assert not bad["ok"] and bad["json_error"] and bad["rooms"] is None


def test_app_counts_joinable_includes_after_join():
    counts = G.app_counts(app_frame())
    assert counts["rooms"] == 4
    assert counts["joinable"] == 2
    assert counts["joinable_now"] == 1
    assert counts["after_join"] == 1
    assert counts["refused"] == 1
    assert counts["other_join"] == 1
    assert counts["state_types"] == ["started", "unknown", "waiting"]


def test_error_clarity_requires_a_kind_or_a_message():
    assert G.error_is_clear(None)
    assert G.error_is_clear({"msg": "online.err.timeout", "text": "Timed out"})
    assert G.error_is_clear({"msg": "online.err.timeout"})
    assert not G.error_is_clear({})
    assert not G.error_is_clear("boom")
    assert G.app_error(None) is None
    assert G.app_error({"msg": "k", "text": "t", "args": {"a": 1}})["clear"]
    assert not G.app_error({})["clear"]


def test_a_numeric_only_display_name_is_not_treated_as_text_to_redact():
    # It cannot be told apart from a measured count; writing the count is not writing the name.
    assert G.private_values([{"users": [{"name": "12"}]}], []) == set()
    assert G.redact_text('{"bytes": 12}', {"12"}) == '{"bytes": 12}'


def test_short_names_are_redacted_only_as_whole_words():
    # A two-letter name must not rewrite "totals" or a field name; as a standalone token it is still hidden.
    assert G.redact_text('{"totals": 3, "note": "x"}', {"ot"}) == '{"totals": 3, "note": "x"}'
    assert G.redact_text('player ot joined', {"ot"}) == "player [redacted] joined"


def test_privacy_filter_redacts_room_values_and_ips_but_not_field_names():
    private = G.private_values(ROOMS, SERVERS)
    assert {"Host Room", "note one", "Alice", "Bob", "Carol"} <= private
    assert {"eu.example.org", "ignis.example.cn"} <= private
    text = "Alice in Host Room (note one) at 203.0.113.9 and eu.example.org"
    redacted = G.redact_text(text, private)
    for secret in ("Alice", "Host Room", "note one", "203.0.113.9", "eu.example.org"):
        assert secret not in redacted
    assert "[redacted]" in redacted and "[redacted-ip]" in redacted

    payload = {
        "field": "users[].name",
        "values": [{"message": "Bob joined Host Room from 198.51.100.7"}],
        "server": "edopro-eu-casual",
    }
    scrubbed = G.redact_obj(payload, private)
    assert scrubbed["field"] == "users[].name"
    flat = json.dumps(scrubbed)
    for secret in ("Bob", "Host Room", "198.51.100.7"):
        assert secret not in flat


def test_limits_report_uses_both_bounds():
    within = G.limits_report(7999, 2 * 1024 * 1024, G.PLAN_LIMITS)
    assert within["app_latency_ok"] and within["body_ok"] and within["within"]
    slow = G.limits_report(8001, 100, G.PLAN_LIMITS)
    assert not slow["app_latency_ok"] and not slow["within"]
    big = G.limits_report(100, 2 * 1024 * 1024 + 1, G.PLAN_LIMITS)
    assert not big["body_ok"] and not big["within"]


def test_source_limits_are_read_from_the_file(tmp_path):
    path = tmp_path / "online.rs"
    path.write_text(
        "pub const ROOM_LIST_TIMEOUT: Duration = Duration::from_secs(7);\n"
        "pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;\n"
    )
    limits = G.source_limits(path)
    assert limits == {"timeout_s": 7, "body_bytes": 4 * 1024 * 1024, "read_from_source": True}


def test_exit_reasons_flag_unclear_errors_and_empty_lists():
    assert G.exit_reasons([server_result()]) == []
    unclear = server_result(app_error={})
    assert G.exit_reasons([unclear]) == ["edopro-eu-casual: app error without a clear message"]
    empty = server_result(app_rooms=0, direct_rooms=0)
    assert G.empty_without_error(empty)
    assert G.exit_reasons([empty]) == ["edopro-eu-casual: 0 rooms with no error"]
    # A parse error is not "no error", and an app error is not silent.
    assert G.exit_reasons([server_result(direct_rooms=None, json_error="bad")]) == []
    assert G.exit_reasons([server_result(app_error={"msg": "k", "text": "t"}, direct_rooms=0)]) == []
