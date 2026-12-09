"""Unit checks for `scripts/data/mycard/native_server_preflight.py` (pure; no build, no socket, no writes).

The real-file pin test reads the pinned artifacts in `data/cache/mycard/src` and is skipped when the
data cache is not on this machine (`data/` is not in git).
"""

import base64
import importlib.util
import struct
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/data/mycard/native_server_preflight.py"
MC = ROOT / "data/cache/mycard/src"


def _mod():
    spec = importlib.util.spec_from_file_location("native_server_preflight", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _mod()

HEADER = """\
class SingleDuel: public DuelMode {
public:
    void RefreshMzone(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
    void RefreshSzone(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
    void RefreshHand(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
    void RefreshGrave(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
    void RefreshExtra(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
    void RefreshRemoved(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);
private:
    DuelPlayer* cache_recorder{};
    DuelPlayer* replay_recorder{};
    uint32_t pre_seed[2][8]{};
    bool pre_seed_specified[2]{};
    uint16_t time_compensator[2]{};
    uint16_t time_backed[2]{};
    uint32_t last_game_msg{};
    uint8_t turn_player{};
    uint16_t phase{};
    bool deck_reversed{};
};
"""

MAIN = """\
int main(int argc, char** argv) {
#ifdef YGOPRO_SERVER_MODE
    // pre_seed from base64(argv[13]); NetServer::StartServer(port, 0, &port);
#endif
    return 0;
}
"""


def _sources(**overrides):
    base = {
        "sd_server": "// server TU\n",
        "header": HEADER,
        "gframe_main": MAIN,
        "config": "constexpr uint16_t PRO_VERSION = 0x1362;\n",
        "premake": 'defines { "YGOPRO_SERVER_MODE" }\n',
        "gframe_premake": None,
    }
    base.update(overrides)
    return base


GOOD_SHA = P.SERVER_TU_AS_OF


def _codes(findings):
    return [f["code"] for f in findings]


def test_module_self_check():
    P._self_check()


def test_local_pins_on_disk():
    if not MC.is_dir():
        pytest.skip("MyCard data cache not on this machine")
    rows = P.check_pins(ROOT)
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad
    assert len(rows) == len(P.LOCAL_PINS) + len(P.GIT_REVS) + len(P.GIT_OBJECTS)


def test_classifier_accepts_complete_server_tree():
    assert P.classify_server_sources(_sources(), GOOD_SHA) == []


def test_classifier_requires_server_tu_hash():
    findings = P.classify_server_sources(_sources(), "0" * 64)
    assert "sd_server_hash" in _codes(findings)


def test_classifier_names_each_missing_header_member():
    for name in P.SERVER_MEMBERS:
        text = HEADER.replace(name, "removed_" + name)
        findings = P.classify_server_sources(_sources(header=text), GOOD_SHA)
        assert ("header_member", name) in [(f["code"], name) for f in findings if name in f["detail"]], name


def test_classifier_requires_four_argument_refresh():
    text = HEADER.replace(", DuelPlayer* dp = nullptr", "")
    findings = P.classify_server_sources(_sources(header=text), GOOD_SHA)
    assert "header_refresh4" in _codes(findings)
    assert all(name in " ".join(f["detail"] for f in findings) for name in P.REFRESH_NAMES)


def test_classifier_requires_remove_refresh():
    text = HEADER.replace(
        "    void RefreshRemoved(int player, int flag, int use_cache, DuelPlayer* dp = nullptr);\n", ""
    )
    findings = P.classify_server_sources(_sources(header=text), GOOD_SHA)
    assert any("RefreshRemoved" in f["detail"] for f in findings if f["code"] == "header_refresh4")


@pytest.mark.parametrize("version", ["0x1362", "0X1362"])
def test_classifier_accepts_pro_version(version):
    findings = P.classify_server_sources(_sources(config=f"PRO_VERSION = {version};\n"), GOOD_SHA)
    assert findings == []


def test_classifier_rejects_other_pro_version():
    findings = P.classify_server_sources(_sources(config="PRO_VERSION = 0x1354;\n"), GOOD_SHA)
    assert "pro_version" in _codes(findings)


@pytest.mark.parametrize("token", ["YGOPRO_SERVER_MODE", "pre_seed", "base64", "StartServer"])
def test_classifier_requires_main_tokens(token):
    findings = P.classify_server_sources(_sources(gframe_main=MAIN.replace(token, "x")), GOOD_SHA)
    assert "main_token" in _codes(findings)


def test_classifier_requires_server_premake():
    findings = P.classify_server_sources(_sources(premake="project 'YGOPro'\n"), GOOD_SHA)
    assert "premake_server" in _codes(findings)


def test_classifier_reports_missing_tree_files():
    findings = P.classify_server_sources(_sources(sd_server=None, header=None), None)
    assert {"sd_server_missing", "header_missing"} <= set(_codes(findings))


def test_seed_argv_is_eight_little_endian_u32():
    seeds = [1, 2, 3, 4, 5, 6, 7, 8]
    argv = P.seed_argv(seeds)
    assert argv == base64.b64encode(struct.pack("<8I", *seeds)).decode("ascii")
    assert argv == "AQAAAAIAAAADAAAABAAAAAUAAAAGAAAABwAAAAgAAAA="
    assert P.seeds_from_argv(argv) == seeds


def test_seed_argv_rejects_wrong_length():
    with pytest.raises(ValueError):
        P.seed_argv([1, 2, 3])


def test_yrp2_header_seed_offset_is_32():
    seeds = [0xDEADBEEF, 2, 3, 4, 5, 6, 7, 0xFFFFFFFF]
    prefix = struct.pack("<6I", 0x32707279, 0x1362, 0x10, 0, 0, 1785513600) + b"\0" * 8
    assert len(prefix) == 32
    raw = prefix + struct.pack("<8I", *seeds) + b"\1" + b"\0" * 15
    assert P.seeds_from_yrp2_header(raw) == seeds


def test_yrp2_header_rejects_other_id():
    raw = struct.pack("<I", 0x31707279) + b"\0" * 60
    with pytest.raises(ValueError):
        P.seeds_from_yrp2_header(raw)


def test_host_info_layout_and_defaults():
    h = P.hostinfo_bytes()
    assert len(h) == P.HOSTINFO_SIZE == 20
    assert struct.unpack_from("<I", h, 0)[0] == 0  # nolimit lflist (deck_manager.cpp:60)
    assert (h[4], h[5], h[6], h[7], h[8]) == (0, 0, 5, 0, 0)  # rule, mode, duel_rule, no_check, no_shuffle
    assert struct.unpack_from("<i", h, 12)[0] == 8000
    assert (h[16], h[17]) == (5, 1)
    assert struct.unpack_from("<H", h, 18)[0] == 180
    assert h[6] == 5  # duel_rule byte; sd-server.cpp:586 forms opt = 5 << 16 = 0x50000


def test_create_game_is_100_bytes_and_framed():
    wire = P.pack_create_game(name="abc", password="pw")
    assert len(wire) == 3 + 100
    length, proto, payload = P.parse_frame(wire)
    assert length == 1 + 100
    assert proto == P.CTOS_PROTO["CREATE_GAME"]
    assert payload[:4] == b"\0\0\0\0"
    # name/pass are 40-byte UTF-16LE fields at payload offsets 20 and 60.
    assert payload[20:26] == "abc".encode("utf-16-le")
    assert payload[60:64] == "pw".encode("utf-16-le")


def test_join_game_is_48_bytes_and_versioned():
    wire = P.pack_join_game(7, "pw")
    length, proto, payload = P.parse_frame(wire)
    assert (length, proto) == (1 + 48, P.CTOS_PROTO["JOIN_GAME"])
    version = struct.unpack_from("<H", payload, 0)[0]
    gameid = struct.unpack_from("<I", payload, 4)[0]
    assert (version, gameid) == (P.PRO_VERSION, 7)
    assert payload[8:12] == "pw".encode("utf-16-le")


def test_join_game_carries_a_foreign_version_for_the_negative():
    wire = P.pack_join_game(7, version=0x1354)
    assert struct.unpack_from("<H", P.parse_frame(wire)[2], 0)[0] == 0x1354


def test_update_deck_counts_main_plus_extra():
    wire = P.pack_update_deck([111, 222], [999])
    length, proto, payload = P.parse_frame(wire)
    assert proto == P.CTOS_PROTO["UPDATE_DECK"]
    mainc, sidec = struct.unpack_from("<II", payload, 0)
    assert (mainc, sidec) == (3, 0)
    assert struct.unpack_from("<3I", payload, 8) == (111, 222, 999)
    assert length == 1 + len(payload)


def test_frame_rejects_short_and_bad_length():
    with pytest.raises(ValueError):
        P.parse_frame(b"\x01\x00")
    with pytest.raises(ValueError):
        P.parse_frame(struct.pack("<HB", 9, 1) + b"\0" * 3)


def test_server_argv_is_srvpro_order():
    argv = P.server_argv(0, list(range(8)))
    assert len(argv) == 13
    assert argv[0] == "0"
    assert argv[1:5] == ["0", "0", "0", "5"]
    assert argv[5:7] == ["F", "F"]
    assert argv[7:11] == ["8000", "5", "1", "180"]
    assert argv[11] == "0"
    assert P.seeds_from_argv(argv[12]) == list(range(8))
    no_shuffle = P.server_argv(0, list(range(8)), no_shuffle_deck=1, no_check_deck=1)
    assert no_shuffle[5:7] == ["T", "T"]


def test_smoke_plan_order_and_shapes():
    plan = P.smoke_plan(list(range(8)), main=[111] * 40, extra=[])
    assert [s["what"] for s in plan["steps"]] == [
        "PLAYER_INFO",
        "CREATE_GAME",
        "PLAYER_INFO",
        "JOIN_GAME",
        "UPDATE_DECK",
        "UPDATE_DECK",
        "HS_START",
        "HAND_RESULT 1",
        "HAND_RESULT 3",
        "TP_RESULT 1",
    ]
    assert [s["seat"] for s in plan["steps"][:4]] == ["seat0", "seat0", "seat1", "seat1"]
    assert plan["argv"][12] == P.seed_argv(list(range(8)))


def test_ydk_sections():
    text = "#created by test\n#main\n111\n222\n#extra\n999\n!side\n333\n"
    assert P.ydk_codes(text) == {"main": [111, 222], "extra": [999], "side": [333]}
    with pytest.raises(ValueError):
        P.ydk_codes("111\n")


def test_classifier_rejects_the_later_server_snapshot():
    later = P.LOCAL_PINS["data/cache/mycard/src/sd-server.cpp"]  # 2026-09-23 TU (HINT_ZONE to both seats)
    codes = [f["code"] for f in P.classify_server_sources(_sources(), later)]
    assert "sd_server_hash" in codes
