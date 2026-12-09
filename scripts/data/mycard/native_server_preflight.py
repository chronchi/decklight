#!/usr/bin/env python3
"""Preflight for the missing MyCard *native server* dependency (ADR 0013 V2 seat capture).

The deployed MyCard server is the `server` branch of `mycard/ygopro` (its recipe is pinned in
`data/cache/mycard/src/srvpro/Dockerfile.lite`).  It is **not** in the local tree: only the server TU
`sd-server.cpp` was copied next to a `master` checkout, and the local `single_duel.h` is the master
header.  This script does two read-only jobs:

    uv run python -u scripts/data/mycard/native_server_preflight.py pins
    uv run python -u scripts/data/mycard/native_server_preflight.py server --tree <server branch checkout>
    uv run python -u scripts/data/mycard/native_server_preflight.py smoke-plan --seeds 1,2,3,4,5,6,7,8

`pins` verifies every local file/revision this dependency rests on, by sha256/git rev, and prints the
missing pinned selectors.  `server` classifies a candidate tree: it must contain the server TU with
the known hash, the server-mode `single_duel.h` members and 4-argument `Refresh*`, the 12+1 argv
parser, `PRO_VERSION = 0x1362` and a server-mode premake target.  `smoke-plan` emits the exact
13-argument spawn line, the lobby frames and the first two-seat response sequence for a deterministic
byte-reproducible smoke; it writes nothing and starts nothing.

It never builds, never opens a socket, never imports the core, and never writes to disk.

Exit 0: every requested check passed (or the server tree was not requested).
Exit 2: a local pin (file sha256 or git revision) is missing or differs -> the local evidence this
        report quotes is not what is on disk; stop.
Exit 3: the requested server tree is absent/incomplete -> the native capture stays blocked.
Exit 4: a pure self-check failed (seed/lobby/argv shape) -> a bug in this script.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MC = ROOT / "data/cache/mycard/src"

# `ygopro/gframe/network.h:26-33` (HostInfo) and `config.h:29`.
PRO_VERSION = 0x1362
SEED_COUNT = 8
HOSTINFO_FMT = "<IBBBBB3xiBBH"
HOSTINFO_SIZE = 20

# Defaults copied from `srvpro/data/default_config.json:6-20` (hostinfo block). `duel_rule=5`
# becomes `5 << 16 = 0x50000`, the `duel_flag` of the 17 recorded cases.
HOSTINFO_DEFAULTS = {
    "lflist": 0,
    "rule": 0,
    "mode": 0,
    "duel_rule": 5,
    "no_check_deck": 0,
    "no_shuffle_deck": 0,
    "start_lp": 8000,
    "start_hand": 5,
    "draw_count": 1,
    "time_limit": 180,
}

# `ygopro/gframe/network.h:255-292`.
CTOS_PROTO = {
    "RESPONSE": 0x01,
    "UPDATE_DECK": 0x02,
    "HAND_RESULT": 0x03,
    "TP_RESULT": 0x04,
    "PLAYER_INFO": 0x10,
    "CREATE_GAME": 0x11,
    "JOIN_GAME": 0x12,
    "HS_TODUELIST": 0x20,
    "HS_READY": 0x22,
    "HS_START": 0x25,
}
STOC_PROTO = {
    "GAME_MSG": 0x01,
    "ERROR_MSG": 0x02,
    "SELECT_HAND": 0x03,
    "SELECT_TP": 0x04,
    "HAND_RESULT": 0x05,
    "JOIN_GAME": 0x12,
    "CREATE_GAME": 0x11,
    "DUEL_START": 0x15,
    "DUEL_END": 0x16,
    "DECK_COUNT": 0x09,
}

# sha256 of the local files this dependency rests on. Every value was recomputed on 2026-11-28 from
# the files named here; a mismatch is exit 2, never a warning.
LOCAL_PINS: dict[str, str] = {
    # server TU (copied from the missing `server` branch); the content selector for the tree.
    "data/cache/mycard/src/sd-server.cpp": "fd43055e9bbbb42897bfc25acd217d73905f73f6892a22511c322fa5d592f300",
    # the same TU from master: no server mode, no per-seat refresh, no seed hook. Not an authority.
    "data/cache/mycard/src/sd-master.cpp": "d9c429e3c990373f627d504a39eebb74d8c4b8d687f9b85b4098d1a3b22a97d3",
    # local master header/TU: 3-argument Refresh only, no server-mode members.
    "data/cache/mycard/src/ygopro/gframe/single_duel.h": "8aa3fb051e7d8c50eae053b9b89fd7f7261a00a46967951a43c1d67be19dccce",
    "data/cache/mycard/src/ygopro/gframe/single_duel.cpp": "51c892899162dfa0bd5019f765335dce4df00768caacae84cbcbdaaa5547af18",
    # wire/lobby and framing.
    "data/cache/mycard/src/ygopro/gframe/network.h": "1434439fe39f9661cdc8ce35f493ddb5ccea30172757f928dfe1b779dfd6ca83",
    "data/cache/mycard/src/ygopro/gframe/netserver.h": "9e3ebb74e2b758bbd3dd8b13d132318f8317f13b1bd539027acb276d39dbe1aa",
    "data/cache/mycard/src/ygopro/gframe/netserver.cpp": "8343cd97bc1e8a84e03618f2a440ac90dba5e8ce127765d7a0985fd43aa28638",
    # version and replay/seed layout.
    "data/cache/mycard/src/ygopro/gframe/config.h": "07f92954941343d33f38eae3986997cc620d595301e67adb9e473bfa3c254d0c",
    "data/cache/mycard/src/ygopro/gframe/replay.h": "a2893398865c94eb56d0beaa936ea80706c52b8bca2c09e431ce076ec1433212",
    # master main: has no server-mode argv parser (the missing piece).
    "data/cache/mycard/src/ygopro/gframe/gframe.cpp": "831cc9231fce0b5ba171a70f92563069a381e5ca37a5e1ce6662052479931308",
    # the branch's own build recipe and spawn contract.
    "data/cache/mycard/src/srvpro/Dockerfile.lite": "528233255ed182338600aabeb1364b6486dfd617cd1826251641ffd21e57efb2",
    "data/cache/mycard/src/srvpro/ygopro-server.js": "977d9cee82b96cfbd97357aee463c696702f41a6d11447f324f2276d8a24c4f2",
    "data/cache/mycard/src/srvpro/data/default_config.json": "a53fca75467bec3f54a0717c80402b680eabe555af1756f4eba6d7619ae661aa",
    # as-of runtime inputs (2026-08-15): bundle manifest, oracle core, card DB.
    "data/cache/mycard/src/bundle/manifest.json": "0e2d412fef56ded632233ef202e3e27c9e8f2a146ac40cc4b3d8ea1a029793f9",
    "data/cache/mycard/src/build/libocgcore.so": "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65",
    "data/cache/mycard/src/cdb/db-8c8d2316ea-locales_zh-CN_cards.cdb": "b19d520cd595c8f91a9d7c4d4cf3b08bb592a94b82a818444f135fe9a30558c3",
}

# repo-relative path -> expected HEAD. `-` marks an object that must exist, not a checkout.
GIT_REVS: dict[str, str] = {
    "data/cache/mycard/src/ygopro": "c016e0048415bbcc5c4ee28d3ffd7a7934557a3c",
    "data/cache/mycard/src/core": "1f7769cd40dbb13fc6ec33de7ac99757425e1f22",
    "data/cache/mycard/src/scripts": "b83db1cc3f512d3bec2faafb9ecf199143332be1",
}
GIT_OBJECTS: list[tuple[str, str, str]] = [
    ("data/cache/mycard/src/scripts", "090e881772f488e1256c456b827d5cbed4facf79", "bundle scripts rev (2026-08-15)"),
    ("data/cache/mycard/src/dbhist", "8c8d2316ea42b7f79c0e2248cd74a2da2575ab9d", "bundle db rev (2026-08-15)"),
    ("data/cache/mycard/src/prdb", "2264ecd106abc988da22a47f225b3705288af541", "bundle pre rev (2026-08-15)"),
]

# Members `sd-server.cpp` reads but the local master `single_duel.h` does not declare.
SERVER_MEMBERS = [
    "cache_recorder",
    "replay_recorder",
    "pre_seed",
    "pre_seed_specified",
    "time_compensator",
    "time_backed",
    "last_game_msg",
    "turn_player",
    "phase",
    "deck_reversed",
]
REFRESH_NAMES = [
    "RefreshMzone",
    "RefreshSzone",
    "RefreshHand",
    "RefreshGrave",
    "RefreshExtra",
    "RefreshRemoved",
]

MISSING_SELECTORS = [
    (
        "mycard/ygopro @ branch `server`: commit hash (Dockerfile.lite:8-9); content check sd-server.cpp sha256 "
        "fd43055e... and a single_duel.h that declares the server-mode members"
    ),
    "mycard/irrlicht-1.9 @ master: commit hash (Dockerfile.lite:12-13)",
    (
        "ocgcore pinned to 1f7769cd40dbb13fc6ec33de7ac99757425e1f22 (the oracle core rev), overriding Dockerfile "
        "OCGCORE_BRANCH=master"
    ),
    (
        "premake5 5.0.0-beta8, libevent 2.1.12-stable, lua 5.4.8, sqlite 3510300, zlib 1.3.2, xz 5.8.3: tarball "
        "sha256 at fetch (Dockerfile.lite:15-22)"
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def check_pins(root: Path = ROOT) -> list[dict]:
    rows = []
    for rel, want in LOCAL_PINS.items():
        path = root / rel
        got = sha256_file(path) if path.is_file() else None
        rows.append({"kind": "file", "path": rel, "expected": want, "actual": got, "ok": got == want})
    for rel, want in GIT_REVS.items():
        repo = root / rel
        got = _git(repo, "rev-parse", "HEAD") if repo.is_dir() else None
        rows.append({"kind": "rev", "path": rel, "expected": want, "actual": got, "ok": got == want})
    for rel, obj, why in GIT_OBJECTS:
        repo = root / rel
        got = _git(repo, "cat-file", "-t", obj) if repo.is_dir() else None
        rows.append(
            {"kind": "object", "path": rel, "expected": obj, "actual": got, "ok": got == "commit", "why": why}
        )
    return rows


def hostinfo_bytes(**overrides: int) -> bytes:
    """The 20-byte `HostInfo` (`network.h:26-33`)."""
    values = dict(HOSTINFO_DEFAULTS)
    unknown = set(overrides) - set(values)
    if unknown:
        raise ValueError(f"unknown HostInfo fields: {sorted(unknown)}")
    values.update(overrides)
    return struct.pack(
        HOSTINFO_FMT,
        values["lflist"],
        values["rule"],
        values["mode"],
        values["duel_rule"],
        values["no_check_deck"],
        values["no_shuffle_deck"],
        values["start_lp"],
        values["start_hand"],
        values["draw_count"],
        values["time_limit"],
    )


def frame(proto: int, payload: bytes = b"") -> bytes:
    """`u16 (1 + len(payload)) | u8 proto | payload` (`netserver.cpp:166-180`)."""
    if not 0 <= proto <= 0xFF:
        raise ValueError("proto out of range")
    return struct.pack("<HB", 1 + len(payload), proto) + payload


def parse_frame(buf: bytes) -> tuple[int, int, bytes]:
    if len(buf) < 3:
        raise ValueError("short frame")
    length, proto = struct.unpack_from("<HB", buf, 0)
    if length < 1 or len(buf) < 2 + length:
        raise ValueError("bad frame length")
    return length, proto, buf[3 : 2 + length]


def pack_player_info(name: str) -> bytes:
    raw = name.encode("utf-16-le")
    if len(raw) > 40:
        raise ValueError("name longer than 20 UTF-16 units")
    return frame(CTOS_PROTO["PLAYER_INFO"], raw.ljust(40, b"\0"))


def pack_create_game(name: str = "seat0", password: str = "", **hostinfo: int) -> bytes:
    """`CTOS_CreateGame`, 100 bytes (`network.h:81-87`)."""
    name_raw = name.encode("utf-16-le")
    pass_raw = password.encode("utf-16-le")
    if len(name_raw) > 40 or len(pass_raw) > 40:
        raise ValueError("name/pass longer than 20 UTF-16 units")
    payload = hostinfo_bytes(**hostinfo) + name_raw.ljust(40, b"\0") + pass_raw.ljust(40, b"\0")
    if len(payload) != 100:
        raise ValueError(f"CTOS_CreateGame is {len(payload)} bytes, expected 100")
    return frame(CTOS_PROTO["CREATE_GAME"], payload)


def pack_join_game(gameid: int, password: str = "", version: int = PRO_VERSION) -> bytes:
    """`CTOS_JoinGame`, 48 bytes (`network.h:89-96`)."""
    pass_raw = password.encode("utf-16-le")
    if len(pass_raw) > 40:
        raise ValueError("pass longer than 20 UTF-16 units")
    payload = struct.pack("<H2xI", version, gameid) + pass_raw.ljust(40, b"\0")
    if len(payload) != 48:
        raise ValueError(f"CTOS_JoinGame is {len(payload)} bytes, expected 48")
    return frame(CTOS_PROTO["JOIN_GAME"], payload)


def pack_update_deck(main: list[int], extra: list[int] | None = None, side: list[int] | None = None) -> bytes:
    """`CTOS_UPDATE_DECK`: mainc = main+extra, then main, extra, side (`duelclient.cpp:4107-4122`)."""
    extra = extra or []
    side = side or []
    codes = [*main, *extra, *side]
    payload = struct.pack("<II", len(main) + len(extra), len(side)) + struct.pack(f"<{len(codes)}I", *codes)
    return frame(CTOS_PROTO["UPDATE_DECK"], payload)


def pack_hand_result(value: int) -> bytes:
    return frame(CTOS_PROTO["HAND_RESULT"], bytes([value]))


def pack_tp_result(value: int) -> bytes:
    return frame(CTOS_PROTO["TP_RESULT"], bytes([value]))


def pack_simple(proto_name: str) -> bytes:
    return frame(CTOS_PROTO[proto_name])


def seed_argv(seeds: list[int]) -> str:
    """The 13th argv: base64 of the 8 little-endian u32 seed_sequence (`ygopro-server.js:1989-1996`)."""
    if len(seeds) != SEED_COUNT:
        raise ValueError(f"need exactly {SEED_COUNT} seeds, got {len(seeds)}")
    raw = b"".join(struct.pack("<I", int(s) & 0xFFFFFFFF) for s in seeds)
    return base64.b64encode(raw).decode("ascii")


def seeds_from_argv(argv: str) -> list[int]:
    raw = base64.b64decode(argv, validate=True)
    if len(raw) != 4 * SEED_COUNT:
        raise ValueError("seed argv is not 8 u32")
    return list(struct.unpack(f"<{SEED_COUNT}I", raw))


def seeds_from_yrp2_header(raw: bytes) -> list[int]:
    """The 8 seeds at offset 32 of a YRP2 header (`replay.h:21-33`; `yrp2_replay.py:84-88`)."""
    if len(raw) < 32 + 4 * SEED_COUNT:
        raise ValueError("short YRP2 header")
    rid = struct.unpack_from("<I", raw, 0)[0]
    if rid != 0x32707279:
        raise ValueError(f"not a YRP2 replay (id {rid:#x})")
    return list(struct.unpack_from(f"<{SEED_COUNT}I", raw, 32))


def server_argv(port: int, seeds: list[int], **hostinfo: int) -> list[str]:
    """SRVPro's 12 positional args + the optional 13th seed (`ygopro-server.js:1984-1996`)."""
    values = dict(HOSTINFO_DEFAULTS)
    values.update(hostinfo)
    return [
        str(port),
        str(values["lflist"]),
        str(values["rule"]),
        str(values["mode"]),
        str(values["duel_rule"]),
        "T" if values["no_check_deck"] else "F",
        "T" if values["no_shuffle_deck"] else "F",
        str(values["start_lp"]),
        str(values["start_hand"]),
        str(values["draw_count"]),
        str(values["time_limit"]),
        "0",  # replay_mode
        seed_argv(seeds),
    ]


# The server TU live for the 2026-08-15 cohort: mycard/ygopro `server` @ 0bce48f4 (2026-08-13 merge), blob 82cecdd3,
# unchanged until the 2026-09-23 merge. The extracted sd-server.cpp (fd43055e, blob fdc6c596) is that later snapshot:
# it re-routes HINT_ZONE from the opponent only to both seats, so it is not this cohort's authority.
SERVER_TU_AS_OF = "1c6aa6231e9ccef46c541b71f216b1d09b662405de84148039e467232ea216e1"


def classify_server_sources(sources: dict[str, str | None], sd_sha: str | None) -> list[dict]:
    """Pure classifier over the branch's source texts (`None` = file absent)."""
    findings: list[dict] = []

    def add(severity: str, code: str, detail: str) -> None:
        findings.append({"severity": severity, "code": code, "detail": detail})

    if sources.get("sd_server") is None:
        add(
            "blocker",
            "sd_server_missing",
            "neither sd-server.cpp (extracted copy) nor gframe/single_duel.cpp (server branch) is present",
        )
    elif sd_sha != SERVER_TU_AS_OF:
        add(
            "blocker",
            "sd_server_hash",
            f"server TU sha256 {sd_sha} != {SERVER_TU_AS_OF[:8]}... (the 2026-08-15 server); "
            "review the delta before accepting",
        )

    header = sources.get("header")
    if header is not None:
        header += sources.get("game_h") or ""  # the seed globals are declared in game.h (extern pre_seed)
    if header is None:
        add("blocker", "header_missing", "gframe/single_duel.h missing")
    else:
        for name in SERVER_MEMBERS:
            if not re.search(rf"\b{re.escape(name)}\b", header):
                add("blocker", "header_member", f"single_duel.h does not declare `{name}`")
        for name in REFRESH_NAMES:
            if not re.search(rf"\b{name}\s*\([^;{{}}]*DuelPlayer\s*\*", header, re.DOTALL):
                add("blocker", "header_refresh4", f"single_duel.h has no 4-argument `{name}(..., DuelPlayer* dp)`")

    config = sources.get("config")
    if config is None:
        add("blocker", "config_missing", "gframe/config.h missing")
    else:
        m = re.search(r"PRO_VERSION\s*=\s*(0[xX][0-9a-fA-F]+)", config)
        if not m:
            add("blocker", "pro_version", "gframe/config.h has no PRO_VERSION")
        elif int(m.group(1), 16) != PRO_VERSION:
            add("blocker", "pro_version", f"PRO_VERSION {m.group(1)} != {PRO_VERSION:#x}")

    main = sources.get("gframe_main")
    if main is None:
        add("blocker", "main_missing", "gframe/gframe.cpp missing")
    else:
        for token, why in (
            ("YGOPRO_SERVER_MODE", "server-mode compile path"),
            ("pre_seed", "seed argv -> SingleDuel::pre_seed"),
            ("base64", "13th argv base64 seed decode"),
            ("StartServer", "server start / port print"),
        ):
            if token not in main + (sources.get("game_cpp") or ""):  # MainServerLoop in game.cpp starts it
                add("blocker", "main_token", f"gframe/gframe.cpp lacks `{token}` ({why})")

    premake_text = (sources.get("premake") or "") + (sources.get("gframe_premake") or "")
    if "YGOPRO_SERVER_MODE" not in premake_text:
        add("blocker", "premake_server", "no premake target defines YGOPRO_SERVER_MODE")
    return findings


def server_tree_findings(tree: Path) -> dict:
    """Classify a candidate `server` branch checkout. Read-only; no build, no process."""
    if not tree.is_dir():
        return {
            "tree": str(tree),
            "ok": False,
            "findings": [{"severity": "blocker", "code": "tree_missing", "detail": f"{tree} is not a directory"}],
            "head": None,
            "files": {},
        }
    paths = {
        # The server branch's TU is gframe/single_duel.cpp; the local copy was renamed sd-server.cpp and
        # sits at src/. Either name with the known content identifies the snapshot.
        "sd_server": (tree / "sd-server.cpp") if (tree / "sd-server.cpp").is_file() else tree / "gframe/single_duel.cpp",
        "header": tree / "gframe/single_duel.h",
        "gframe_main": tree / "gframe/gframe.cpp",
        "game_h": tree / "gframe/game.h",
        "game_cpp": tree / "gframe/game.cpp",
        "config": tree / "gframe/config.h",
        "premake": tree / "premake5.lua",
        "gframe_premake": tree / "gframe/premake5.lua",
    }
    sources = {k: (p.read_text(errors="replace") if p.is_file() else None) for k, p in paths.items()}
    sd_sha = sha256_file(paths["sd_server"]) if paths["sd_server"].is_file() else None
    findings = classify_server_sources(sources, sd_sha)
    head = _git(tree, "rev-parse", "HEAD") if (tree / ".git").exists() else None
    if head is None:
        findings.append(
            {"severity": "note", "code": "no_git", "detail": "tree has no git HEAD; pin the commit separately"}
        )
    return {
        "tree": str(tree),
        "ok": not any(f["severity"] == "blocker" for f in findings),
        "findings": findings,
        "head": head,
        "files": {k: v is not None for k, v in sources.items()},
    }


def smoke_plan(seeds: list[int], main: list[int] | None = None, extra: list[int] | None = None) -> dict:
    """The exact spawn line and frame sequence of the first deterministic two-seat smoke."""
    # STOC_CREATE_GAME is reserved and never sent (network.h:130,287); this room process does not
    # validate CTOS_JoinGame.gameid (sd-server.cpp:37-83), so 0 is correct for a direct smoke.
    gameid_placeholder = 0
    steps = [
        ("seat0", "PLAYER_INFO", pack_player_info("seat0").hex()),
        ("seat0", "CREATE_GAME", pack_create_game().hex()),
        ("seat1", "PLAYER_INFO", pack_player_info("seat1").hex()),
        ("seat1", "JOIN_GAME", pack_join_game(gameid_placeholder).hex()),
    ]
    if main:
        deck = pack_update_deck(main, extra or [])
        steps.append(("seat0", "UPDATE_DECK", deck.hex()))
        steps.append(("seat1", "UPDATE_DECK", deck.hex()))
    steps += [
        ("seat0", "HS_START", pack_simple("HS_START").hex()),
        ("seat0", "HAND_RESULT 1", pack_hand_result(1).hex()),
        ("seat1", "HAND_RESULT 3", pack_hand_result(3).hex()),
        ("seat0", "TP_RESULT 1", pack_tp_result(1).hex()),
    ]
    return {
        "argv": server_argv(0, seeds),
        "argv_tail": seed_argv(seeds),
        "steps": [{"seat": s, "what": w, "frame_hex": h} for s, w, h in steps],
        "expect": [
            "stdout line 1 parses as the bound port (`ygopro-server.js:2005-2010`)",
            (
                "seat0 and seat1 each receive STOC_GAME_MSG; the first MSG_START payloads differ only in the "
                "player byte (0 vs 1)"
            ),
            "each MSG_START is 19 bytes with duel_rule 5, LP 8000/8000 and deck/extra counts",
            "same 13th argv twice -> byte-identical per-seat frames; seed[0]^1 -> a different first draw",
            "JOIN_GAME with version != 0x1362 -> STOC_ERROR_MSG code 0x1362 (proves the binary's PRO_VERSION)",
            "after the scripted summon both seats carry the same public code; before it only the owner does",
        ],
    }


def ydk_codes(text: str) -> dict[str, list[int]]:
    """Minimal `.ydk` reader for the smoke deck (main/extra/side integer codes)."""
    out: dict[str, list[int]] = {"main": [], "extra": [], "side": []}
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line in ("#main", "#extra", "#side", "!side"):
            section = {"#main": "main", "#extra": "extra", "#side": "side", "!side": "side"}[line]
            continue
        if line.startswith(("#", "!")):
            continue
        if section is None:
            raise ValueError(f"card code before a section: {line}")
        out[section].append(int(line))
    return out


def _self_check() -> None:
    assert struct.calcsize(HOSTINFO_FMT) == HOSTINFO_SIZE
    h = hostinfo_bytes()
    assert len(h) == 20 and struct.unpack_from("<I", h, 0)[0] == 0
    assert h[4:9] == bytes([0, 0, 5, 0, 0])
    assert struct.unpack_from("<i", h, 12)[0] == 8000
    assert (h[16], h[17]) == (5, 1)
    assert struct.unpack_from("<H", h, 18)[0] == 180
    assert len(pack_create_game()) == 3 + 100
    assert len(pack_join_game(7)) == 3 + 48
    seeds = list(range(1, 9))
    assert seeds_from_argv(seed_argv(seeds)) == seeds
    assert len(server_argv(0, seeds)) == 13
    length, proto, payload = parse_frame(pack_hand_result(2))
    assert (length, proto, payload) == (2, CTOS_PROTO["HAND_RESULT"], b"\x02")


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pins = sub.add_parser("pins", help="verify local sha256/git pins and print missing selectors")
    p_pins.add_argument("--root", type=Path, default=ROOT)
    p_pins.add_argument("--json", action="store_true")

    p_srv = sub.add_parser("server", help="classify a candidate mycard/ygopro `server` tree")
    p_srv.add_argument("--tree", type=Path, required=True)
    p_srv.add_argument("--json", action="store_true")

    p_smoke = sub.add_parser("smoke-plan", help="print the 13-arg spawn line and lobby frames")
    p_smoke.add_argument("--seeds", required=True, help="8 comma-separated u32, e.g. 1,2,3,4,5,6,7,8")
    p_smoke.add_argument("--deck", type=Path, help="optional .ydk for the UPDATE_DECK frames")
    p_smoke.add_argument("--json", action="store_true")

    a = ap.parse_args(argv)

    if a.cmd == "pins":
        rows = check_pins(a.root)
        bad = [r for r in rows if not r["ok"]]
        doc = {
            "pins": rows,
            "pins_ok": not bad,
            "missing_selectors": MISSING_SELECTORS,
            "server_tree": "not supplied; native capture is blocked until it is obtained and pinned",
        }
        if a.json:
            print(json.dumps(doc, indent=1, sort_keys=True))
        else:
            for r in rows:
                mark = "ok  " if r["ok"] else "FAIL"
                print(f"{mark} {r['kind']:6} {r['path']}  {r['expected'][:12]}  {str(r['actual'])[:12]}")
            print()
            print("missing pinned selectors:")
            for s in MISSING_SELECTORS:
                print(f"  - {s}")
        return 0 if not bad else 2

    if a.cmd == "server":
        doc = server_tree_findings(a.tree)
        if a.json:
            print(json.dumps(doc, indent=1, sort_keys=True))
        else:
            print(f"tree {doc['tree']}  head {doc['head'] or 'unknown'}  ok {doc['ok']}")
            for f in doc["findings"]:
                print(f"  {f['severity']:7} {f['code']}: {f['detail']}")
        return 0 if doc["ok"] else 3

    seeds = [int(x, 0) for x in a.seeds.split(",") if x.strip()]
    main = extra = None
    if a.deck:
        codes = ydk_codes(a.deck.read_text())
        main, extra = codes["main"], codes["extra"]
    plan = smoke_plan(seeds, main, extra)
    if a.json:
        print(json.dumps(plan, indent=1, sort_keys=True))
    else:
        print("spawn: ./ygopro " + " ".join(plan["argv"]))
        for step in plan["steps"]:
            print(f"  {step['seat']}  {step['what']:12} {step['frame_hex']}")
        print("expect:")
        for line in plan["expect"]:
            print(f"  - {line}")
    return 0


if __name__ == "__main__":
    try:
        _self_check()
    except AssertionError as exc:  # pragma: no cover - a broken build, not a data result
        print(f"ALERT self-check failed: {exc}", file=sys.stderr)
        raise SystemExit(4)
    raise SystemExit(_main())
