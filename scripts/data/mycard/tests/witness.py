"""ADR 0013 stage 1a.0 conditional-public state/timing witness (test-only).

This module drives the pinned MyCard core's *actual legacy card query* and reads the test-only
shadow that `scripts/data/mycard/patches/mycard-core-public-witness.patch` inserts after
`QUERY_STATUS` and before `QUERY_LSCALE`. It is not a release API, driver or predictor.

Arms:
  oracle   unpatched `data/cache/mycard/src/build/libocgcore.so`, Python readers, no shadow
  off      the witness build with the shadow disabled (legacy bytes must equal the oracle)
  on       the witness build with the shadow enabled (direct, mutating shadow)
  edo      the pinned EDOPro core (`build/core/libocgcore.so`) queried through its native
           `QUERY_IS_PUBLIC` field on matched fixture scripts
  isolate  a fresh duel driven to the same decision with only the queried card(s) requested:
           this is an in-process snapshot, not the process/fork isolation the release needs

Every MyCard witness process installs immutable C-only script/card readers and a native message
handler before the first duel (scripts/data/mycard/witness_native.cpp). No Python callback is reachable
from the witness core. The reference arm runs the separate EDOPro driver.
"""

from __future__ import annotations

import ctypes as ct
import functools
import hashlib
import json
import struct
import sys
from pathlib import Path

from . import harness as H
from . import positive as P

ROOT = Path(__file__).resolve().parents[4]
MC = ROOT / "data/cache/mycard/src"
ORACLE = MC / "build/libocgcore.so"
WITNESS_PATCH = ROOT / "scripts/data/mycard/patches/mycard-core-public-witness.patch"
EDO_CORE = ROOT / "build/core/libocgcore.so"
LUA_DIR = Path(__file__).with_name("witness_lua")
EVIDENCE = ROOT / "data/cache/briefs/adr13-public-witness"
LATER_EVIDENCE = ROOT / "data/cache/briefs/adr13-public-later-action"

# The locally pinned MyCard as-of bundle named by the 2026-08-15 S2 cohort. The real-script
# fixture below serves its card scripts from `bundle/blobs/`, never from the (newer) source tree.
BUNDLE = MC / "bundle"
BUNDLE_DATE = "2026-08-15"
BUNDLE_TS = 1786838399
BUNDLE_SCRIPTS_REV = "090e881772f488e1256c456b827d5cbed4facf79"
BUNDLE_DB_REV = "8c8d2316ea42b7f79c0e2248cd74a2da2575ab9d"
BUNDLE_PRE_REV = "2264ecd106abc988da22a47f225b3705288af541"
BUNDLE_CDB = MC / "cdb" / f"db-{BUNDLE_DB_REV[:10]}-locales_zh-CN_cards.cdb"
NEBULA = 51786039
NEBULA_TARGET = 89631139
CHAIN_OPTION = 23434538
RESPECT_PLAY = 8951260
NEBULA_SCRIPT = "c51786039.lua"
NEBULA_SCRIPT_BLOB = "68a4f6db627ea41f8ea9a2fd92b688e715196d29"
CHAIN_OPTION_SCRIPT = "c23434538.lua"
RESPECT_PLAY_SCRIPT = "c8951260.lua"
RESPECT_PLAY_SCRIPT_BLOB = "ed2bf591ab3f2218b6032842c1d899e5135e236a"
REAL_SCRIPTS = (NEBULA_SCRIPT, CHAIN_OPTION_SCRIPT, RESPECT_PLAY_SCRIPT)
REAL_CARDS = (NEBULA, NEBULA_TARGET, CHAIN_OPTION, RESPECT_PLAY)

FILLER = 91000999
A_WRITE = 92010001
A_CONTROL = 92010002
B_FLAG = 92010003
B_ID = 92010004
REVEAL_WRITE = 92010010
REVEAL_NOWRITE = 92010011
REVEAL_ONLY = 92010012
REVEAL_EDO = 92010013
CHAIN = 92010020
DECK_PUBLIC = 92010030
ERR_CARD = 92010040
MISS_CARD = 92010041
STARTER = 92010050
LATER = 92010051
A_NOWRITE = 92010052
BELL = 20228463

# Matched-script set for the EDOPro reference arm. The MyCard witness loads every file in
# `witness_lua/`; this list is the EDOPro counterpart for the same fixture scripts and its two
# real support scripts (`constant.lua`, `utility.lua` are replaced with the pinned CardScripts).
# `EDO_REQUIRED_SCRIPTS` is the fixed set the later-action arms need, so a script dropped from the
# engine map is still detected as a missing fixture.
EDO_REQUIRED_SCRIPTS = (
    "constant.lua", "utility.lua", "pw_arm.lua", "pw_disarm.lua", "pw_reset.lua",
    "pw_setflag.lua", "c92010001.lua", "c92010002.lua", "c92010003.lua", "c92010004.lua",
    "c92010013.lua", "c92010020.lua", "c92010030.lua", "c92010040.lua", "c92010041.lua",
    "c92010050.lua", "c92010051.lua", "c92010052.lua",
)  # fmt: skip
EDO_FIXTURE_SCRIPTS = EDO_REQUIRED_SCRIPTS

MONSTER = 0x1 | 0x20
SPELL = 0x2
POS_FACEUP_ATTACK = 0x1
POS_FACEUP_DEFENSE = 0x4
POS_FACEUP = 0x5
POS_FACEDOWN_DEFENSE = 0x8
POS_FACEDOWN = 0xA

ROW_FORMAT = "<QIIIiiiiHBBBBHI"
ROW_SIZE = struct.calcsize(ROW_FORMAT)
assert ROW_SIZE == 48, ROW_SIZE

WITNESS_SYMBOLS = frozenset({
    "public_witness_reset", "public_witness_set_enabled", "public_witness_enabled",
    "public_witness_count", "public_witness_dropped", "public_witness_error_count",
    "public_witness_chain_null_count", "public_witness_read", "public_witness_message_handler",
})

# Pinned inputs this witness is allowed to run on (ADR 0013 stage 1a.0).
ORACLE_SHA256 = "1b949fe5885820e2861fc6fdc31aece74187378360b71e19549f948b8845cf65"
RAW_PATCH_SHA256 = "50d1bdb0c0d86dc2a471b88330de61cf3f6daece3a170df8ddf10f67e72e5b65"
METADATA_PATCH_SHA256 = "a6bf0e8f4880468fdac4fc7f8190098ebb43b0992dfa832ed485db4a7834203b"
SOURCE_REV = "1f7769cd40dbb13fc6ec33de7ac99757425e1f22"
EDO_CORE_SHA256 = "e738d31556cb66673a3e2aef59194a12f520fd03ac7d4dad959df7b8cfe0e408"
WITNESS_CORE_SHA256 = "b1228df698d52275073471b33aeb996c9fdf34ff0e379e3dcb5ed65585efd615"
WITNESS_NATIVE_SHA256 = "c2b13a12ecf9842d3e96a72a1b6f7fa4c8bf0b4da76402ba3970186861fea721"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    import subprocess
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def pins() -> dict:
    """Every tested pin, including the dirty-diff hash of the prebuilt EDOPro reference."""
    edo_repo = ROOT / "third_party/ygopro-core"
    return {
        "source_core_rev": _git(MC / "core", "rev-parse", "HEAD"),
        "source_core_dirty": bool(_git(MC / "core", "status", "--porcelain")),
        "oracle": {"path": str(ORACLE.relative_to(ROOT)), "sha256": _sha256(ORACLE)},
        "raw_patch": {"path": "scripts/data/mycard/patches/mycard-core-instrumentation-1a0.patch",
                      "sha256": _sha256(ROOT / "scripts/data/mycard/patches/mycard-core-instrumentation-1a0.patch")},
        "metadata_patch": {"path": "scripts/data/mycard/patches/mycard-core-metadata-v1.patch",
                           "sha256": _sha256(ROOT / "scripts/data/mycard/patches/mycard-core-metadata-v1.patch")},
        "witness_patch": {"path": str(WITNESS_PATCH.relative_to(ROOT)), "sha256": _sha256(WITNESS_PATCH)},
        "edo_core": {"path": str(EDO_CORE.relative_to(ROOT)), "sha256": _sha256(EDO_CORE),
                     "source_rev": _git(edo_repo, "rev-parse", "HEAD"),
                     "source_dirty": bool(_git(edo_repo, "status", "--porcelain")),
                     "dirty_diff_sha256": hashlib.sha256(
                         _git(edo_repo, "diff").encode() if _git(edo_repo, "status", "--porcelain") else b""
                     ).hexdigest()},
        "card_scripts_rev": _git(ROOT / "third_party/CardScripts", "rev-parse", "HEAD"),
        "fixtures": {p.name: _sha256(p) for p in sorted(LUA_DIR.glob("*.lua"))},
    }


def verify_pins() -> dict:
    doc = pins()
    problems = []
    if doc["source_core_rev"] != SOURCE_REV:
        problems.append(f"source core rev {doc['source_core_rev']} != {SOURCE_REV}")
    if doc["source_core_dirty"]:
        problems.append("source core is dirty")
    if doc["oracle"]["sha256"] != ORACLE_SHA256:
        problems.append("oracle sha256 differs")
    if doc["raw_patch"]["sha256"] != RAW_PATCH_SHA256:
        problems.append("raw patch sha256 differs")
    if doc["metadata_patch"]["sha256"] != METADATA_PATCH_SHA256:
        problems.append("metadata patch sha256 differs")
    if doc["edo_core"]["sha256"] != EDO_CORE_SHA256:
        problems.append("EDOPro reference core sha256 differs")
    if problems:
        raise SystemExit("ALERT public-witness pins: " + "; ".join(problems))
    return doc


@functools.lru_cache(maxsize=1)
def bundle_manifest() -> dict:
    return json.loads((BUNDLE / "manifest.json").read_text())


@functools.cache
def bundle_script(name: str) -> bytes:
    """One card script blob from the pinned 2026-08-15 bundle, verified by its git blob hash."""
    doc = bundle_manifest()
    blob = doc["files"]["scripts"][BUNDLE_SCRIPTS_REV][name]
    path = BUNDLE / "blobs" / blob
    if not path.is_file():
        raise RuntimeError(f"pinned bundle blob {blob} for {name} is missing")
    data = path.read_bytes()
    if H.git_blob_sha1(data) != blob:
        raise RuntimeError(f"pinned bundle blob {blob} for {name} does not match its git hash")
    return data


@functools.lru_cache(maxsize=1)
def real_scripts() -> dict[str, bytes]:
    return {name: bundle_script(name) for name in REAL_SCRIPTS}


def bundle_pins() -> dict:
    """Verify the named bundle revision, the two served card scripts and the as-of card DB."""
    doc = bundle_manifest()
    problems = []
    if BUNDLE_DATE not in doc["dates"]:
        problems.append(f"manifest does not name {BUNDLE_DATE}")
    expected = {"scripts": BUNDLE_SCRIPTS_REV, "db": BUNDLE_DB_REV, "pre": BUNDLE_PRE_REV}
    for kind, rev in expected.items():
        actual = doc["revs"].get(kind, {}).get(str(BUNDLE_TS))
        if actual != rev:
            problems.append(f"{kind} rev at {BUNDLE_TS} is {actual}, expected {rev}")
    for name, blob in ((NEBULA_SCRIPT, NEBULA_SCRIPT_BLOB),
                       (RESPECT_PLAY_SCRIPT, RESPECT_PLAY_SCRIPT_BLOB)):
        if doc["files"]["scripts"][BUNDLE_SCRIPTS_REV].get(name) != blob:
            problems.append(f"{name} blob differs from {blob}")
    cdb_expected = doc["files"]["db"][BUNDLE_DB_REV]["locales/zh-CN/cards.cdb"]
    cdb = BUNDLE_CDB
    if not cdb.is_file():
        problems.append(f"as-of card DB {cdb.relative_to(ROOT)} is missing")
        cdb_sha = None
    else:
        cdb_sha = H.git_blob_sha1(cdb.read_bytes())
        if cdb_sha != cdb_expected:
            problems.append(f"as-of card DB git blob {cdb_sha} != {cdb_expected}")
    if problems:
        raise SystemExit("ALERT public-witness bundle pins: " + "; ".join(problems))
    return {
        "date": BUNDLE_DATE, "timestamp": BUNDLE_TS, "manifest": str((BUNDLE / "manifest.json").relative_to(ROOT)),
        "manifest_sha256": _sha256(BUNDLE / "manifest.json"),
        "scripts_rev": BUNDLE_SCRIPTS_REV, "db_rev": BUNDLE_DB_REV, "pre_rev": BUNDLE_PRE_REV,
        "cdb": {"path": str(cdb.relative_to(ROOT)), "git_blob": cdb_sha,
                "sha256": _sha256(cdb) if cdb.is_file() else None},
        "scripts": {name: {"blob": doc["files"]["scripts"][BUNDLE_SCRIPTS_REV][name],
                           "sha256": hashlib.sha256(bundle_script(name)).hexdigest(),
                           "bytes": len(bundle_script(name))}
                    for name in REAL_SCRIPTS},
    }


def _mapped(path_fragment: str, addr: int) -> bool:
    for line in Path("/proc/self/maps").read_text().splitlines():
        if path_fragment not in line:
            continue
        rng = line.split()[0]
        lo, hi = (int(x, 16) for x in rng.split("-"))
        if lo <= addr < hi:
            return True
    return False


def _monster(level=4):
    return (0, 0, MONSTER, 1000, 1000, level, 0x1, 0x1)


def _spell():
    return (0, 0, SPELL, 0, 0, 0, 0, 0)


def card_data() -> dict[int, tuple]:
    """The same (alias, setcode, type, atk, def, level, race, attribute) rows for both arms."""
    cards = {code: _monster() for code in (
        FILLER, A_WRITE, A_CONTROL, B_FLAG, B_ID, REVEAL_WRITE, REVEAL_NOWRITE, REVEAL_ONLY, REVEAL_EDO,
        CHAIN, DECK_PUBLIC, ERR_CARD, MISS_CARD,
    )}  # fmt: skip
    cards[STARTER] = _spell()
    cards[LATER] = _spell()
    cards[A_NOWRITE] = _spell()
    yrp2 = H.load_yrp2()
    all_cards: dict[int, tuple] = {}
    yrp2._load_cdb(MC / "cards.cdb", all_cards)
    if BELL not in all_cards:
        raise RuntimeError(f"Ceremonial Bell {BELL} is not in {MC / 'cards.cdb'}")
    cards[BELL] = all_cards[BELL]
    # Real rows for the pinned-bundle Nebula fixture come from that bundle's own CDB.
    bundle_cards: dict[int, tuple] = {}
    yrp2._load_cdb(BUNDLE_CDB, bundle_cards)
    for code in REAL_CARDS:
        if code not in bundle_cards:
            raise RuntimeError(f"card {code} is not in the pinned as-of DB {BUNDLE_CDB}")
        cards[code] = bundle_cards[code]
    return cards


# ---------------------------------------------------------------------------------------------
# MyCard witness process
# ---------------------------------------------------------------------------------------------


def witness_build_dir(patch_sha: str) -> Path:
    return MC / f"build-public-witness-{patch_sha[:8]}"


class Witness:
    """One witness process: native readers installed before the first duel.

    The native helper's script/card tables are process-global and frozen after the first install,
    so a process can hold only one `Witness` per (build, card table); `witness_for` enforces that
    and lets several fixtures share it instead of failing on `pw_native_add_script`.
    """

    def __init__(self, build: Path, cards: dict[int, tuple]) -> None:
        self.lib = ct.CDLL(str(build / "libocgcore.so"))
        H.bind_core(self.lib)
        L = self.lib
        for name, restype, argtypes in (
            ("public_witness_reset", None, []),
            ("public_witness_set_enabled", None, [ct.c_int32]),
            ("public_witness_enabled", ct.c_int32, []),
            ("public_witness_count", ct.c_int32, []),
            ("public_witness_dropped", ct.c_int32, []),
            ("public_witness_error_count", ct.c_int32, []),
            ("public_witness_chain_null_count", ct.c_int32, []),
            ("public_witness_read", ct.c_int32, [ct.c_int32, ct.c_void_p, ct.c_int32]),
            ("public_witness_message_handler", ct.c_uint32, [ct.c_void_p, ct.c_uint32]),
        ):
            fn = getattr(L, name)
            fn.restype, fn.argtypes = restype, argtypes
        self.native = ct.CDLL(str(build / "libwitness_native.so"))
        N = self.native
        N.pw_native_add_script.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_int32]
        N.pw_native_add_script.restype = ct.c_int32
        N.pw_native_add_card.argtypes = [ct.c_uint32, ct.c_uint32, ct.c_uint64, ct.c_uint32, ct.c_int32,
                                         ct.c_int32, ct.c_uint32, ct.c_uint32, ct.c_uint32]
        N.pw_native_add_card.restype = ct.c_int32
        N.pw_native_install.argtypes = [ct.c_void_p] * 4
        N.pw_native_script_reader_addr.restype = ct.c_void_p
        N.pw_native_card_reader_addr.restype = ct.c_void_p
        for name in ("pw_native_script_calls", "pw_native_missing_scripts", "pw_native_card_calls",
                     "pw_native_missing_cards"):
            getattr(N, name).restype = ct.c_long
        self.script_bytes: dict[str, bytes] = {}
        for path in sorted(LUA_DIR.glob("*.lua")):
            self.add_script(path.name, path.read_bytes())
        # A real card script the aura fixture needs; the fixture bundle is otherwise synthetic.
        self.add_script("c20228463.lua", (MC / "scripts/c20228463.lua").read_bytes())
        for name in ("constant.lua", "utility.lua"):
            self.add_script(name, (MC / "scripts" / name).read_bytes())
        # Card scripts of the real-card fixture are served from the pinned as-of bundle.
        for name, data in real_scripts().items():
            self.add_script(name, data)
        for code, row in cards.items():
            alias, setcode, typ, atk, df, level, race, attr = row
            if N.pw_native_add_card(code, alias, setcode, typ, atk, df, level, race, attr) != 0:
                raise RuntimeError(f"pw_native_add_card({code}) failed")
        N.pw_native_freeze()
        N.pw_native_install(ct.cast(L.set_script_reader, ct.c_void_p),
                            ct.cast(L.set_card_reader, ct.c_void_p),
                            ct.cast(L.set_message_handler, ct.c_void_p),
                            ct.cast(L.public_witness_message_handler, ct.c_void_p))
        self.cards = cards
        self.duel_count = 0

    def add_script(self, name: str, data: bytes) -> None:
        if self.native.pw_native_add_script(name.encode(), data, len(data)) != 0:
            raise RuntimeError(f"pw_native_add_script({name}) failed")
        self.script_bytes[name] = data

    def new_duel(self, **kwargs) -> "WDuel":
        self.duel_count += 1
        return WDuel(self, **kwargs)

    def stats(self) -> dict:
        return {
            "script_calls": int(self.native.pw_native_script_calls()),
            "missing_scripts": int(self.native.pw_native_missing_scripts()),
            "card_calls": int(self.native.pw_native_card_calls()),
            "missing_cards": int(self.native.pw_native_missing_cards()),
            "script_reader": hex(self.native.pw_native_script_reader_addr() or 0),
            "card_reader": hex(self.native.pw_native_card_reader_addr() or 0),
            "message_handler": hex(ct.cast(self.lib.public_witness_message_handler, ct.c_void_p).value or 0),
            "frozen": bool(self.native.pw_native_frozen()),
        }


_WITNESS_SHARED: dict[tuple[str, str], Witness] = {}


def witness_for(build: Path, cards: dict[int, tuple]) -> Witness:
    """The process's single `Witness` for this build and card table.

    The native tables are process-global and immutable after the first install; constructing a
    second one in the same process is a harness error, not a new fixture. The key includes a
    digest of the card rows so a caller that wants a different table gets a loud failure.
    """
    key = (str(build), hashlib.sha256(repr(sorted(cards.items())).encode()).hexdigest())
    hit = _WITNESS_SHARED.get(key)
    if hit is None:
        for other in _WITNESS_SHARED:
            if other[0] == key[0]:
                raise RuntimeError(f"witness build {build} already holds a different frozen card table")
        hit = Witness(build, cards)
        _WITNESS_SHARED[key] = hit
    return hit


class WDuel:
    def __init__(self, witness: Witness, *, seed: int = 0x1234, hand=(), deck=None, mzone=(), szone=(),
                 opponent_hand=(), opponent_deck: int = 20,
                 hand_pos: int = POS_FACEDOWN_DEFENSE) -> None:
        self.w = witness
        self.L = witness.lib
        self.qb = H.QueryBuffers()
        self.buf = ct.create_string_buffer(0x40000)
        deck = list(deck if deck is not None else [FILLER] * 12)
        seeds = (ct.c_uint32 * 8)(*[(seed + i) & 0xFFFFFFFF for i in range(8)])
        self.pd = self.L.create_duel_v2(seeds)
        if not self.pd:
            raise RuntimeError("create_duel_v2 returned NULL")
        self.L.set_player_info(self.pd, 0, 8000, 0, 0)
        self.L.set_player_info(self.pd, 1, 8000, 0, 0)
        for i, code in enumerate(deck):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_DECK, i, POS_FACEDOWN_DEFENSE)
        for i in range(opponent_deck):
            self.L.new_card(self.pd, FILLER, 1, 1, H.LOCATION_DECK, i, POS_FACEDOWN_DEFENSE)
        for i, code in enumerate(hand):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_HAND, i, hand_pos)
        for i, code in enumerate(opponent_hand):
            self.L.new_card(self.pd, code, 1, 1, H.LOCATION_HAND, i, hand_pos)
        for i, (code, pos) in enumerate(mzone):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_MZONE, i, pos)
        for i, (code, pos) in enumerate(szone):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_SZONE, i, pos)
        self.L.start_duel(self.pd, 0x50000)
        self.trace: list[dict] = []
        self.responses: list[str] = []

    def close(self) -> None:
        if self.pd:
            self.L.end_duel(self.pd)
            self.pd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process(self):
        res = int(self.L.process(self.pd))
        n = res & H.P_LEN
        data = b""
        if n:
            self.L.get_message(self.pd, self.buf)
            data = self.buf.raw[:n]
        self.trace.append({"ret": res, "msg": data.hex()})
        return res, data

    def respond(self, payload: bytes) -> None:
        self.L.set_responseb(self.pd, P._pad(payload))
        self.responses.append(payload.hex())
        self.trace.append({"response": payload.hex()})

    def preload(self, name: str) -> int:
        return int(self.L.preload_script(self.pd, name.encode()))

    def drive_to(self, kind: str, *, activate_code: int | None = None, max_steps: int = 2000) -> bytes:
        """Drive to the first idle command, or to the chain window that follows an activation."""
        for _ in range(max_steps):
            res, data = self.process()
            if not data:
                if res & H.P_END:
                    raise AssertionError(f"duel ended before reaching {kind}")
                continue
            msg = data[0]
            if msg == H.MSG_RETRY:
                raise AssertionError(f"core answered RETRY with {data.hex()}")
            if kind == "idle" and msg == H.MSG_SELECT_IDLECMD:
                if activate_code is None:
                    return data
                idx = P_idle_index(data, activate_code)
                if idx is None:
                    raise AssertionError(f"{activate_code} is not activatable in {data.hex()}")
                self.respond(struct.pack("<i", (idx << 16) | 5))
                kind = "chain"
                continue
            if kind == "chain" and msg == H.MSG_SELECT_CHAIN:
                return data
            answer = P._answer(data)
            if answer is None:
                if not (res & H.P_WAITING):
                    continue
                raise AssertionError(f"no canned response for message {msg}")
            self.respond(answer)
        raise AssertionError(f"duel did not reach {kind}")

    def query_field(self, location: int, *, flags: int = H.LEGACY_FLAGS, use_cache: int = 0,
                    enabled: bool = True) -> dict:
        self.w.lib.public_witness_reset()
        self.w.lib.public_witness_set_enabled(1 if enabled else 0)
        n, data = self.qb.field_card(self.L, self.pd, 0, location, flags, use_cache)
        rows = read_rows(self.L) if enabled else []
        return {"ret": n, "bytes": data, "sha": H.sha256_bytes(data), "rows": rows,
                "con": 0, "location": location, "use_cache": use_cache}

    def query_card(self, location: int, sequence: int, *, flags: int = H.LEGACY_FLAGS,
                   use_cache: int = 0, enabled: bool = True) -> dict:
        self.w.lib.public_witness_reset()
        self.w.lib.public_witness_set_enabled(1 if enabled else 0)
        n, data = self.qb.card(self.L, self.pd, 0, location, sequence, flags, use_cache)
        rows = read_rows(self.L) if enabled else []
        return {"ret": n, "bytes": data, "sha": H.sha256_bytes(data), "rows": rows,
                "con": 0, "location": location, "sequence": sequence, "use_cache": use_cache}


def read_rows(lib) -> list[dict]:
    out = []
    n = int(lib.public_witness_count())
    buf = ct.create_string_buffer(52)
    for i in range(n):
        rc = int(lib.public_witness_read(i, buf, 52))
        if rc != 0:
            raise RuntimeError(f"public_witness_read({i}) returned {rc}")
        v = struct.unpack(ROW_FORMAT, buf.raw[:ROW_SIZE])
        cardid, location, position, status, fid0, fid1, err0, err1, seq, flags, containers, diag, evaluated = v[:13]
        out.append({
            "index": i,
            "cardid": cardid,
            "location": location,
            "controller": location & 0xFF,
            "loc": (location >> 8) & 0xFF,
            "zone": (location >> 16) & 0xFF,
            "position": position,
            "status": status,
            "field_id_before": fid0,
            "field_id_after": fid1,
            "field_id_delta": fid1 - fid0,
            "error_before": err0,
            "error_after": err1,
            "sequence": seq,
            "flags": flags,
            "faceup": bool(flags & 0x02),
            "chain": bool(flags & 0x04),
            "location_ok": bool(flags & 0x08),
            "evaluated": bool(flags & 0x10),
            "effect": bool(flags & 0x20),
            "candidate": bool(flags & 0x40),
            "chain_null": bool(flags & 0x80),
            "public": bool(flags & 0x20) or bool(flags & 0x02) or bool(flags & 0x04),
            "containers": containers,
            "diag": bool(diag),
            "evaluated_flag": bool(evaluated),
        })
    return out


def P_idle_index(data: bytes, code: int) -> int | None:
    """Index of `code` in the idle command's activate list (writer order)."""
    off = 2
    for _ in range(5):
        n = data[off]
        off += 1 + 7 * n
    if off >= len(data):
        raise ValueError("truncated SELECT_IDLECMD before the activate list")
    n = data[off]
    off += 1
    for i in range(n):
        row_code = struct.unpack_from("<I", data, off)[0]
        if row_code & 0x7FFFFFFF == code:
            return i
        off += 11
    return None


def idle_activate_list(data: bytes) -> list[dict]:
    """CODE / seat / location / sequence of every entry in the idle command's activate list.

    The layout is `playerop.cpp::select_idle_command`: code (u32, bit 31 = field-only), controller,
    location, sequence, description (u32); the harness only needs the first four fields.
    """
    off = 2
    for _ in range(5):
        n = data[off]
        off += 1 + 7 * n
    if off >= len(data):
        raise ValueError("truncated SELECT_IDLECMD before the activate list")
    n = data[off]
    off += 1
    out = []
    for i in range(n):
        if off + 11 > len(data):
            raise ValueError("truncated SELECT_IDLECMD activate entry")
        code = struct.unpack_from("<I", data, off)[0]
        out.append({"index": i, "code": code & 0x7FFFFFFF, "field_only": bool(code & 0x80000000),
                    "controller": data[off + 4], "location": data[off + 5],
                    "sequence": data[off + 6]})
        off += 11
    return out


def select_chain_options(data: bytes) -> dict:
    """Decode one `MSG_SELECT_CHAIN` into the offered chain links.

    Layout (`playerop.cpp::select_chain`): u8 player, u8 count, u8 spe_count, two u32 hint
    timings, then per link u8 description kind, u8 forced, u32 code, u32 packed location and u32
    effect description. The location packs controller/location/sequence; the code is the passcode.
    """
    if not data or data[0] != H.MSG_SELECT_CHAIN:
        raise ValueError(f"not a SELECT_CHAIN message: {data[:1].hex()}")
    if len(data) < 12:
        raise ValueError("truncated SELECT_CHAIN header")
    player, count, spe_count = data[1], data[2], data[3]
    hint0, hint1 = struct.unpack_from("<II", data, 4)
    links = []
    off = 12
    for i in range(count):
        if off + 14 > len(data):
            raise ValueError("truncated SELECT_CHAIN link")
        description_kind, forced, code, loc, effect_description = struct.unpack_from("<BBIII", data, off)
        links.append({
            "index": i, "description_kind": description_kind, "forced": bool(forced), "code": code,
            "controller": loc & 0xFF, "location": (loc >> 8) & 0xFF,
            "sequence": (loc >> 16) & 0xFF, "effect_description": effect_description,
        })
        off += 14
    return {"player": player, "count": count, "spe_count": spe_count,
            "hint_timing": [hint0, hint1], "links": links, "bytes": data.hex()}


# ---------------------------------------------------------------------------------------------
# Oracle arm: the same fixtures on the unpatched core with Python readers
# ---------------------------------------------------------------------------------------------


class ODuel:
    def __init__(self, cards: dict[int, tuple], *, seed: int = 0x1234, hand=(), deck=None, mzone=(),
                 szone=(), opponent_hand=(), opponent_deck: int = 20,
                 hand_pos: int = POS_FACEDOWN_DEFENSE) -> None:
        base = P._core_class()
        self._scripts = LUA_DIR
        scripts = real_scripts()

        class FixtureCore(base):  # type: ignore[misc, valid-type]
            def _script(self, name, ln):
                base_name = Path(name.decode(errors="replace")).name
                p = LUA_DIR / base_name
                if not p.is_file() and base_name in scripts:
                    data = scripts[base_name]
                    b = ct.create_string_buffer(data, len(data))
                    self._bufs.append(b)
                    ln[0] = len(data)
                    return ct.addressof(b)
                if p.is_file():
                    data = p.read_bytes()
                    b = ct.create_string_buffer(data, len(data))
                    self._bufs.append(b)
                    ln[0] = len(data)
                    return ct.addressof(b)
                return super()._script(name, ln)

        self.core = FixtureCore(ORACLE)
        H.bind_core(self.core.lib)
        self.core.cards.update(cards)
        self.L = self.core.lib
        self.qb = H.QueryBuffers()
        self.buf = ct.create_string_buffer(0x40000)
        deck = list(deck if deck is not None else [FILLER] * 12)
        self.pd = self.L.create_duel_v2((ct.c_uint32 * 8)(*[(seed + i) & 0xFFFFFFFF for i in range(8)]))
        self.L.set_player_info(self.pd, 0, 8000, 0, 0)
        self.L.set_player_info(self.pd, 1, 8000, 0, 0)
        for i, code in enumerate(deck):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_DECK, i, POS_FACEDOWN_DEFENSE)
        for i in range(opponent_deck):
            self.L.new_card(self.pd, FILLER, 1, 1, H.LOCATION_DECK, i, POS_FACEDOWN_DEFENSE)
        for i, code in enumerate(hand):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_HAND, i, hand_pos)
        for i, code in enumerate(opponent_hand):
            self.L.new_card(self.pd, code, 1, 1, H.LOCATION_HAND, i, hand_pos)
        for i, (code, pos) in enumerate(mzone):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_MZONE, i, pos)
        for i, (code, pos) in enumerate(szone):
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_SZONE, i, pos)
        self.L.start_duel(self.pd, 0x50000)
        self.trace: list[dict] = []
        self.responses: list[str] = []

    def close(self) -> None:
        if self.pd:
            self.L.end_duel(self.pd)
            self.pd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process(self):
        res = int(self.L.process(self.pd))
        n = res & H.P_LEN
        data = b""
        if n:
            self.L.get_message(self.pd, self.buf)
            data = self.buf.raw[:n]
        self.trace.append({"ret": res, "msg": data.hex()})
        return res, data

    def respond(self, payload: bytes) -> None:
        self.L.set_responseb(self.pd, P._pad(payload))
        self.responses.append(payload.hex())
        self.trace.append({"response": payload.hex()})

    def preload(self, name: str) -> int:
        return int(self.L.preload_script(self.pd, name.encode()))

    def drive_to(self, kind: str, *, activate_code: int | None = None, max_steps: int = 2000) -> bytes:
        for _ in range(max_steps):
            res, data = self.process()
            if not data:
                if res & H.P_END:
                    raise AssertionError(f"duel ended before reaching {kind}")
                continue
            msg = data[0]
            if msg == H.MSG_RETRY:
                raise AssertionError(f"core answered RETRY with {data.hex()}")
            if kind == "idle" and msg == H.MSG_SELECT_IDLECMD:
                if activate_code is None:
                    return data
                idx = P_idle_index(data, activate_code)
                if idx is None:
                    raise AssertionError(f"{activate_code} is not activatable")
                self.respond(struct.pack("<i", (idx << 16) | 5))
                kind = "chain"
                continue
            if kind == "chain" and msg == H.MSG_SELECT_CHAIN:
                return data
            answer = P._answer(data)
            if answer is None:
                if not (res & H.P_WAITING):
                    continue
                raise AssertionError(f"no canned response for message {msg}")
            self.respond(answer)
        raise AssertionError(f"duel did not reach {kind}")

    def query_field(self, location: int, *, flags: int = H.LEGACY_FLAGS, use_cache: int = 0) -> dict:
        n, data = self.qb.field_card(self.L, self.pd, 0, location, flags, use_cache)
        return {"ret": n, "bytes": data, "sha": H.sha256_bytes(data), "rows": []}

    def query_card(self, location: int, sequence: int, *, flags: int = H.LEGACY_FLAGS,
                   use_cache: int = 0) -> dict:
        n, data = self.qb.card(self.L, self.pd, 0, location, sequence, flags, use_cache)
        return {"ret": n, "bytes": data, "sha": H.sha256_bytes(data), "rows": []}


# ---------------------------------------------------------------------------------------------
# EDOPro reference arm
# ---------------------------------------------------------------------------------------------


def _edo_record_flags(buf: bytes) -> list[int]:
    """Field flags of one EDOPro `get_infos` record, in the core's insertion order.

    Format per field: u16 `size` (u32 flag + body), u32 `flag`; `QUERY_END` (0) terminates.
    """
    out: list[int] = []
    pos = 0
    while pos + 6 <= len(buf):
        size, flag = struct.unpack_from("<HI", buf, pos)
        if flag == 0 or size <= 0:
            break
        out.append(flag)
        pos += 2 + size
    return out


def _edo_modules():
    from decklight.engine import constants as C
    from decklight.engine import duel as D
    from decklight.engine import messages as M
    from decklight.engine import ocgapi as A
    from decklight.engine import query as Q
    from decklight.engine.resources import CardData
    return C, D, M, A, Q, CardData


class EDuel:
    def __init__(self, cards: dict[int, tuple], *, seed: int = 0x1234, hand=(), deck=None, mzone=(),
                 szone=(), opponent_deck: int = 20, hand_pos: int = POS_FACEDOWN_DEFENSE) -> None:
        C, D, M, A, Q, CardData = _edo_modules()
        self.C, self.D, self.M, self.A, self.Q, self.CardData = C, D, M, A, Q, CardData
        scripts = {name: LUA_DIR / name for name in EDO_FIXTURE_SCRIPTS}
        scripts["constant.lua"] = ROOT / "third_party/CardScripts/constant.lua"
        scripts["utility.lua"] = ROOT / "third_party/CardScripts/utility.lua"
        scripts["c20228463.lua"] = ROOT / "third_party/CardScripts/official/c20228463.lua"
        edo_cards: dict[int, CardData] = {}
        for code, row in cards.items():
            alias, setcode, typ, atk, df, level, race, attr = row
            if typ & 0x800000:  # link
                defense, link_marker = 0, df
            else:
                defense, link_marker = df, 0
            setcodes = []
            s = setcode
            while s and len(setcodes) < 16:
                if s & 0xFFFF:
                    setcodes.append(s & 0xFFFF)
                s >>= 16
            edo_cards[code] = CardData(code=code, alias=alias, setcodes=tuple(setcodes), type=typ,
                                       level=level & 0xFF, attribute=attr, race=race, attack=atk,
                                       defense=defense, lscale=(level >> 24) & 0xFF,
                                       rscale=(level >> 16) & 0xFF, link_marker=link_marker)
        deck = list(deck if deck is not None else [FILLER] * 12)
        self.engine = D.Engine(lib_path=EDO_CORE, cards=edo_cards, scripts=scripts)
        placements = []
        for i, code in enumerate(hand):
            placements.append(D.Placement(0, code, C.LOCATION_HAND, i, hand_pos))
        for i, (code, pos) in enumerate(mzone):
            placements.append(D.Placement(0, code, C.LOCATION_MZONE, i, pos))
        for i, (code, pos) in enumerate(szone):
            placements.append(D.Placement(0, code, C.LOCATION_SZONE, i, pos))
        opponent = type("Deck", (), {"main": [FILLER] * opponent_deck, "extra": []})()
        own = type("Deck", (), {"main": deck, "extra": []})()
        config = D.DuelConfig(deck0=own, deck1=opponent, seed=seed, hand=0, draw=0, shuffle=False,
                              setup=tuple(placements))
        self.duel = D.Duel(self.engine, config)
        self.trace: list[dict] = []
        self.responses: list[str] = []

    def close(self) -> None:
        self.duel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def arm(self, name: str = "pw_arm.lua") -> int:
        data = (LUA_DIR / name).read_bytes()
        return int(self.engine.lib.OCG_LoadScript(self.duel._handle, data, len(data), name.encode()))

    def respond(self, payload: bytes) -> None:
        self.duel.respond(payload)
        self.responses.append(payload.hex())

    def drive_to(self, kind: str, *, activate_code: int | None = None, max_steps: int = 2000):
        M = self.M
        for _ in range(max_steps):
            sel = self.duel.advance()
            if sel is None:
                raise AssertionError(f"duel ended before reaching {kind}")
            if isinstance(sel, M.SelectIdleCmd):
                if kind == "idle" and activate_code is None:
                    return sel
                if activate_code is not None:
                    for i, ch in enumerate(sel.activatable):
                        if ch.card.code == activate_code:
                            self.duel.respond(struct.pack("<i", (i << 16) | 5))
                            self.responses.append(self.duel.responses[-1].hex())
                            kind = "chain"
                            break
                    else:
                        raise AssertionError(f"{activate_code} is not activatable")
                    continue
            if kind == "chain" and isinstance(sel, M.SelectChain):
                return sel
            answer = self._answer(sel)
            if answer is None:
                raise AssertionError(f"no canned EDOPro response for {type(sel).__name__}")
            self.duel.respond(answer)
            self.responses.append(self.duel.responses[-1].hex())
        raise AssertionError(f"duel did not reach {kind}")

    def _answer(self, sel):
        M = self.M
        if isinstance(sel, M.SelectChain):
            return struct.pack("<i", -1)
        if isinstance(sel, M.SelectIdleCmd):
            if sel.activatable:
                return struct.pack("<i", 5)
            if sel.ssetable:
                return struct.pack("<i", 4)
            if sel.summonable:
                return struct.pack("<i", 0)
            if sel.can_end_phase:
                return struct.pack("<i", 7)
            return None
        if isinstance(sel, M.SelectCard):
            n = max(1, sel.min)
            return bytes([n, *range(n)])
        if isinstance(sel, (M.SelectUnselectCard, M.SelectTribute)):
            return bytes([1, 0])
        if isinstance(sel, M.SelectEffectYn) or isinstance(sel, M.SelectYesNo):
            return bytes([1])
        if isinstance(sel, M.SelectOption):
            return bytes([0])
        if isinstance(sel, M.SelectPosition):
            return bytes([1])
        if isinstance(sel, M.SelectPlace):
            C = self.C
            return bytes([0, C.LOCATION_SZONE, 0])
        if isinstance(sel, M.SelectBattleCmd):
            return struct.pack("<i", 3)
        return None

    def query_card(self, controller: int, location: int, sequence: int, *, flags=None):
        return self.query_card_full(controller, location, sequence, flags=flags)["card"]

    def query_card_full(self, controller: int, location: int, sequence: int, *, flags=None) -> dict:
        """One native card query plus the requested/echoed flag words and the raw record.

        EDOPro's `card::get_infos` inserts `QUERY_IS_PUBLIC` unconditionally (the HACK at
        `third_party/ygopro-core/card.cpp:193`), so the echoed flags are read from the record
        rather than assumed from the requested mask.
        """
        A, Q, _ = self.A, self.Q, self.C
        flags = Q.CARD_FLAGS if flags is None else flags
        info = A.OCG_QueryInfo(flags, controller, location, sequence, 0)
        length = ct.c_uint32()
        ptr = self.engine.lib.OCG_DuelQuery(self.duel._handle, ct.byref(length), ct.byref(info))
        if not ptr or not length.value:
            return {"card": None, "flags_requested": flags, "flags_present": [], "bytes": b"",
                    "sha": H.sha256_bytes(b""), "length": 0}
        buf = ct.string_at(ptr, length.value)
        card = Q.CardState(controller, location, sequence)
        Q.parse_card(buf, 0, card)
        return {"card": card, "flags_requested": flags, "flags_present": _edo_record_flags(buf),
                "bytes": buf, "sha": H.sha256_bytes(buf), "length": len(buf)}

    def query_location(self, controller: int, location: int, *, flags=None):
        Q = self.Q
        return self.duel.query_location(controller, location, Q.CARD_FLAGS if flags is None else flags)


# ---------------------------------------------------------------------------------------------
# One-shot fixture arms
# ---------------------------------------------------------------------------------------------


def parse_legacy_records(data: bytes) -> list[dict]:
    """CODE and POSITION of each card record in a legacy MyCard query buffer.

    MyCard's `get_infos` writes a flat value sequence in `query_flag` order with one header, not
    EDOPro's per-field length prefixes. `LEGACY_FLAGS` always starts CODE, POSITION.
    """
    out = []
    off = 0
    while off + 8 <= len(data):
        size, flag = struct.unpack_from("<iI", data, off)
        if size <= 0 or off + size > len(data):
            break
        body = data[off + 8: off + size]
        rec = {"flag": flag, "code": None, "position": None}
        p = 0
        if flag & H.QUERY_CODE:
            rec["code"] = struct.unpack_from("<I", body, p)[0]
            p += 4
        if flag & H.QUERY_POSITION:
            rec["position"] = struct.unpack_from("<I", body, p)[0]
            p += 4
        out.append(rec)
        off += size
    return out


def mc_arm(witness: Witness, *, hand=(), mzone=(), szone=(), deck=None, hand_pos=POS_FACEDOWN_DEFENSE,
           arm: bool = True, activate_code: int | None = None) -> tuple[WDuel, bytes]:
    d = witness.new_duel(hand=hand, mzone=mzone, szone=szone, deck=deck, hand_pos=hand_pos)
    data = d.drive_to("idle", activate_code=None)
    if activate_code is not None:
        raise AssertionError("activate_code belongs to the second decision, not to the first idle")
    if arm:
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
    return d, data


def oracle_arm(cards, *, hand=(), mzone=(), szone=(), deck=None, hand_pos=POS_FACEDOWN_DEFENSE,
               arm: bool = True) -> ODuel:
    d = ODuel(cards, hand=hand, mzone=mzone, szone=szone, deck=deck, hand_pos=hand_pos)
    d.drive_to("idle")
    if arm:
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
    return d


def edo_arm(cards, *, hand=(), mzone=(), szone=(), deck=None, hand_pos=POS_FACEDOWN_DEFENSE,
            arm: bool = True) -> EDuel:
    d = EDuel(cards, hand=hand, mzone=mzone, szone=szone, deck=deck, hand_pos=hand_pos)
    d.drive_to("idle")
    if arm:
        d.arm("pw_reset.lua")
        d.arm("pw_arm.lua")
    return d


def row_by_seq(rows: list[dict], zone: int) -> dict:
    for row in rows:
        if row["zone"] == zone and row["loc"] == H.LOCATION_HAND:
            return row
    raise AssertionError(f"no hand row at sequence {zone}: {rows}")


def row_by_mzone(rows: list[dict], zone: int) -> dict:
    for row in rows:
        if row["zone"] == zone and row["loc"] == H.LOCATION_MZONE:
            return row
    raise AssertionError(f"no mzone row at sequence {zone}: {rows}")


def first_divergence(a: dict, b: dict, *, label: str = "") -> dict | None:
    if a["ret"] != b["ret"]:
        return {"kind": "ret", "a": a["ret"], "b": b["ret"], "label": label}
    x, y = a["bytes"], b["bytes"]
    for i in range(min(len(x), len(y))):
        if x[i] != y[i]:
            return {"kind": "byte", "index": i, "a": x[i], "b": y[i], "label": label}
    if len(x) != len(y):
        return {"kind": "length", "a": len(x), "b": len(y), "label": label}
    return None


# ---------------------------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------------------------


def _rows_by(rows: list[dict], loc: int) -> dict[int, dict]:
    return {r["zone"]: r for r in rows if r["loc"] == loc}


def _legacy_position(q: dict, index: int = 0) -> int | None:
    recs = parse_legacy_records(q["bytes"])
    return recs[index]["position"] if index < len(recs) else None


def _mc_query(w, *, hand=(), mzone=(), szone=(), deck=None, arm=True, query=("field", H.LOCATION_HAND),
              enabled=True) -> dict:
    d, _ = mc_arm(w, hand=hand, mzone=mzone, szone=szone, deck=deck, arm=arm)
    try:
        if query[0] == "field":
            return d.query_field(query[1], enabled=enabled)
        return d.query_card(query[1], query[2], enabled=enabled)
    finally:
        d.close()


def _oracle_query(cards, *, hand=(), mzone=(), szone=(), deck=None, arm=True,
                  query=("field", H.LOCATION_HAND)) -> dict:
    d = oracle_arm(cards, hand=hand, mzone=mzone, szone=szone, deck=deck, arm=arm)
    try:
        if query[0] == "field":
            return d.query_field(query[1])
        return d.query_card(query[1], query[2])
    finally:
        d.close()


def _mc_decision2(w, hand, *, d1_enabled: bool = True, d2_enabled: bool = True) -> tuple[dict, dict]:
    """Identical Lua/engine inputs in every arm; only the D1 shadow evaluation is toggled.

    The idle resolve calls the engine's own hand-public refresh, which would run the writer even
    with the D1 probe off. Every arm therefore disarms around that response and re-arms without
    clearing flags before D2, so the only flag write is the one the D1 probe performs.
    """
    d, idle = mc_arm(w, hand=hand, arm=False)
    try:
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
        q1 = d.query_card(H.LOCATION_HAND, 0, enabled=d1_enabled)
        d.preload("pw_disarm.lua")
        idx = P_idle_index(idle, STARTER)
        if idx is None:
            raise AssertionError("the starter is not activatable")
        d.respond(struct.pack("<i", (idx << 16) | 5))
        d.drive_to("chain")
        d.preload("pw_arm.lua")
        q2 = d.query_card(H.LOCATION_HAND, 1, enabled=d2_enabled)
        return q1, q2
    finally:
        d.close()


def _oracle_decision2(cards, hand) -> tuple[dict, dict]:
    d = ODuel(cards, hand=hand)
    try:
        idle = d.drive_to("idle")
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
        q1 = d.query_card(H.LOCATION_HAND, 0)
        d.preload("pw_disarm.lua")
        idx = P_idle_index(idle, STARTER)
        d.respond(struct.pack("<i", (idx << 16) | 5))
        d.drive_to("chain")
        d.preload("pw_arm.lua")
        q2 = d.query_card(H.LOCATION_HAND, 1)
        return q1, q2
    finally:
        d.close()


def _edo_states(cards, *, hand=(), mzone=(), szone=(), deck=None, arm=True,
                loc=H.LOCATION_HAND) -> list[dict]:
    d = edo_arm(cards, hand=hand, mzone=mzone, szone=szone, deck=deck, arm=arm)
    try:
        states = d.query_location(0, loc)
        return [{"code": s.code, "public": bool(s.public), "position": s.position}
                for s in states if s is not None]
    finally:
        d.close()


def _edo_decision2(cards, hand, *, d1_query: bool = True) -> dict:
    d = EDuel(cards, hand=hand)
    try:
        d.drive_to("idle")
        d.arm("pw_reset.lua")
        d.arm("pw_arm.lua")
        if d1_query:
            d.query_card(0, H.LOCATION_HAND, 0)
        d.arm("pw_disarm.lua")
        d.drive_to("chain", activate_code=STARTER)
        d.arm("pw_arm.lua")
        c = d.query_card(0, H.LOCATION_HAND, 1)
        return {"code": c.code, "public": bool(c.public), "position": c.position}
    finally:
        d.close()


# ---------------------------------------------------------------------------------------------
# Later-legal-action fixture (one D1 query on the writer, one D2 option list)
# ---------------------------------------------------------------------------------------------


def _later_tail(d, idle1: bytes) -> dict:
    """Disarm, submit the same semantic starter action, stop before answering the next idle list.

    The disarm is the ordinary-refresh control: the engine's hand refresh during the activation
    and chain resolution must not run the writer. The reader condition reads only `PW_FLAG` and
    needs no `PW_ARMED`, so the next idle command is the observed legal-action list.
    """
    idx = P_idle_index(idle1, STARTER)
    if idx is None:
        return {"window": "unavailable", "window_detail": "starter is not in the D1 activate list",
                "idle2": None, "starter_index": None}
    d.preload("pw_disarm.lua")
    d.respond(struct.pack("<i", (idx << 16) | 5))
    try:
        d.drive_to("chain")
        d.respond(struct.pack("<i", -1))
        idle2 = d.drive_to("idle")
    except AssertionError as exc:
        return {"window": "unavailable", "window_detail": str(exc), "idle2": None, "starter_index": idx}
    return {"window": "reached", "window_detail": None, "idle2": idle2, "starter_index": idx}


def _later_mc_arm(w: Witness, *, hand, enabled: bool, query_seq: int = 0, do_query: bool = True,
                  reader_index: int | None = None) -> dict:
    """One fresh witness duel. `enabled` gates only the single documented D1 query."""
    w.lib.public_witness_reset()
    d = w.new_duel(hand=hand)
    try:
        idle1 = d.drive_to("idle")
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
        errors_before = int(w.lib.public_witness_error_count())
        q1 = d.query_card(H.LOCATION_HAND, query_seq, enabled=enabled) if do_query else None
        diagnostics = {
            "rows": int(w.lib.public_witness_count()),
            "dropped": int(w.lib.public_witness_dropped()),
            "errors_before": errors_before,
            "errors_after_query": int(w.lib.public_witness_error_count()),
            "chain_null": int(w.lib.public_witness_chain_null_count()),
        }
        reader = None
        if reader_index is not None:
            rq = d.query_card(H.LOCATION_HAND, reader_index, enabled=True)
            reader = {"sha": rq["sha"], "rows": rq["rows"],
                      "errors_after_query": int(w.lib.public_witness_error_count())}
        tail = _later_tail(d, idle1)
        errors_end = int(w.lib.public_witness_error_count())
        return {
            "arm": "witness", "query_enabled": enabled, "do_query": do_query,
            "seed": 0x1234, "hand": list(hand), "query_seq": query_seq,
            "d1_options": idle_activate_list(idle1),
            "d2_options": idle_activate_list(tail["idle2"]) if tail["idle2"] is not None else [],
            "window": tail["window"], "window_detail": tail["window_detail"],
            "starter_index": tail["starter_index"],
            "query": None if q1 is None else {"ret": q1["ret"], "sha": q1["sha"],
                                              "bytes": q1["bytes"].hex(), "rows": q1["rows"]},
            "diagnostics": diagnostics, "reader": reader, "errors_end": errors_end,
            "trace_prefix": d.trace[:-1] if tail["idle2"] is not None else d.trace,
        }
    finally:
        d.close()


def _later_oracle_arm(cards, *, hand) -> dict:
    """The unpatched oracle: no shadow, the same documented D1 query and starter action."""
    d = ODuel(cards, hand=hand)
    try:
        idle1 = d.drive_to("idle")
        d.preload("pw_reset.lua")
        d.preload("pw_arm.lua")
        q1 = d.query_card(H.LOCATION_HAND, 0)
        tail = _later_tail(d, idle1)
        return {
            "arm": "oracle", "query_enabled": None, "do_query": True,
            "seed": 0x1234, "hand": list(hand), "query_seq": 0,
            "d1_options": idle_activate_list(idle1),
            "d2_options": idle_activate_list(tail["idle2"]) if tail["idle2"] is not None else [],
            "window": tail["window"], "window_detail": tail["window_detail"],
            "starter_index": tail["starter_index"],
            "query": {"ret": q1["ret"], "sha": q1["sha"], "bytes": q1["bytes"].hex(), "rows": []},
            "diagnostics": None, "reader": None, "errors_end": None,
            "trace_prefix": d.trace[:-1] if tail["idle2"] is not None else d.trace,
        }
    finally:
        d.close()


def _edo_card(card) -> dict:
    return {"code": card.code, "controller": card.controller, "location": card.location,
            "sequence": card.sequence, "position": card.position, "status": card.status,
            "public": bool(card.public)}


def _edo_options(sel) -> list[dict]:
    """The idle activate list normalized to the MyCard `idle_activate_list` shape."""
    return [{"index": i, "code": ch.card.code, "controller": ch.card.controller,
             "location": ch.card.location, "sequence": ch.card.sequence, "field_only": False,
             "description": ch.description, "client_mode": ch.client_mode}
            for i, ch in enumerate(sel.activatable)]


def _edo_query_record(q: dict) -> dict:
    return {
        "controller": q["card"].controller if q["card"] is not None else None,
        "location": q["card"].location if q["card"] is not None else None,
        "sequence": q["card"].sequence if q["card"] is not None else None,
        "flags_requested": hex(q["flags_requested"]),
        "flags_present": [hex(f) for f in q["flags_present"]],
        "has_query_is_public": bool(_edo_modules()[0].QUERY_IS_PUBLIC in q["flags_present"]),
        "length": q["length"], "sha": q["sha"], "bytes": q["bytes"].hex(),
        "card": None if q["card"] is None else _edo_card(q["card"]),
    }


def _edo_script_support(d) -> dict:
    out = {}
    for name in EDO_REQUIRED_SCRIPTS:
        path = d.engine._script_paths.get(name)
        exists = path is not None and Path(path).is_file()
        shown = None
        if path is not None:
            p = Path(path)
            shown = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        out[name] = {"path": shown, "present": bool(exists),
                     "sha256": _sha256(Path(path)) if exists else None}
    return out


def _later_edo_tail(d: EDuel, idle1, *, setflag: bool = False) -> dict:
    """Disarm, submit the same semantic starter action, stop before answering the next idle list."""
    idx = next((i for i, ch in enumerate(idle1.activatable) if ch.card.code == STARTER), None)
    if idx is None:
        return {"window": "unavailable", "window_detail": "starter is not in the D1 activate list",
                "idle2": None, "starter_index": None}
    d.arm("pw_disarm.lua")
    d.respond(struct.pack("<i", (idx << 16) | 5))
    try:
        d.drive_to("chain")
        if setflag:
            d.arm("pw_setflag.lua")
        d.respond(struct.pack("<i", -1))
        idle2 = d.drive_to("idle")
    except AssertionError as exc:
        return {"window": "unavailable", "window_detail": str(exc), "idle2": None, "starter_index": idx}
    return {"window": "reached", "window_detail": None, "idle2": idle2, "starter_index": idx}


def _later_edo_arm(cards, *, hand, do_query: bool = True, query_seq: int = 0,
                   reader_index: int | None = None, setflag: bool = False) -> dict:
    """One fresh matched-script EDOPro duel; `do_query` gates only the single D1 query.

    The arm mirrors `_later_mc_arm`: arm the fixture, run the one documented D1 query, query the
    optional reader, disarm, submit the same starter action, and record the next idle activate
    list. EDOPro evaluates the public predicate inside every card query, so the D1 query is a
    real evaluation of the writer's condition.
    """
    d = EDuel(cards, hand=hand)
    try:
        support = _edo_script_support(d)
        idle1 = d.drive_to("idle")
        d.arm("pw_reset.lua")
        d.arm("pw_arm.lua")
        log_before = len(d.duel.log)
        q1 = d.query_card_full(0, H.LOCATION_HAND, query_seq) if do_query else None
        log_after_query = len(d.duel.log)
        reader = d.query_card_full(0, H.LOCATION_HAND, reader_index) if reader_index is not None else None
        log_after_reader = len(d.duel.log)
        tail = _later_edo_tail(d, idle1, setflag=setflag)
        log_end = len(d.duel.log)
        stems = {name[:-4] for name in EDO_FIXTURE_SCRIPTS}
        log_entries = d.duel.log[log_before:log_end]
        hand_after = d.query_location(0, H.LOCATION_HAND)
        return {
            "arm": "edo", "query_enabled": None, "do_query": do_query,
            "seed": 0x1234, "hand": list(hand), "query_seq": query_seq,
            "d1_options": _edo_options(idle1),
            "d2_options": _edo_options(tail["idle2"]) if tail["idle2"] is not None else [],
            "window": tail["window"], "window_detail": tail["window_detail"],
            "starter_index": tail["starter_index"],
            "query": None if q1 is None else _edo_query_record(q1),
            "reader": None if reader is None else _edo_query_record(reader),
            "diagnostics": {
                "log_before": log_before, "log_after_query": log_after_query,
                "log_after_reader": log_after_reader, "log_end": log_end,
                "query_log_delta": log_after_query - log_before,
                "reader_log_delta": log_after_reader - log_after_query,
                "tail_log_delta": log_end - log_after_reader,
                "query_entries": [[t, s] for t, s in d.duel.log[log_before:log_after_query]],
                "fixture_errors": [[t, s] for t, s in log_entries if any(stem in s for stem in stems)],
            },
            "support": support,
            "hand_after": [None if c is None else {"code": c.code, "sequence": c.sequence,
                                                   "position": c.position, "public": bool(c.public)}
                           for c in hand_after],
            "trace_len": len(d.duel.trace), "trace_sha": hashlib.sha256(
                b"".join(d.duel.trace)).hexdigest(),
        }
    finally:
        d.close()


def first_option_difference(named: dict[str, list[dict]]) -> dict | None:
    """First activate-list index whose (code, seat, location, sequence) differs across arms."""
    names = list(named)
    for i in range(max((len(v) for v in named.values()), default=0)):
        rows = [named[k][i] if i < len(named[k]) else None for k in names]
        keys = [None if r is None else (r["code"], r["controller"], r["location"], r["sequence"])
                for r in rows]
        if len(set(keys)) > 1:
            return {"index": i, "arms": names, "codes": [None if r is None else r["code"] for r in rows],
                    "keys": keys, "rows": dict(zip(names, rows))}
    return None


def _trace_difference(a: dict, b: dict) -> dict | None:
    x, y = a["trace_prefix"], b["trace_prefix"]
    for i in range(min(len(x), len(y))):
        if x[i] != y[i]:
            return {"step": i, "a": x[i], "b": y[i]}
    if len(x) != len(y):
        return {"step": min(len(x), len(y)), "a_len": len(x), "b_len": len(y)}
    return None


def _query_divergence(a: dict, b: dict) -> dict | None:
    """First differing legacy byte of two recorded query payloads (hex in the record)."""
    return first_divergence({"ret": a["ret"], "bytes": bytes.fromhex(a["bytes"])},
                            {"ret": b["ret"], "bytes": bytes.fromhex(b["bytes"])})


def run_later_action(build: Path, cards: dict[int, tuple] | None = None) -> dict:
    """The narrow later-legal-action fixture of `docs/briefs/adr13-public-shadow-contract.md`.

    One documented D1 query on the writer (`query_card(LOCATION_HAND, 0)`) is the only input that
    differs between the witness-off and witness-on arms. The writer's `EFFECT_PUBLIC` condition
    writes `PW_FLAG` inside that query's insertion point; the reader (`c92010051.lua`) is a hand
    spell whose activation condition is `PW_FLAG ~= nil`. The same starter action is submitted in
    every arm, and the arms stop before answering the next idle command's activate list.

    Status is `pass` only when the D2 activation window is reached in every arm and every control
    agrees. An unavailable window is `inconclusive` (never a pass). A divergence in the D1 bytes
    or the process trace is `failed`: the persistent shadow changed the authority before the
    later action.
    """
    cards = cards or card_data()
    pins = verify_pins()
    core_sha = _sha256(build / "libocgcore.so")
    native_sha = _sha256(build / "libwitness_native.so")
    w = witness_for(build, cards)
    out: dict = {"ok": True, "status": "pass", "checks": [], "arms": {}, "issues": [], "pins": pins,
                 "native_pins": {"core": core_sha, "native": native_sha,
                                 "core_expected": WITNESS_CORE_SHA256,
                                 "native_expected": WITNESS_NATIVE_SHA256}}
    primary = [A_WRITE, LATER, STARTER]

    def check(name: str, cond: bool, detail=None) -> None:
        out["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
        if not cond:
            out["ok"] = False
            out["issues"].append(f"{name}: {detail}")

    check("later_action: the witness core and native helper are the pinned artifacts",
          core_sha == WITNESS_CORE_SHA256 and native_sha == WITNESS_NATIVE_SHA256, out["native_pins"])

    out["expected"] = {
        "writer": {"code": A_WRITE, "script": "c92010001.lua",
                   "effect": "EFFECT_PUBLIC condition writes PW_FLAG=1 while PW_ARMED"},
        "reader": {"code": LATER, "script": "c92010051.lua",
                   "effect": "hand spell activation condition reads PW_FLAG ~= nil"},
        "d1_call": "query_card(player 0, LOCATION_HAND, 0) after pw_reset.lua + pw_arm.lua",
        "d1_options": [{"index": 0, "code": STARTER}],
        "d2_options": {"oracle": [], "witness_off": [], "witness_on": [{"index": 0, "code": LATER}]},
        "first_option_index": 0,
        "old_bytes": "oracle == witness-off == witness-on at the D1 query",
        "derivation": "PW_FLAG is set only by the writer condition; no other loaded script writes it, "
                      "ordinary hand refresh is disarmed, so only the D1 shadow evaluation can arm the reader",
    }

    out["arms"]["oracle"] = _later_oracle_arm(cards, hand=primary)
    out["arms"]["witness_off"] = _later_mc_arm(w, hand=primary, enabled=False)
    out["arms"]["witness_on"] = _later_mc_arm(w, hand=primary, enabled=True)
    out["arms"]["control_nowrite"] = _later_mc_arm(w, hand=[A_NOWRITE, LATER, STARTER], enabled=True)
    out["arms"]["control_wrong_card"] = _later_mc_arm(w, hand=primary, enabled=True, query_seq=1)
    out["arms"]["control_no_query"] = _later_mc_arm(w, hand=primary, enabled=True, do_query=False)
    out["arms"]["reader_write_on"] = _later_mc_arm(w, hand=[A_WRITE, B_FLAG, LATER, STARTER],
                                                  enabled=True, reader_index=1)
    out["arms"]["reader_write_off"] = _later_mc_arm(w, hand=[A_WRITE, B_FLAG, LATER, STARTER],
                                                   enabled=False, reader_index=1)

    windows = {tag: arm["window"] for tag, arm in out["arms"].items()}
    if not all(value == "reached" for value in windows.values()):
        out["status"] = "inconclusive"
    check("later_action: the D2 activation window is reached in every arm",
          all(value == "reached" for value in windows.values()), windows)

    # Arm control: one semantic starter index, the same activate list, in every arm.
    d1_codes = {tag: [o["code"] for o in arm["d1_options"]] for tag, arm in out["arms"].items()}
    starter_idx = {tag: arm["starter_index"] for tag, arm in out["arms"].items()}
    check("later_action: D1 activate list is exactly the starter in every arm",
          all(v == [STARTER] for v in d1_codes.values()), d1_codes)
    check("later_action: the same semantic starter action is submitted in every arm",
          all(v == 0 for v in starter_idx.values()), starter_idx)

    # The later legal action: the option list itself, not a public bit.
    d2_codes = {tag: [o["code"] for o in out["arms"][tag]["d2_options"]]
                for tag in ("oracle", "witness_off", "witness_on")}
    option_diff = first_option_difference({tag: out["arms"][tag]["d2_options"]
                                           for tag in ("oracle", "witness_off", "witness_on")})
    out["first_option_difference"] = option_diff
    check("later_action: oracle and witness-off offer no such D2 action",
          d2_codes["oracle"] == [] and d2_codes["witness_off"] == [], d2_codes)
    check("later_action: witness-on offers the reader hand spell at D2", d2_codes["witness_on"] == [LATER],
          out["arms"]["witness_on"]["d2_options"])
    check("later_action: the first option difference is index 0, only in witness-on",
          option_diff is not None and option_diff["index"] == 0
          and option_diff["codes"] == [None, None, LATER], option_diff)

    # Row identity and diagnostics, read immediately around the single D1 query.
    rows = (out["arms"]["witness_on"]["query"] or {}).get("rows") or []
    row = rows[0] if rows else None
    diag = out["arms"]["witness_on"]["diagnostics"]
    check("later_action: exactly one D1 witness row, at row index 0", len(rows) == 1
          and row is not None and row["index"] == 0, rows)
    check("later_action: the D1 row is seat 0, hand, sequence 0, stored face-down 0x0a",
          row is not None and row["controller"] == 0 and row["loc"] == H.LOCATION_HAND
          and row["zone"] == 0 and row["position"] == POS_FACEDOWN, row)
    check("later_action: the D1 row evaluates the public predicate and moves the effect id",
          row is not None and row["evaluated"] and row["effect"] and not row["faceup"]
          and not row["chain"] and row["field_id_delta"] > 0 and not row["diag"], row)
    check("later_action: the D1 capture has one row, no drop, no error, no chain-null",
          diag is not None and diag["rows"] == 1 and diag["dropped"] == 0
          and diag["errors_after_query"] == 0 and diag["chain_null"] == 0, diag)
    new_errors = {tag: arm["errors_end"] - arm["diagnostics"]["errors_after_query"]
                  for tag, arm in out["arms"].items() if arm["diagnostics"] is not None}
    check("later_action: no arm gains a diagnostic between the D1 query and D2",
          all(v == 0 for v in new_errors.values()), new_errors)
    check("later_action: witness-off runs no row and no query error",
          out["arms"]["witness_off"]["diagnostics"]["rows"] == 0
          and out["arms"]["witness_off"]["diagnostics"]["dropped"] == 0
          and out["arms"]["witness_off"]["diagnostics"]["errors_after_query"] == 0,
          out["arms"]["witness_off"]["diagnostics"])

    # Legacy bytes and full process trace agree until the D2 option list itself.
    div_oracle_off = _query_divergence(out["arms"]["oracle"]["query"], out["arms"]["witness_off"]["query"])
    div_on_off = _query_divergence(out["arms"]["witness_on"]["query"], out["arms"]["witness_off"]["query"])
    out["first_byte_difference"] = div_on_off
    check("later_action: oracle and witness-off D1 bytes are identical", div_oracle_off is None,
          div_oracle_off)
    check("later_action: the shadow leaves the D1 legacy bytes unchanged", div_on_off is None, div_on_off)
    trace_oracle_off = _trace_difference(out["arms"]["oracle"], out["arms"]["witness_off"])
    trace_on_off = _trace_difference(out["arms"]["witness_on"], out["arms"]["witness_off"])
    out["trace_differences"] = {"oracle_off": trace_oracle_off, "witness_on_off": trace_on_off}
    check("later_action: oracle and witness-off process traces agree up to D2",
          trace_oracle_off is None, trace_oracle_off)
    check("later_action: the shadow leaves the process trace unchanged up to D2",
          trace_on_off is None, trace_on_off)

    # Controls: evaluated positive without a write, wrong card, and no D1 query.
    ctl_rows = (out["arms"]["control_nowrite"]["query"] or {}).get("rows") or []
    ctl_row = ctl_rows[0] if ctl_rows else None
    check("later_action: the no-write control row is a real evaluated positive",
          ctl_row is not None and ctl_row["evaluated"] and ctl_row["effect"]
          and not ctl_row["faceup"] and not ctl_row["diag"], ctl_row)
    check("later_action: the evaluated-positive no-write writer offers no later action",
          [o["code"] for o in out["arms"]["control_nowrite"]["d2_options"]] == [],
          out["arms"]["control_nowrite"]["d2_options"])
    wrong_rows = (out["arms"]["control_wrong_card"]["query"] or {}).get("rows") or []
    check("later_action: a D1 query on the reader itself offers no later action",
          [o["code"] for o in out["arms"]["control_wrong_card"]["d2_options"]] == []
          and wrong_rows and not wrong_rows[0]["effect"], out["arms"]["control_wrong_card"]["d2_options"])
    check("later_action: no D1 query offers no later action and writes no row",
          [o["code"] for o in out["arms"]["control_no_query"]["d2_options"]] == []
          and out["arms"]["control_no_query"]["diagnostics"]["rows"] == 0,
          out["arms"]["control_no_query"]["diagnostics"])

    # Reader positive control: distinguishes a missing write from an unavailable window.
    reader_on = (out["arms"]["reader_write_on"]["reader"] or {}).get("rows") or []
    reader_off = (out["arms"]["reader_write_off"]["reader"] or {}).get("rows") or []
    out["reader_control"] = {"write_on": reader_on, "write_off": reader_off}
    check("later_action: the reader goes public after the D1 writer write",
          bool(reader_on) and reader_on[0]["evaluated"] and reader_on[0]["effect"]
          and reader_on[0]["public"] and reader_on[0]["zone"] == 1, reader_on)
    check("later_action: the same reader stays false when the D1 write is disabled",
          bool(reader_off) and reader_off[0]["evaluated"] and not reader_off[0]["effect"]
          and not reader_off[0]["public"], reader_off)

    if out["status"] == "inconclusive":
        write = bool(reader_on) and reader_on[0]["public"]
        out["inconclusive"] = {
            "window": windows,
            "d1_write_established": write,
            "diagnostic": ("activation window unavailable but the D1 write is established by the "
                           "reader positive control" if write else
                           "activation window unavailable and the D1 write is not established: "
                           "invalid fixture"),
        }
    elif not out["ok"]:
        out["status"] = "failed"

    out["numbers"] = {"checks": len(out["checks"]),
                      "failed": sum(1 for c in out["checks"] if not c["pass"]),
                      "duels": w.duel_count, "witness_stats": w.stats()}
    return out


_ARM_STABLE_ROWS = ("controller", "loc", "zone", "position", "status", "public", "faceup", "chain",
                    "candidate", "location_ok", "evaluated", "effect", "field_id_delta", "diag",
                    "containers")


def _stable_rows(rows: list[dict]) -> list[dict]:
    return [{k: r[k] for k in _ARM_STABLE_ROWS} for r in rows]


def _options_key(options: list[dict]) -> list[tuple]:
    return [(o["code"], o["controller"], o["location"], o["sequence"]) for o in options]


def _arm_projection(arm: dict) -> dict:
    """The fields the stored MyCard later-action evidence defines, without engine-internal ids."""
    q = arm.get("query")
    reader = arm.get("reader")
    return {
        "window": arm["window"], "window_detail": arm["window_detail"],
        "starter_index": arm["starter_index"],
        "d1": _options_key(arm["d1_options"]), "d2": _options_key(arm["d2_options"]),
        "query": None if q is None else {"ret": q["ret"], "sha": q["sha"], "bytes": q["bytes"],
                                         "rows": _stable_rows(q["rows"])},
        "reader_rows": [] if reader is None else _stable_rows(reader["rows"]),
    }


def _normalized_arm(arm: dict) -> dict:
    """Cross-engine identity: option identities, starter index, writer identity, reader bit.

    The writer's `public`/`status`/`evaluated` values are compared separately: the MyCard
    witness-off and oracle arms do not record rows, so only the legacy record's identity and
    position are common to every arm.
    """
    q = arm.get("query")
    writer = None
    if q is not None:
        qseq = arm.get("query_seq", 0)
        if arm["arm"] == "edo":
            c = q["card"]
            if c is not None:
                writer = {k: c[k] for k in ("code", "controller", "location", "sequence", "position")}
        else:
            recs = parse_legacy_records(bytes.fromhex(q["bytes"]))
            if recs and recs[0]["position"] is not None:
                # MyCard's QUERY_POSITION is the packed location word; the position is the top byte.
                writer = {"code": recs[0]["code"], "controller": 0, "location": H.LOCATION_HAND,
                          "sequence": qseq, "position": (recs[0]["position"] >> 24) & 0xFF}
    reader = arm.get("reader")
    if reader is None:
        reader_public = None
    elif arm["arm"] == "edo":
        reader_public = None if reader["card"] is None else reader["card"]["public"]
    else:
        reader_public = bool(reader["rows"] and reader["rows"][0]["public"])
    return {
        "d1": _options_key(arm["d1_options"]), "d2": _options_key(arm["d2_options"]),
        "starter_index": arm["starter_index"], "writer": writer, "reader_public": reader_public,
    }


def _normalized_diff(a: dict, b: dict) -> list[str]:
    return [k for k in ("d1", "d2", "starter_index", "writer", "reader_public") if a.get(k) != b.get(k)]


def _evidence_hashes() -> dict:
    return {str(p.relative_to(ROOT)): _sha256(p)
            for p in (LATER_EVIDENCE / "evidence.json", LATER_EVIDENCE / "summary.txt") if p.exists()}


def run_later_action_edo(build: Path, cards: dict[int, tuple] | None = None) -> dict:
    """The matched EDOPro arm of the existing later-legal-action fixture.

    Same scripts, intended hand, D1 query target (`controller 0, LOCATION_HAND, sequence 0`) and
    semantic starter response as `run_later_action`, plus a fresh EDOPro no-D1-query control.
    EDOPro's native `QUERY_IS_PUBLIC` field is read from the record the core returns, and its Lua
    log is the diagnostic source. The MyCard controls are re-run and checked against the stored
    later-action evidence; the earlier evidence directory is never written.

    Status: `pass` only when the D1 condition is shown to have reached a write in EDOPro (the
    writer query is public on a face-down hand card, and the flag-reading reader probe flips with
    the query only), EDOPro offers the reader at D2, all controls hold and every expectation
    matches. A missing fixture script, unavailable window, unreached write or an empty EDOPro list
    despite the established write is `inconclusive` and classified; the empty list is then
    distinguished from a missing fixture by the script set and the direct-flag support control.
    """
    cards = cards or card_data()
    pins = verify_pins()
    core_sha = _sha256(build / "libocgcore.so")
    native_sha = _sha256(build / "libwitness_native.so")
    edo_sha = _sha256(EDO_CORE)
    w = witness_for(build, cards)
    before_duels = w.duel_count
    evidence_before = _evidence_hashes()

    C, _, _, _, Q, _ = _edo_modules()
    out: dict = {"ok": False, "status": "pass", "checks": [], "arms": {}, "issues": [],
                 "pins": pins, "evidence_before": evidence_before,
                 "native_pins": {"core": core_sha, "native": native_sha, "core_expected": WITNESS_CORE_SHA256,
                                 "native_expected": WITNESS_NATIVE_SHA256,
                                 "edo": edo_sha, "edo_expected": EDO_CORE_SHA256}}

    soft: set[str] = set()

    def check(name: str, cond: bool, detail=None, *, soft_check: bool = False) -> None:
        out["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
        if soft_check:
            soft.add(name)
        if not cond:
            out["issues"].append(f"{name}: {detail}")

    check("later_edo: the witness core, native helper and EDOPro reference are the pinned artifacts",
          core_sha == WITNESS_CORE_SHA256 and native_sha == WITNESS_NATIVE_SHA256
          and edo_sha == EDO_CORE_SHA256, out["native_pins"])

    out["expected"] = {
        "writer": {"code": A_WRITE, "script": "c92010001.lua",
                   "effect": "EFFECT_PUBLIC condition writes PW_FLAG=1 while PW_ARMED"},
        "reader": {"code": LATER, "script": "c92010051.lua",
                   "effect": "hand spell activation condition reads PW_FLAG ~= nil"},
        "probe": {"code": B_FLAG, "script": "c92010003.lua",
                  "effect": "EFFECT_PUBLIC condition reads PW_FLAG after the armed gate"},
        "d1_query": "OCG_DuelQuery(CARD_FLAGS, controller 0, LOCATION_HAND, sequence 0) "
                    "after pw_reset.lua + pw_arm.lua",
        "starter_response": "(index << 16) | 5 with the index of 92010050 in the D1 activate list",
        "edo_writer_row": {"public": True, "position": "0x0a (face-down hand)",
                           "status": "0x400 STATUS_EFFECT_ENABLED (card status, not a condition trace)"},
        "d2_options": {"oracle": [], "witness_off": [], "witness_on": [LATER], "edo": [LATER]},
        "controls": {"edo_no_query": [], "edo_no_write": [], "edo_setflag": [LATER]},
        "derivation": "PW_FLAG is set only by c92010001's armed condition; EDOPro evaluates that "
                      "condition inside every card query; the reader activates only when it is set",
        "source": ["scripts/data/mycard/tests/witness_lua/c92010001.lua",
                   "scripts/data/mycard/tests/witness_lua/c92010003.lua",
                   "scripts/data/mycard/tests/witness_lua/c92010051.lua",
                   "third_party/ygopro-core/card.cpp:190-199",
                   "data/cache/mycard/src/core/effect.cpp:122-131",
                   "scripts/data/mycard/tests/witness.py (this function)"],
        "intended_differences": [
            "MyCard legacy D1 flags H.LEGACY_FLAGS vs EDOPro Q.CARD_FLAGS; record formats differ",
            ("MyCard constant.lua/utility.lua from data/cache/mycard/src/scripts vs "
             "third_party/CardScripts for EDOPro"),
            "engine-internal card ids are not compared; option identity is (code, seat, location, sequence)",
            "the probe's position after EDOPro's hand refresh is not compared; the public bit is",
        ],
    }

    # --- MyCard controls: rerun the stored arms and the matched write probe ----------------------
    primary = [A_WRITE, LATER, STARTER]
    out["arms"]["oracle"] = _later_oracle_arm(cards, hand=primary)
    out["arms"]["witness_off"] = _later_mc_arm(w, hand=primary, enabled=False)
    out["arms"]["witness_on"] = _later_mc_arm(w, hand=primary, enabled=True)
    out["arms"]["control_nowrite"] = _later_mc_arm(w, hand=[A_NOWRITE, LATER, STARTER], enabled=True)
    out["arms"]["control_wrong_card"] = _later_mc_arm(w, hand=primary, enabled=True, query_seq=1)
    out["arms"]["control_no_query"] = _later_mc_arm(w, hand=primary, enabled=True, do_query=False)
    out["arms"]["reader_write_on"] = _later_mc_arm(w, hand=[A_WRITE, B_FLAG, LATER, STARTER],
                                                   enabled=True, reader_index=1)
    out["arms"]["reader_write_off"] = _later_mc_arm(w, hand=[A_WRITE, B_FLAG, LATER, STARTER],
                                                    enabled=False, reader_index=1)

    # --- EDOPro arm and controls -----------------------------------------------------------------
    out["arms"]["edo"] = _later_edo_arm(cards, hand=primary, do_query=True)
    out["arms"]["edo_no_query"] = _later_edo_arm(cards, hand=primary, do_query=False)
    out["arms"]["edo_no_write"] = _later_edo_arm(cards, hand=[A_NOWRITE, LATER, STARTER], do_query=True)
    out["arms"]["edo_setflag"] = _later_edo_arm(cards, hand=primary, do_query=False, setflag=True)
    probe_hand = [A_WRITE, B_FLAG, STARTER]
    out["arms"]["edo_probe_on"] = _later_edo_arm(cards, hand=probe_hand, do_query=True, reader_index=1)
    out["arms"]["edo_probe_off"] = _later_edo_arm(cards, hand=probe_hand, do_query=False, reader_index=1)

    edo, edo_no_query, edo_no_write = (out["arms"]["edo"], out["arms"]["edo_no_query"],
                                       out["arms"]["edo_no_write"])
    edo_setflag, edo_probe_on = out["arms"]["edo_setflag"], out["arms"]["edo_probe_on"]
    edo_probe_off = out["arms"]["edo_probe_off"]
    witness_on, witness_off = out["arms"]["witness_on"], out["arms"]["witness_off"]
    oracle = out["arms"]["oracle"]

    # --- fixture support: a missing script must not look like an empty list ----------------------
    support = edo["support"]
    missing = sorted(name for name, s in support.items() if not s["present"])
    out["fixture"] = {"scripts": support, "missing": missing}
    check("later_edo: the matched EDOPro fixture script set is present", not missing, missing,
          soft_check=True)
    fixture_errors = {tag: arm["diagnostics"]["fixture_errors"] for tag, arm in out["arms"].items()
                      if arm["arm"] == "edo"}
    check("later_edo: no fixture Lua error appears in any EDOPro arm",
          all(not v for v in fixture_errors.values()), fixture_errors, soft_check=True)
    log_deltas = {tag: {"query": arm["diagnostics"]["query_log_delta"],
                        "reader": arm["diagnostics"]["reader_log_delta"],
                        "tail": arm["diagnostics"]["tail_log_delta"]}
                  for tag, arm in out["arms"].items() if arm["arm"] == "edo"}
    out["diagnostics"] = {"log_deltas": log_deltas, "fixture_errors": fixture_errors,
                          "query_entries": edo["diagnostics"]["query_entries"]}
    check("later_edo: EDOPro adds no log entry around the D1 query or the D2 window",
          all(all(v == 0 for v in d.values()) for d in log_deltas.values()), log_deltas,
          soft_check=True)

    # --- the same D1 window and the same semantic starter action --------------------------------
    windows = {tag: arm["window"] for tag, arm in out["arms"].items()}
    check("later_edo: the D2 activation window is reached in every arm",
          all(v == "reached" for v in windows.values()), windows, soft_check=True)
    d1_keys = {tag: _options_key(arm["d1_options"]) for tag, arm in out["arms"].items()}
    expected_d1 = {tag: [(STARTER, 0, H.LOCATION_HAND, list(arm["hand"]).index(STARTER))]
                   for tag, arm in out["arms"].items()}
    check("later_edo: the D1 activate list is one starter entry in every arm",
          all(d1_keys[tag] == expected_d1[tag] for tag in d1_keys), d1_keys, soft_check=True)
    starter_idx = {tag: arm["starter_index"] for tag, arm in out["arms"].items()}
    check("later_edo: the same semantic starter index is submitted in every arm",
          all(v == 0 for v in starter_idx.values()), starter_idx, soft_check=True)

    # --- EDOPro's native public query and the D1 write -------------------------------------------
    q = edo["query"]
    writer_card = None if q is None else q["card"]
    check("later_edo: the EDOPro D1 query requests and echoes QUERY_IS_PUBLIC",
          q is not None and bool(int(q["flags_requested"], 16) & C.QUERY_IS_PUBLIC)
          and q["has_query_is_public"], q, soft_check=True)
    check("later_edo: EDOPro's D1 query evaluates the writer's public condition",
          writer_card is not None and writer_card["public"] is True
          and writer_card["code"] == A_WRITE and writer_card["position"] == POS_FACEDOWN,
          writer_card, soft_check=True)
    probe_on = edo_probe_on["reader"]
    probe_off = edo_probe_off["reader"]
    probe_on_public = None if probe_on is None or probe_on["card"] is None else probe_on["card"]["public"]
    probe_off_public = None if probe_off is None or probe_off["card"] is None else probe_off["card"]["public"]
    write_reached = bool(probe_on_public and not probe_off_public)
    check("later_edo: the D1 write reaches EDOPro's Lua state (flag probe flips with the query)",
          write_reached, {"probe_on": probe_on_public, "probe_off": probe_off_public},
          soft_check=True)
    mc_probe_on = (out["arms"]["reader_write_on"]["reader"] or {}).get("rows") or []
    mc_probe_off = (out["arms"]["reader_write_off"]["reader"] or {}).get("rows") or []
    check("later_edo: the same write probe flips on the MyCard witness and not with the probe off",
          bool(mc_probe_on) and mc_probe_on[0]["public"] and bool(mc_probe_off)
          and not mc_probe_off[0]["public"], {"on": mc_probe_on, "off": mc_probe_off},
          soft_check=True)

    # --- the later legal action -----------------------------------------------------------------
    def codes(arm: dict) -> list[int]:
        return [o["code"] for o in arm["d2_options"]]

    all_key = {tag: out["arms"][tag] for tag in ("oracle", "witness_off", "witness_on", "edo")}
    option_diff = first_option_difference({tag: arms["d2_options"] for tag, arms in all_key.items()})
    out["first_option_difference"] = option_diff
    check("later_edo: EDOPro offers the reader at D2 after the D1 query and starter action",
          codes(edo) == [LATER], edo["d2_options"], soft_check=True)
    check("later_edo: the fresh EDOPro no-D1-query control offers no such action",
          codes(edo_no_query) == [], edo_no_query["d2_options"])
    check("later_edo: the EDOPro evaluated-positive no-write control offers no such action",
          codes(edo_no_write) == [], edo_no_write["d2_options"])
    check("later_edo: the direct-flag support control offers the reader with no public query",
          codes(edo_setflag) == [LATER], edo_setflag["d2_options"], soft_check=True)
    check("later_edo: witness-on agrees with EDOPro on the D2 list; oracle and witness-off do not",
          codes(edo) == codes(witness_on) == [LATER] and codes(oracle) == [] and codes(witness_off) == [],
          {"edo": codes(edo), "witness_on": codes(witness_on), "oracle": codes(oracle),
           "witness_off": codes(witness_off)}, soft_check=True)
    check("later_edo: the first normalized option difference is index 0, only after the D1 evaluation",
          option_diff is not None and option_diff["index"] == 0
          and option_diff["codes"] == [None, None, LATER, LATER], option_diff, soft_check=True)

    # --- normalized identities: only the intended differences -----------------------------------
    normalized = {tag: _normalized_arm(arm) for tag, arm in out["arms"].items()}
    diffs = {"witness_on_vs_edo": _normalized_diff(normalized["witness_on"], normalized["edo"]),
             "witness_off_vs_edo": _normalized_diff(normalized["witness_off"], normalized["edo"]),
             "oracle_vs_edo": _normalized_diff(normalized["oracle"], normalized["edo"]),
             "witness_on_vs_witness_off": _normalized_diff(normalized["witness_on"],
                                                           normalized["witness_off"])}
    out["comparison"] = {
        "normalized": {tag: normalized[tag] for tag in ("oracle", "witness_off", "witness_on",
                                                        "edo", "edo_probe_on", "edo_probe_off")},
        "differences": diffs,
        "intended_differences": out["expected"]["intended_differences"],
        "validated": ["D1 activate list", "starter semantic index", "D1 writer row identity/public/status",
                      "D2 activate list", "write-probe public bit", "EDOPro log diagnostics"],
    }
    check("later_edo: witness-on and EDOPro have no normalized difference beyond the intended ones",
          diffs["witness_on_vs_edo"] == [], diffs["witness_on_vs_edo"], soft_check=True)
    check("later_edo: witness-off differs from EDOPro only in the D2 list",
          diffs["witness_off_vs_edo"] == ["d2"], diffs["witness_off_vs_edo"], soft_check=True)
    wn_rows = (witness_on["query"] or {}).get("rows") or []
    wn_writer = None if not wn_rows else {
        "code": normalized["witness_on"]["writer"]["code"], "controller": wn_rows[0]["controller"],
        "location": wn_rows[0]["loc"], "sequence": wn_rows[0]["zone"],
        "position": wn_rows[0]["position"], "status": wn_rows[0]["status"],
        "public": wn_rows[0]["public"]}
    edo_writer = edo["query"]["card"]
    out["comparison"]["writer_values"] = {"witness_on": wn_writer, "edo": edo_writer}
    check("later_edo: the writer row values agree across witness-on and EDOPro",
          wn_writer is not None and edo_writer is not None and wn_writer == edo_writer,
          out["comparison"]["writer_values"], soft_check=True)

    # --- the stored MyCard evidence is reproduced, not overwritten -------------------------------
    stored_path = LATER_EVIDENCE / "evidence.json"
    stored = json.loads(stored_path.read_text()) if stored_path.exists() else None
    replay = {}
    for tag, arm in out["arms"].items():
        if tag in out["arms"] and stored is not None and tag in stored.get("arms", {}):
            replay[tag] = {"matches": _arm_projection(arm) == _arm_projection(stored["arms"][tag]),
                           "stored": _arm_projection(stored["arms"][tag]),
                           "rerun": _arm_projection(arm)}
    out["mycard_replay"] = {"source": str(stored_path.relative_to(ROOT)), "arms": replay,
                            "matches": bool(replay) and all(v["matches"] for v in replay.values()),
                            "evidence_sha256_before": evidence_before.get(str(stored_path.relative_to(ROOT)))}
    check("later_edo: the re-run MyCard controls reproduce the stored later-action evidence",
          out["mycard_replay"]["matches"], {k: v["matches"] for k, v in replay.items()})

    evidence_after = _evidence_hashes()
    out["evidence_after"] = evidence_after
    check("later_edo: the earlier synthetic evidence files are unchanged",
          evidence_before == evidence_after, {"before": evidence_before, "after": evidence_after})

    # --- classification and status ---------------------------------------------------------------
    d2_offer = codes(edo)
    if any(v != "reached" for v in windows.values()):
        observation = "unavailable"
    elif d2_offer == [LATER]:
        observation = "offered"
    else:
        observation = "real_empty"
    reason = None
    if missing:
        reason = "fixture_script_missing"
    elif observation == "unavailable":
        reason = "activation_window_unavailable"
    elif not (writer_card and writer_card["public"] is True):
        reason = "d1_write_not_established"
    elif codes(edo_setflag) != [LATER]:
        reason = "reader_activation_path_not_supported"
    elif observation == "real_empty":
        reason = "real_empty_list_after_established_write"
    out["classification"] = {
        "fixture_support": "supported" if not missing else "missing_script",
        "missing": missing, "d2_observation": observation, "write_reached": write_reached,
        "support_control": "reader_offered_after_direct_flag" if codes(edo_setflag) == [LATER]
        else "not_observed",
        "reason": reason,
    }

    hard_failed = [c for c in out["checks"] if not c["pass"] and c["name"] not in soft]
    soft_failed = [c for c in out["checks"] if not c["pass"] and c["name"] in soft]
    if hard_failed:
        out["status"] = "failed"
    elif soft_failed:
        out["status"] = "inconclusive"
    else:
        out["status"] = "pass"
    out["ok"] = out["status"] == "pass"
    if out["status"] == "inconclusive":
        out["inconclusive"] = out["classification"]

    out["provenance"] = {
        "pins": pins,
        "witness_core": {"sha256": core_sha, "expected": WITNESS_CORE_SHA256},
        "witness_native": {"sha256": native_sha, "expected": WITNESS_NATIVE_SHA256},
        "edo_core": {"path": str(EDO_CORE.relative_to(ROOT)), "sha256": edo_sha,
                     "expected": EDO_CORE_SHA256, "source_rev": pins["edo_core"]["source_rev"]},
        "fixture_scripts": {name: support[name]["sha256"] for name in EDO_FIXTURE_SCRIPTS},
        "support_scripts": {
            "mycard": {name: _sha256(MC / "scripts" / name) for name in ("constant.lua", "utility.lua")},
            "edopro": {name: _sha256(ROOT / "third_party/CardScripts" / name)
                       for name in ("constant.lua", "utility.lua")},
        },
        "query": {"mycard_flags": hex(H.LEGACY_FLAGS), "edopro_flags": hex(Q.CARD_FLAGS),
                  "edopro_echoed_has_public": edo["query"]["has_query_is_public"]},
        "d1_target": "controller 0, LOCATION_HAND, sequence 0",
        "starter_response": "(index << 16) | 5, index 0",
        "seed": 0x1234,
        "edo_trace_sha": {tag: out["arms"][tag]["trace_sha"]
                          for tag in ("edo", "edo_no_query", "edo_no_write", "edo_setflag")},
    }
    out["gates"] = {
        "release": "NO release contract; no code, patch, contract or ADR change",
        "observation_gate": "UNCHANGED; no corpus, split, S2 quota or checkpoint touched",
        "throughput": "NOT measured; this is a bounded test-only witness",
        "corpora": "none", "rentals": "none", "training": "none", "provider": "none", "phone": "none",
        "evidence": "new directory only; earlier synthetic evidence hashed before and after",
    }
    out["numbers"] = {"checks": len(out["checks"]),
                      "failed": sum(1 for c in out["checks"] if not c["pass"]),
                      "mycard_duels": w.duel_count - before_duels,
                      "edo_duels": sum(1 for a in out["arms"].values() if a["arm"] == "edo"),
                      "edo_trace_len": edo["trace_len"],
                      "witness_stats": w.stats()}
    return out


# ---------------------------------------------------------------------------------------------
# Real-card boundary fixture: Nebula Dragon at the first activation chain response
# ---------------------------------------------------------------------------------------------


def _legacy_faceup(position: int | None) -> bool | None:
    """The `POS_FACEUP` bit of one packed legacy `QUERY_POSITION` value."""
    if position is None:
        return None
    return bool(((position >> 24) & 0xFF) & POS_FACEUP)


def _trace_list_difference(a: list[dict], b: list[dict]) -> dict | None:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return {"step": i, "a": a[i], "b": b[i]}
    if len(a) != len(b):
        return {"step": min(len(a), len(b)), "a_len": len(a), "b_len": len(b)}
    return None


def _nebula_query_witness(d: WDuel, seq: int, enabled: bool) -> dict:
    q = d.query_card(H.LOCATION_HAND, seq, enabled=enabled)
    return {
        "ret": q["ret"], "sha": q["sha"], "bytes": q["bytes"].hex(), "rows": q["rows"],
        "diagnostics": {
            "rows": int(d.w.lib.public_witness_count()),
            "dropped": int(d.w.lib.public_witness_dropped()),
            "errors": int(d.w.lib.public_witness_error_count()),
            "chain_null": int(d.w.lib.public_witness_chain_null_count()),
        },
    }


def _nebula_query_oracle(d: ODuel, seq: int) -> dict:
    q = d.query_card(H.LOCATION_HAND, seq)
    return {"ret": q["ret"], "sha": q["sha"], "bytes": q["bytes"].hex(), "rows": [],
            "diagnostics": None}


def _nebula_place_response(data: bytes) -> bytes | None:
    """Answer a SELECT_PLACE for a monster with the first free MZONE in the offered mask.

    The engine sends `MSG_SELECT_PLACE` for the two hand Special Summons after the chain
    resolves. `playerop.cpp::select_place` treats the zero bits of the u32 mask as allowed; the
    generic fixture answer places a Set Spell/Trap, which is a SZONE and would be a RETRY here.
    """
    if not data or data[0] != 18 or len(data) < 7:
        return None
    player = data[1]
    flag = struct.unpack_from("<I", data, 3)[0]
    for seq in range(7):
        bit = seq + (0 if player == 0 else 16)
        if not (flag & (1 << bit)):
            return bytes([player, H.LOCATION_MZONE, seq])
    return None


def _nebula_to_idle(d, max_steps: int = 2000) -> bytes:
    """Drive the post-chain continuation to the next idle command with monster place answers."""
    for _ in range(max_steps):
        res, data = d.process()
        if not data:
            if res & H.P_END:
                raise AssertionError("duel ended before the next idle command")
            continue
        if data[0] == H.MSG_RETRY:
            raise AssertionError(f"core answered RETRY with {data.hex()}")
        if data[0] == H.MSG_SELECT_IDLECMD:
            return data
        answer = _nebula_place_response(data) or P._answer(data)
        if answer is None:
            if not (res & H.P_WAITING):
                continue
            raise AssertionError(f"no response for message {data[0]}")
        d.respond(answer)
    raise AssertionError("did not reach the next idle command")


def _nebula_arm(d, *, witness: bool, enabled: bool = True) -> dict:
    """One fresh duel driven to the activation chain response with an identical call schedule."""
    out = {
        "arm": "witness" if witness else "oracle", "query_enabled": enabled if witness else None,
        "seed": 0x1234, "hand": [NEBULA, NEBULA_TARGET], "opponent_hand": [CHAIN_OPTION],
        "window": "unavailable", "window_detail": None, "trace_prefix": None,
        "trace_suffix": None,
    }
    if witness:
        query = lambda seq: _nebula_query_witness(d, seq, enabled)
    else:
        query = lambda seq: _nebula_query_oracle(d, seq)
    idle1 = d.drive_to("idle")
    out["idle1"] = {"sha": H.sha256_bytes(idle1), "options": idle_activate_list(idle1)}
    # Pre-activation negative control: the same two-row query schedule before any card is public.
    out["query_baseline_handler"] = query(0)
    out["query_baseline_target"] = query(1)
    idx = P_idle_index(idle1, NEBULA)
    if idx is None:
        out["window_detail"] = "Nebula Dragon is not in the first idle activate list"
        return out
    out["activation_index"] = idx
    activation = struct.pack("<i", (idx << 16) | 5)
    out["activation_response"] = activation.hex()
    d.respond(activation)
    chain = None
    target = None
    for _ in range(2000):
        res, data = d.process()
        if not data:
            if res & H.P_END:
                out["window_detail"] = "duel ended before the activation chain response"
                return out
            continue
        msg = data[0]
        if msg == H.MSG_RETRY:
            out["window_detail"] = "core answered RETRY"
            return out
        if msg == H.MSG_SELECT_CARD and target is None:
            parsed = P.parse_select(data)
            codes = [row["code"] for row in parsed["select"]]
            target = {"sha": H.sha256_bytes(data), "codes": codes}
            out["target_select"] = target
            if NEBULA_TARGET not in codes:
                out["window_detail"] = f"the compatible Dragon is not offered: {codes}"
                return out
            pick = codes.index(NEBULA_TARGET)
            target["selected_index"] = pick
            d.respond(bytes([1, pick]))
            continue
        if msg == H.MSG_SELECT_CHAIN:
            chain = data
            break
        answer = P._answer(data)
        if answer is None:
            if not (res & H.P_WAITING):
                continue
            out["window_detail"] = f"no canned response for message {msg}"
            return out
        d.respond(answer)
    if chain is None:
        out["window_detail"] = "no SELECT_CHAIN after the activation"
        return out
    out["window"] = "reached"
    decoded = select_chain_options(chain)
    out["chain"] = {"sha": H.sha256_bytes(chain), "bytes": chain.hex(), **decoded}
    out["trace_prefix"] = list(d.trace)
    out["query_handler"] = query(0)
    out["query_target"] = query(1)
    chain_response = struct.pack("<i", -1)
    out["chain_response"] = chain_response.hex()
    d.respond(chain_response)
    try:
        next_idle = _nebula_to_idle(d)
        out["next_idle"] = {"sha": H.sha256_bytes(next_idle),
                            "options": idle_activate_list(next_idle)}
    except AssertionError as exc:
        out["window_detail"] = f"continuation: {exc}"
        out["next_idle"] = None
    out["trace_suffix"] = list(d.trace[len(out["trace_prefix"]):])
    return out


def _respect_play_arm(d, *, witness: bool, enabled: bool = True) -> dict:
    """One fresh duel: a Set Respect Play is activated, resolves, and its hand row is queried."""
    out = {"arm": "witness" if witness else "oracle", "query_enabled": enabled if witness else None,
           "seed": 0x1234, "hand": [FILLER], "szone": [[RESPECT_PLAY, POS_FACEDOWN]],
           "window": "unavailable", "window_detail": None}
    if witness:
        query = lambda seq: _nebula_query_witness(d, seq, enabled)
    else:
        query = lambda seq: _nebula_query_oracle(d, seq)
    idle1 = d.drive_to("idle")
    out["idle1"] = {"sha": H.sha256_bytes(idle1), "options": idle_activate_list(idle1)}
    out["query_baseline"] = query(0)
    idx = P_idle_index(idle1, RESPECT_PLAY)
    if idx is None:
        out["window_detail"] = "Respect Play is not in the first idle activate list"
        return out
    out["activation_index"] = idx
    activation = struct.pack("<i", (idx << 16) | 5)
    out["activation_response"] = activation.hex()
    d.respond(activation)
    out["trace_prefix"] = list(d.trace)
    try:
        next_idle = _nebula_to_idle(d)
    except AssertionError as exc:
        out["window_detail"] = f"continuation: {exc}"
        return out
    out["window"] = "reached"
    out["next_idle"] = {"sha": H.sha256_bytes(next_idle), "options": idle_activate_list(next_idle)}
    out["trace_suffix"] = list(d.trace[len(out["trace_prefix"]):])
    out["query"] = query(0)
    return out


def run_respect_play_boundary(build: Path, cards: dict[int, tuple] | None = None) -> dict:
    """The complementary materialized-path control: Respect Play after a genuine activation.

    The pinned `c8951260.lua` field effect makes the turn player's hand public while the trap is
    face-up in the SZONE. The trap is pre-placed as a Set card, activated at the first idle, and
    resolves. The hand row must then be stored face-up at the next idle; the witness takes the
    face-up short circuit. This is a validation of the materialized path, not a divergence.
    """
    cards = cards or card_data()
    w = witness_for(build, cards)
    out: dict = {"ok": True, "status": "pass", "outcome": None, "checks": [], "arms": {},
                 "issues": [], "measurement": {}}

    def check(name: str, cond: bool, detail=None) -> None:
        out["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
        if not cond:
            out["ok"] = False
            out["issues"].append(f"{name}: {detail}")

    def run_arm(factory, **kwargs) -> dict:
        d = factory()
        try:
            return _respect_play_arm(d, **kwargs)
        finally:
            d.close()

    out["arms"]["oracle"] = run_arm(
        lambda: ODuel(cards, hand=[FILLER], szone=[(RESPECT_PLAY, POS_FACEDOWN)]), witness=False)
    out["arms"]["witness_off"] = run_arm(
        lambda: w.new_duel(hand=[FILLER], szone=[(RESPECT_PLAY, POS_FACEDOWN)]),
        witness=True, enabled=False)
    out["arms"]["witness_on"] = run_arm(
        lambda: w.new_duel(hand=[FILLER], szone=[(RESPECT_PLAY, POS_FACEDOWN)]),
        witness=True, enabled=True)
    windows = {tag: arm["window"] for tag, arm in out["arms"].items()}
    check("respect_play: every arm reaches the post-resolution idle", all(
        value == "reached" for value in windows.values()), windows)
    if not all(value == "reached" for value in windows.values()):
        out["status"] = "inconclusive"
        out["inconclusive"] = {"windows": windows,
                               "detail": {t: a["window_detail"] for t, a in out["arms"].items()},
                               "reason": "the trap activation or its next idle is unavailable"}
        return out
    idle_shas = {tag: arm["idle1"]["sha"] for tag, arm in out["arms"].items()}
    idle_codes = {tag: [o["code"] for o in arm["idle1"]["options"]]
                  for tag, arm in out["arms"].items()}
    check("respect_play: the first idle command and its single activation are identical",
          len(set(idle_shas.values())) == 1
          and all(codes == [RESPECT_PLAY] for codes in idle_codes.values()), idle_codes)
    activation = {tag: arm.get("activation_response") for tag, arm in out["arms"].items()}
    check("respect_play: every arm submits the same genuine trap activation",
          len(set(activation.values())) == 1 and out["arms"]["oracle"]["activation_index"] == 0,
          activation)
    next_shas = {tag: arm["next_idle"]["sha"] for tag, arm in out["arms"].items()}
    check("respect_play: the post-resolution idle is identical in every arm",
          len(set(next_shas.values())) == 1, next_shas)
    on_rows = out["arms"]["witness_on"]["query"]["rows"] or []
    off_rows = out["arms"]["witness_off"]["query"]["rows"] or []
    base_rows = out["arms"]["witness_on"]["query_baseline"]["rows"] or []
    on_row = on_rows[0] if len(on_rows) == 1 else None
    base_row = base_rows[0] if len(base_rows) == 1 else None
    check("respect_play: the enabled query returns one row on the turn player's hand",
          len(on_rows) == 1 and on_row is not None and on_row["controller"] == 0
          and on_row["loc"] == H.LOCATION_HAND and on_row["zone"] == 0, on_rows)
    check("respect_play: the pre-activation hand row is face-down with the false branch",
          base_row is not None and not base_row["faceup"]
          and (base_row["position"] & POS_FACEUP) == 0
          and base_row["evaluated"] and not base_row["effect"], base_row)
    check("respect_play: the post-resolution row is stored face-up and short-circuits on faceup",
          on_row is not None and on_row["faceup"] and on_row["position"] == POS_FACEUP
          and not on_row["evaluated"] and not on_row["effect"], on_row)
    check("respect_play: the disabled query returns no row",
          len(off_rows) == 0, off_rows)
    oracle_after = out["arms"]["oracle"]["query"]
    oracle_before = out["arms"]["oracle"]["query_baseline"]
    after_pos = _legacy_position({"bytes": bytes.fromhex(oracle_after["bytes"])})
    before_pos = _legacy_position({"bytes": bytes.fromhex(oracle_before["bytes"])})
    out["measurement"]["stored_position"] = {
        "pre_activation": {"oracle_query_position": before_pos,
                           "oracle_faceup": _legacy_faceup(before_pos)},
        "post_resolution": {"oracle_query_position": after_pos,
                            "oracle_faceup": _legacy_faceup(after_pos),
                            "witness_on_row_position": None if on_row is None else on_row["position"],
                            "witness_on_row_faceup": None if on_row is None else on_row["faceup"]},
    }
    check("respect_play: the ordinary oracle stores the hand face-up after resolution",
          _legacy_faceup(before_pos) is False and _legacy_faceup(after_pos) is True,
          out["measurement"]["stored_position"])
    diffs = {
        "baseline_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query_baseline"], out["arms"]["witness_off"]["query_baseline"]),
        "after_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query"], out["arms"]["witness_off"]["query"]),
        "baseline_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query_baseline"], out["arms"]["witness_off"]["query_baseline"]),
        "after_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query"], out["arms"]["witness_off"]["query"]),
    }
    out["measurement"]["legacy_bytes"] = diffs
    check("respect_play: oracle and both witnesses return identical legacy bytes",
          all(value is None for value in diffs.values()), diffs)
    on_diag = out["arms"]["witness_on"]["query"]["diagnostics"]
    off_diag = out["arms"]["witness_off"]["query"]["diagnostics"]
    out["measurement"]["diagnostics"] = {"on": on_diag, "off": off_diag}
    check("respect_play: the enabled query has one row and no error; the disabled has none",
          on_diag["rows"] == 1 and on_diag["errors"] == 0 and on_diag["dropped"] == 0
          and off_diag["rows"] == 0 and off_diag["errors"] == 0, out["measurement"]["diagnostics"])
    suffix = {
        "oracle_vs_witness_off": _trace_list_difference(out["arms"]["oracle"]["trace_suffix"],
                                                        out["arms"]["witness_off"]["trace_suffix"]),
        "witness_on_vs_witness_off": _trace_list_difference(
            out["arms"]["witness_on"]["trace_suffix"], out["arms"]["witness_off"]["trace_suffix"]),
    }
    out["measurement"]["trace_differences"] = suffix
    check("respect_play: the resolution trace is identical across oracle and witness-off",
          suffix["oracle_vs_witness_off"] is None, suffix["oracle_vs_witness_off"])
    check("respect_play: the enabled shadow leaves the resolution trace unchanged",
          suffix["witness_on_vs_witness_off"] is None, suffix["witness_on_vs_witness_off"])
    if not out["ok"]:
        out["status"] = "failed"
    else:
        out["outcome"] = "materialized"
    out["numbers"] = {"checks": len(out["checks"]),
                      "failed": sum(1 for c in out["checks"] if not c["pass"]),
                      "duels": w.duel_count}
    return out


def run_nebula_boundary(build: Path, cards: dict[int, tuple] | None = None) -> dict:
    """The MyCard-only Nebula Dragon stored-vs-live boundary at its activation chain response.

    The pinned 2026-08-15 bundle's `c51786039.lua` (blob `68a4f6db...`) is served to every arm.
    Nebula Dragon's target procedure selects one other level-8 Dragon in hand, confirms it, and
    registers an unconditional single `EFFECT_PUBLIC` on that selected card with `RESET_CHAIN`.
    The opponent holds the pinned `c23434538.lua` (Maxx "C") so a real `SELECT_CHAIN` is emitted;
    all arms submit the same activation, target-selection and `-1` chain responses.

    A valid fixture reads, at that chain response, a stored face-down position on the selected
    hand row while the enabled witness reaches the `EFFECT_PUBLIC` branch on that same row. The
    activating card's own row is the chain short circuit and is recorded as the contrast. This is
    one MyCard registration; it makes no EDOPro-equivalence, corpus-wide or projection claim.
    """
    cards = cards or card_data()
    pins = verify_pins()
    bundle = bundle_pins()
    core_sha = _sha256(build / "libocgcore.so")
    native_sha = _sha256(build / "libwitness_native.so")
    w = witness_for(build, cards)
    out: dict = {"ok": True, "status": "pass", "outcome": None, "checks": [], "arms": {},
                 "issues": [], "pins": pins, "bundle_pins": bundle, "measurement": {},
                 "expected": {
                     "card": "Nebula Dragon (51786039), MyCard-only at the 2026-08-15 bundle",
                     "script": {"name": NEBULA_SCRIPT, "blob": NEBULA_SCRIPT_BLOB},
                     "target": "Blue-Eyes White Dragon (89631139) in the same hand",
                     "chain_option": "Maxx \"C\" (23434538) in the opponent's hand",
                     "window": "the first SELECT_CHAIN after Nebula Dragon's hand ignition",
                     "queries": "query_card(HAND, 0) then query_card(HAND, 1), LEGACY_FLAGS, cache 0",
                     "response": "-1 (decline the offered chain link), then the next idle command",
                     "source_expectation": "selected row: stored face-down, evaluated=1, effect=1, "
                                           "chain=0; handler row: chain=1, evaluated=0",
                 }}

    def check(name: str, cond: bool, detail=None) -> None:
        out["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
        if not cond:
            out["ok"] = False
            out["issues"].append(f"{name}: {detail}")

    check("nebula: the witness core and native helper are the pinned artifacts",
          core_sha == WITNESS_CORE_SHA256 and native_sha == WITNESS_NATIVE_SHA256,
          {"core": core_sha, "native": native_sha,
           "core_expected": WITNESS_CORE_SHA256, "native_expected": WITNESS_NATIVE_SHA256})
    check("nebula: the named 2026-08-15 bundle, its card scripts and its as-of CDB are pinned",
          bundle["scripts"][NEBULA_SCRIPT]["blob"] == NEBULA_SCRIPT_BLOB
          and bundle["scripts"][NEBULA_SCRIPT]["sha256"] == hashlib.sha256(
              bundle_script(NEBULA_SCRIPT)).hexdigest()
          and bundle["cdb"]["git_blob"] is not None, bundle)

    def run_arm(factory, **kwargs) -> dict:
        d = factory()
        try:
            return _nebula_arm(d, **kwargs)
        finally:
            d.close()

    out["arms"]["oracle"] = run_arm(
        lambda: ODuel(cards, hand=[NEBULA, NEBULA_TARGET], opponent_hand=[CHAIN_OPTION]),
        witness=False)
    out["arms"]["witness_off"] = run_arm(
        lambda: w.new_duel(hand=[NEBULA, NEBULA_TARGET], opponent_hand=[CHAIN_OPTION]),
        witness=True, enabled=False)
    out["arms"]["witness_on"] = run_arm(
        lambda: w.new_duel(hand=[NEBULA, NEBULA_TARGET], opponent_hand=[CHAIN_OPTION]),
        witness=True, enabled=True)

    # The reviewed complementary materialized path: Respect Play after a genuine activation.
    out["respect_play"] = run_respect_play_boundary(build, cards)
    out["checks"].extend(out["respect_play"]["checks"])
    out["issues"].extend(out["respect_play"]["issues"])
    out["ok"] = out["ok"] and out["respect_play"]["ok"]

    windows = {tag: arm["window"] for tag, arm in out["arms"].items()}
    fixture_valid = all(value == "reached" for value in windows.values())
    check("nebula: every arm reaches the activation chain response", fixture_valid, windows)
    if not fixture_valid:
        out["status"] = "inconclusive"
        out["inconclusive"] = {
            "windows": windows,
            "detail": {tag: arm["window_detail"] for tag, arm in out["arms"].items()},
            "reason": "the activation chain window is unavailable",
        }
        out["numbers"] = {"checks": len(out["checks"]),
                          "failed": sum(1 for c in out["checks"] if not c["pass"]),
                          "duels": w.duel_count, "witness_stats": w.stats()}
        return out

    # Same first decision, target selection, chain message and response in every arm.
    idle_shas = {tag: arm["idle1"]["sha"] for tag, arm in out["arms"].items()}
    idle_codes = {tag: [o["code"] for o in arm["idle1"]["options"]]
                  for tag, arm in out["arms"].items()}
    check("nebula: the first idle command is identical in every arm",
          len(set(idle_shas.values())) == 1, idle_shas)
    check("nebula: the first idle activate list is exactly Nebula Dragon",
          all(codes == [NEBULA] for codes in idle_codes.values()), idle_codes)
    activation = {tag: arm.get("activation_response") for tag, arm in out["arms"].items()}
    check("nebula: every arm submits the same Nebula Dragon activation",
          len(set(activation.values())) == 1 and out["arms"]["oracle"]["activation_index"] == 0,
          activation)

    targets = {tag: arm.get("target_select") for tag, arm in out["arms"].items()}
    target_codes = {tag: (value or {}).get("codes") for tag, value in targets.items()}
    target_picks = {tag: (value or {}).get("selected_index") for tag, value in targets.items()}
    check("nebula: the target procedure offers the separate compatible Dragon",
          all(codes == [NEBULA_TARGET] for codes in target_codes.values()), target_codes)
    check("nebula: every arm selects the same target index",
          len(set(target_picks.values())) == 1 and target_picks["oracle"] == 0, target_picks)
    if not all(codes == [NEBULA_TARGET] for codes in target_codes.values()):
        fixture_valid = False

    chain_shas = {tag: arm["chain"]["sha"] for tag, arm in out["arms"].items()}
    chain_links = {tag: arm["chain"]["links"] for tag, arm in out["arms"].items()}
    check("nebula: the SELECT_CHAIN message is identical in every arm",
          len(set(chain_shas.values())) == 1, chain_shas)
    real_option = all(
        any(link["code"] == CHAIN_OPTION and link["controller"] == 1
            and link["location"] == H.LOCATION_HAND and not link["forced"] for link in links)
        for links in chain_links.values())
    check("nebula: the chain response offers the real opponent hand option", real_option,
          chain_links)
    if not real_option:
        fixture_valid = False
    check("nebula: every arm submits the same -1 chain response",
          len({arm.get("chain_response") for arm in out["arms"].values()}) == 1,
          {tag: arm.get("chain_response") for tag, arm in out["arms"].items()})

    # Row identity and the stored-vs-live boundary on the selected hand card.
    on_handler = (out["arms"]["witness_on"]["query_handler"]["rows"] or [])
    on_target = (out["arms"]["witness_on"]["query_target"]["rows"] or [])
    handler_row = on_handler[0] if len(on_handler) == 1 else None
    target_row = on_target[0] if len(on_target) == 1 else None
    check("nebula: the enabled query on the handler returns exactly one row",
          len(on_handler) == 1, on_handler)
    check("nebula: the enabled query on the selected Dragon returns exactly one row",
          len(on_target) == 1, on_target)
    check("nebula: the selected row is seat 0 and hand sequence 1",
          target_row is not None and target_row["controller"] == 0
          and target_row["loc"] == H.LOCATION_HAND and target_row["zone"] == 1, target_row)
    oracle_legacy = parse_legacy_records(
        bytes.fromhex(out["arms"]["oracle"]["query_target"]["bytes"]))
    check("nebula: the queried hand row is the selected Dragon and the handler row is Nebula",
          bool(oracle_legacy) and oracle_legacy[0]["code"] == NEBULA_TARGET
          and bool(parse_legacy_records(bytes.fromhex(
              out["arms"]["oracle"]["query_handler"]["bytes"])))
          and parse_legacy_records(bytes.fromhex(
              out["arms"]["oracle"]["query_handler"]["bytes"]))[0]["code"] == NEBULA,
          oracle_legacy)
    out["measurement"]["row_identity"] = {
        "witness_cardid": None if target_row is None else target_row["cardid"],
        "note": "the witness cardid is the runtime card id, not the passcode; the legacy record "
                "query selects the passcode by controller/location/sequence",
        "legacy_target": oracle_legacy,
    }
    check("nebula: the selected row is stored face-down (required for a valid divergence)",
          target_row is not None and not target_row["faceup"]
          and (target_row["position"] & POS_FACEUP) == 0, target_row)
    check("nebula: the selected row reaches the EFFECT_PUBLIC branch (required for a valid divergence)",
          target_row is not None and target_row["evaluated"] and target_row["effect"]
          and not target_row["faceup"] and not target_row["chain"], target_row)
    check("nebula: the activating card's contrast row is recorded",
          handler_row is not None and handler_row["controller"] == 0
          and handler_row["loc"] == H.LOCATION_HAND and handler_row["zone"] == 0, handler_row)
    observed_path = ("faceup_short_circuit" if target_row is not None and target_row["faceup"]
                     else "chain_short_circuit" if target_row is not None and target_row["chain"]
                     else "effect_branch" if target_row is not None and target_row["evaluated"]
                     else "unclassified")
    out["measurement"]["observed_path"] = observed_path
    out["measurement"]["handler_path"] = None if handler_row is None else {
        "faceup": handler_row["faceup"], "chain": handler_row["chain"],
        "evaluated": handler_row["evaluated"], "effect": handler_row["effect"],
        "position": handler_row["position"],
    }
    if not (target_row is not None and not target_row["faceup"]
            and (target_row["position"] & POS_FACEUP) == 0
            and target_row["evaluated"] and target_row["effect"]):
        fixture_valid = False

    # Pre-activation negative control: both hand rows are still stored face-down and the false
    # branch is reached (no EFFECT_PUBLIC has been registered on either card yet).
    base_handler = (out["arms"]["witness_on"]["query_baseline_handler"]["rows"] or [])
    base_target = (out["arms"]["witness_on"]["query_baseline_target"]["rows"] or [])
    base_handler_row = base_handler[0] if len(base_handler) == 1 else None
    base_target_row = base_target[0] if len(base_target) == 1 else None
    check("nebula: the pre-activation handler row is face-down and evaluates the false branch",
          base_handler_row is not None and not base_handler_row["faceup"]
          and (base_handler_row["position"] & POS_FACEUP) == 0
          and base_handler_row["evaluated"] and not base_handler_row["effect"], base_handler_row)
    check("nebula: the pre-activation selected row is face-down and evaluates the false branch",
          base_target_row is not None and not base_target_row["faceup"]
          and (base_target_row["position"] & POS_FACEUP) == 0
          and base_target_row["evaluated"] and not base_target_row["effect"], base_target_row)
    base_oracle_target = out["arms"]["oracle"]["query_baseline_target"]
    base_oracle_pos = _legacy_position({"bytes": bytes.fromhex(base_oracle_target["bytes"])})
    check("nebula: the pre-activation ordinary oracle stores the selected card face-down",
          _legacy_faceup(base_oracle_pos) is False, base_oracle_pos)

    # Baseline stored position read by the ordinary oracle and by the disabled witness at the
    # activation chain response (the positive window this fixture was meant to isolate).
    oracle_target = out["arms"]["oracle"]["query_target"]
    off_target = out["arms"]["witness_off"]["query_target"]
    oracle_pos = _legacy_position({"bytes": bytes.fromhex(oracle_target["bytes"])})
    off_pos = _legacy_position({"bytes": bytes.fromhex(off_target["bytes"])})
    out["measurement"]["stored_position"] = {
        "pre_activation": {
            "oracle_query_position": base_oracle_pos,
            "oracle_faceup": _legacy_faceup(base_oracle_pos),
            "witness_on_row_position": None if base_target_row is None else base_target_row["position"],
            "witness_on_row_faceup": None if base_target_row is None else base_target_row["faceup"],
            "witness_on_evaluated": None if base_target_row is None else base_target_row["evaluated"],
            "witness_on_effect": None if base_target_row is None else base_target_row["effect"],
        },
        "activation_chain_response": {
            "oracle_query_position": oracle_pos, "oracle_faceup": _legacy_faceup(oracle_pos),
            "witness_off_query_position": off_pos, "witness_off_faceup": _legacy_faceup(off_pos),
            "witness_on_row_position": None if target_row is None else target_row["position"],
            "witness_on_row_faceup": None if target_row is None else target_row["faceup"],
            "witness_on_evaluated": None if target_row is None else target_row["evaluated"],
            "witness_on_effect": None if target_row is None else target_row["effect"],
        },
    }
    check("nebula: the ordinary oracle stores the selected card face-down",
          _legacy_faceup(oracle_pos) is False, oracle_pos)
    check("nebula: the disabled witness reads the same stored face-down position",
          _legacy_faceup(off_pos) is False, off_pos)
    if _legacy_faceup(oracle_pos) is not False or _legacy_faceup(off_pos) is not False:
        fixture_valid = False

    # Same prefix, queries and response: only the shadow evaluation differs.
    prefix_diffs = {
        "oracle_vs_witness_off": _trace_list_difference(out["arms"]["oracle"]["trace_prefix"],
                                                        out["arms"]["witness_off"]["trace_prefix"]),
        "witness_on_vs_witness_off": _trace_list_difference(
            out["arms"]["witness_on"]["trace_prefix"], out["arms"]["witness_off"]["trace_prefix"]),
    }
    check("nebula: oracle and witness-off share the same process prefix",
          prefix_diffs["oracle_vs_witness_off"] is None, prefix_diffs["oracle_vs_witness_off"])
    check("nebula: the enabled shadow leaves the process prefix unchanged",
          prefix_diffs["witness_on_vs_witness_off"] is None, prefix_diffs["witness_on_vs_witness_off"])
    if prefix_diffs["oracle_vs_witness_off"] is not None:
        fixture_valid = False

    query_diffs = {
        "handler_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query_handler"], out["arms"]["witness_off"]["query_handler"]),
        "target_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query_target"], out["arms"]["witness_off"]["query_target"]),
        "handler_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query_handler"], out["arms"]["witness_off"]["query_handler"]),
        "target_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query_target"], out["arms"]["witness_off"]["query_target"]),
    }
    baseline_diffs = {
        "baseline_handler_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query_baseline_handler"],
            out["arms"]["witness_off"]["query_baseline_handler"]),
        "baseline_target_oracle_vs_off": _query_divergence(
            out["arms"]["oracle"]["query_baseline_target"],
            out["arms"]["witness_off"]["query_baseline_target"]),
        "baseline_handler_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query_baseline_handler"],
            out["arms"]["witness_off"]["query_baseline_handler"]),
        "baseline_target_on_vs_off": _query_divergence(
            out["arms"]["witness_on"]["query_baseline_target"],
            out["arms"]["witness_off"]["query_baseline_target"]),
    }
    out["measurement"]["legacy_bytes"] = {**baseline_diffs, **query_diffs}
    check("nebula: the pre-activation negative control has identical legacy bytes",
          all(value is None for value in baseline_diffs.values()), baseline_diffs)
    check("nebula: oracle and witness-off return identical legacy bytes on both rows",
          query_diffs["handler_oracle_vs_off"] is None
          and query_diffs["target_oracle_vs_off"] is None, query_diffs)
    check("nebula: the enabled evaluation leaves both queried legacy records unchanged",
          query_diffs["handler_on_vs_off"] is None and query_diffs["target_on_vs_off"] is None,
          query_diffs)
    if (query_diffs["handler_oracle_vs_off"] is not None
            or query_diffs["target_oracle_vs_off"] is not None):
        fixture_valid = False

    # Diagnostics: one row per enabled query, none when disabled, no errors or drops.
    diag = {
        "on_handler": out["arms"]["witness_on"]["query_handler"]["diagnostics"],
        "on_target": out["arms"]["witness_on"]["query_target"]["diagnostics"],
        "off_handler": out["arms"]["witness_off"]["query_handler"]["diagnostics"],
        "off_target": out["arms"]["witness_off"]["query_target"]["diagnostics"],
    }
    out["measurement"]["diagnostics"] = diag
    check("nebula: the enabled queries produce one row each with no drop, error or chain null",
          diag["on_handler"]["rows"] == 1 and diag["on_target"]["rows"] == 1
          and all(value["dropped"] == 0 and value["errors"] == 0 and value["chain_null"] == 0
                  for value in diag.values()), diag)
    check("nebula: the disabled queries produce no row and no error",
          diag["off_handler"]["rows"] == 0 and diag["off_target"]["rows"] == 0
          and diag["off_handler"]["errors"] == 0 and diag["off_target"]["errors"] == 0, diag)

    # Legacy continuation through the one common next response.
    next_shas = {tag: (arm.get("next_idle") or {}).get("sha") for tag, arm in out["arms"].items()}
    next_lists = {tag: (arm.get("next_idle") or {}).get("options")
                  for tag, arm in out["arms"].items()}
    suffix_diffs = {
        "oracle_vs_witness_off": _trace_list_difference(out["arms"]["oracle"]["trace_suffix"],
                                                        out["arms"]["witness_off"]["trace_suffix"]),
        "witness_on_vs_witness_off": _trace_list_difference(
            out["arms"]["witness_on"]["trace_suffix"], out["arms"]["witness_off"]["trace_suffix"]),
    }
    out["measurement"]["continuation"] = {
        "next_idle_sha": next_shas, "next_idle_options": next_lists, "trace_differences": suffix_diffs,
    }
    check("nebula: every arm reaches the same next idle command after the common response",
          len(set(next_shas.values())) == 1 and None not in next_shas.values(), next_shas)
    check("nebula: oracle and witness-off continuations are identical",
          suffix_diffs["oracle_vs_witness_off"] is None, suffix_diffs["oracle_vs_witness_off"])
    out["measurement"]["continuation_changed"] = suffix_diffs["witness_on_vs_witness_off"] is not None
    out["measurement"]["branch_exercised"] = bool(
        target_row is not None and target_row["evaluated"] and target_row["effect"])
    out["measurement"]["stored_face_down"] = _legacy_faceup(oracle_pos) is False
    out["measurement"]["stored_vs_live"] = {
        "pre_activation": {
            "stored_faceup": _legacy_faceup(base_oracle_pos),
            "witness_evaluated": None if base_target_row is None else base_target_row["evaluated"],
            "witness_effect": None if base_target_row is None else base_target_row["effect"],
            "agree": _legacy_faceup(base_oracle_pos) is False and base_target_row is not None
                     and base_target_row["evaluated"] and not base_target_row["effect"],
        },
        "activation_chain_response": {
            "stored_faceup": _legacy_faceup(oracle_pos),
            "witness_evaluated": None if target_row is None else target_row["evaluated"],
            "witness_effect": None if target_row is None else target_row["effect"],
            "short_circuit": observed_path,
            "note": "the stored face-up position was written by refresh_hand_public_status() from "
                    "the live EFFECT_PUBLIC predicate before the chain response; the witness does "
                    "not re-evaluate it at this decision",
        },
        "diverges_at_a_legal_decision": False,
        "branch_exercised": out["measurement"]["branch_exercised"],
    }

    if not fixture_valid:
        out["status"] = "inconclusive"
        invalid = []
        if observed_path == "faceup_short_circuit":
            invalid.append("face_up_refresh_before_activation_chain_response")
        if not out["measurement"]["stored_face_down"]:
            invalid.append("stored_position_not_face_down")
        if not out["measurement"]["branch_exercised"]:
            invalid.append("effect_public_branch_not_reached")
        out["inconclusive"] = {
            "windows": windows,
            "reason": invalid or ["the fixture did not establish the measured row"],
            "explanation": (
                "field::add_chain step 9 runs adjust_all() before process_quick_effect emits "
                "SELECT_CHAIN; refresh_hand_public_status() therefore writes POS_FACEUP on the "
                "selected hand card before the first activation chain response. The stored position "
                "and the live predicate already agree there, so the requested stored-face-down, "
                "EFFECT_PUBLIC branch is not reached at a legal client decision."
                if observed_path == "faceup_short_circuit" else None),
            "detail": out["issues"],
        }
    elif not out["ok"]:
        out["status"] = "failed"
    else:
        out["outcome"] = ("reached_changed" if out["measurement"]["continuation_changed"]
                          else "reached_unchanged")
    out["numbers"] = {"checks": len(out["checks"]),
                      "failed": sum(1 for c in out["checks"] if not c["pass"]),
                      "duels": w.duel_count, "witness_stats": w.stats()}
    return out


def run_cases(build: Path, cards: dict[int, tuple] | None = None) -> dict:
    cards = cards or card_data()
    w = witness_for(build, cards)
    out: dict = {"ok": True, "checks": [], "cases": {}, "arms": {}, "issues": [], "numbers": {}}

    def check(name: str, cond: bool, detail=None) -> None:
        out["checks"].append({"name": name, "pass": bool(cond), "detail": detail})
        if not cond:
            out["ok"] = False
            out["issues"].append(f"{name}: {detail}")

    stats = w.stats()
    out["numbers"]["native"] = stats
    check("native callback boundary: C-only readers and handler installed before any duel",
          stats["frozen"]
          and _mapped("libwitness_native.so", int(stats["script_reader"], 16))
          and _mapped("libwitness_native.so", int(stats["card_reader"], 16))
          and _mapped("libocgcore.so", int(stats["message_handler"], 16)),
          stats)

    # --- A1: earlier card's condition writes a flag / effect id, later card reads it ----------
    for tag, writer, reader in (("flag", A_WRITE, B_FLAG), ("id", A_WRITE, B_ID)):
        on = _mc_query(w, hand=[writer, reader], arm=True)
        ctl = _mc_query(w, hand=[A_CONTROL, reader], arm=True)
        rows_on, rows_ctl = _rows_by(on["rows"], H.LOCATION_HAND), _rows_by(ctl["rows"], H.LOCATION_HAND)
        out["cases"][f"a_{tag}"] = {"on": on["rows"], "control": ctl["rows"],
                                    "sha_on": on["sha"], "sha_control": ctl["sha"]}
        check(f"a_{tag}: earlier card is public in both arms",
              rows_on[0]["public"] and rows_ctl[0]["public"], (rows_on[0], rows_ctl[0]))
        check(f"a_{tag}: later card changes with the write", rows_on[1]["public"] and not rows_ctl[1]["public"],
              {"write": rows_on[1]["public"], "control": rows_ctl[1]["public"]})
        check(f"a_{tag}: write is visible as effect-id movement",
              rows_on[0]["field_id_delta"] > 0 and rows_ctl[0]["field_id_delta"] == 0,
              {"write": rows_on[0]["field_id_delta"], "control": rows_ctl[0]["field_id_delta"]})
        # oracle vs shadow-off legacy bytes
        qo = _oracle_query(cards, hand=[writer, reader], arm=True)
        qoff = _mc_query(w, hand=[writer, reader], arm=True, enabled=False)
        div = first_divergence(qo, qoff)
        check(f"a_{tag}: oracle vs witness-off old bytes", div is None, div)
        out["arms"][f"a_{tag}_oracle_off"] = {"divergence": div, "sha": qo["sha"]}
        # EDOPro on matched scripts
        edo = _edo_states(cards, hand=[writer, reader], arm=True)
        edo_ctl = _edo_states(cards, hand=[A_CONTROL, reader], arm=True)
        out["cases"][f"a_{tag}"]["edo"] = edo
        out["cases"][f"a_{tag}"]["edo_control"] = edo_ctl
        check(f"a_{tag}: EDOPro matches the shadow on both arms",
              [s["public"] for s in edo] == [rows_on[0]["public"], rows_on[1]["public"]]
              and [s["public"] for s in edo_ctl] == [rows_ctl[0]["public"], rows_ctl[1]["public"]],
              {"edo": edo, "edo_control": edo_ctl})
        # isolated per-card snapshots falsify a per-card design
        iso_b = _mc_query(w, hand=[writer, reader], arm=True, query=("card", H.LOCATION_HAND, 1))
        iso_off = _mc_query(w, hand=[writer, reader], arm=True, enabled=False,
                            query=("card", H.LOCATION_HAND, 1))
        out["arms"][f"a_{tag}_isolated_card"] = {
            "shadow": rows_on[1]["public"], "isolated": iso_b["rows"][0]["public"],
            "isolated_vs_disabled_old_bytes": first_divergence(iso_b, iso_off),
            "first_divergence": {"index": 1, "card": "later", "batch": rows_on[1]["public"],
                                 "isolated": iso_b["rows"][0]["public"]},
        }
        check(f"a_{tag}: per-card isolation diverges from the batch shadow (design falsified)",
              iso_b["rows"][0]["public"] != rows_on[1]["public"],
              {"isolated": iso_b["rows"][0]["public"], "batch": rows_on[1]["public"]})
        check(f"a_{tag}: isolated probe old bytes equal the disabled old bytes",
              first_divergence(iso_b, iso_off) is None, first_divergence(iso_b, iso_off))
        out["arms"][f"a_{tag}_on_off_old_bytes"] = first_divergence(on, qoff)

    # --- A2: write at decision 1, read at decision 2 -----------------------------------------
    q1, q2 = _mc_decision2(w, [A_WRITE, B_FLAG, STARTER], d1_enabled=True)
    i1, i2 = _mc_decision2(w, [A_WRITE, B_FLAG, STARTER], d1_enabled=False, d2_enabled=True)
    f1, f2 = _mc_decision2(w, [A_WRITE, B_FLAG, STARTER], d1_enabled=False, d2_enabled=False)
    c1, c2 = _mc_decision2(w, [A_CONTROL, B_FLAG, STARTER], d1_enabled=True)
    out["cases"]["decision2"] = {"d1": q1["rows"], "d2": q2["rows"], "isolated_d2": i2["rows"],
                                 "control_d2": c2["rows"],
                                 "old_d1_bytes": f1["sha"], "old_d2_bytes": f2["sha"]}
    check("decision2: decision-1 write is public and moves the effect id",
          q1["rows"][0]["public"] and q1["rows"][0]["field_id_delta"] > 0, q1["rows"][0])
    check("decision2: decision-2 read is public after the write",
          q2["rows"][0]["public"], q2["rows"][0])
    check("decision2: the write is read at the insertion point, not by a face-up refresh",
          q2["rows"][0]["evaluated"] and not q2["rows"][0]["faceup"], q2["rows"][0])
    check("decision2: no-write control stays false",
          not c2["rows"][0]["public"], c2["rows"][0])
    check("decision2: the same inputs with only the D1 shadow off stay false",
          not i2["rows"][0]["public"], i2["rows"][0])
    out["arms"]["decision2_within"] = {
        "card": "B_FLAG", "decision": 1, "d1_shadow_on": q1["rows"][0]["public"],
        "d1_shadow_off": None, "first_divergence": {"index": 0, "card": "B_FLAG",
                                                     "primary": q2["rows"][0]["public"],
                                                     "shadow_off": i2["rows"][0]["public"]},
    }
    out["arms"]["decision2_between"] = {
        "card": "B_FLAG", "primary_d2_public": q2["rows"][0]["public"],
        "isolated_d2_public": i2["rows"][0]["public"],
        "first_divergence": {"index": 0, "card": "B_FLAG", "primary": q2["rows"][0]["public"],
                             "isolated": i2["rows"][0]["public"]},
    }
    o1, o2 = _oracle_decision2(cards, [A_WRITE, B_FLAG, STARTER])
    out["arms"]["decision2_oracle_off"] = {
        "d1": first_divergence(o1, f1), "d2": first_divergence(o2, f2),
        "arm": "D1 shadow off / D2 shadow off",
    }
    check("decision2: oracle vs witness-off/off d1 old bytes",
          first_divergence(o1, f1) is None, first_divergence(o1, f1))
    check("decision2: oracle vs witness-off/off d2 old bytes",
          first_divergence(o2, f2) is None, first_divergence(o2, f2))
    out["arms"]["decision2_d1_off_d2_on"] = {
        "d1": first_divergence(q1, i1), "d2": first_divergence(q2, i2),
        "arm": "D1 shadow off / D2 shadow on (bit counterexample)",
    }
    out["arms"]["decision2_on_off"] = {"d1": first_divergence(q1, f1), "d2": first_divergence(q2, f2),
                                       "arm": "D1 on / D2 on vs D1 off / D2 off"}
    edo2 = _edo_decision2(cards, [A_WRITE, B_FLAG, STARTER], d1_query=True)
    edo2_iso = _edo_decision2(cards, [A_WRITE, B_FLAG, STARTER], d1_query=False)
    edo2_ctl = _edo_decision2(cards, [A_CONTROL, B_FLAG, STARTER], d1_query=True)
    out["cases"]["decision2"]["edo"] = edo2
    out["cases"]["decision2"]["edo_isolated"] = edo2_iso
    out["cases"]["decision2"]["edo_control"] = edo2_ctl
    check("decision2: EDOPro matches write / isolated / control",
          edo2["public"] and not edo2_iso["public"] and not edo2_ctl["public"],
          {"write": edo2, "isolated": edo2_iso, "control": edo2_ctl})

    # --- C: reveal before the public insertion point -----------------------------------------
    reveal = {}
    for tag, code, arm in (("write", REVEAL_WRITE, True), ("nowrite", REVEAL_NOWRITE, True),
                           ("only", REVEAL_ONLY, True), ("plain", FILLER, False)):
        q = _mc_query(w, mzone=[(code, POS_FACEDOWN_DEFENSE)], arm=arm,
                      query=("field", H.LOCATION_MZONE))
        row = _rows_by(q["rows"], H.LOCATION_MZONE)[0]
        pos = _legacy_position(q)
        reveal[tag] = {"row": row, "legacy_position": pos}
        qo = _oracle_query(cards, mzone=[(code, POS_FACEDOWN_DEFENSE)], arm=arm,
                           query=("field", H.LOCATION_MZONE))
        qoff = _mc_query(w, mzone=[(code, POS_FACEDOWN_DEFENSE)], arm=arm,
                         query=("field", H.LOCATION_MZONE), enabled=False)
        reveal[tag]["oracle_off"] = first_divergence(qo, qoff)
        reveal[tag]["on_off"] = first_divergence(q, qoff)
        check(f"reveal {tag}: oracle vs witness-off old bytes", reveal[tag]["oracle_off"] is None,
              reveal[tag]["oracle_off"])
    out["cases"]["reveal"] = reveal
    check("reveal write: public bit follows the reveal-written state",
          reveal["write"]["row"]["public"], reveal["write"]["row"])
    check("reveal write: position byte carries POS_REVEAL",
          reveal["write"]["legacy_position"] is not None
          and (reveal["write"]["legacy_position"] >> 24) & 0xFF == 0x88,
          hex(reveal["write"]["legacy_position"] or 0))
    check("reveal nowrite: same position, public false",
          reveal["nowrite"]["legacy_position"] == reveal["write"]["legacy_position"]
          and not reveal["nowrite"]["row"]["public"], reveal["nowrite"])
    check("reveal only: reveal is not conflated with public",
          reveal["only"]["legacy_position"] == reveal["write"]["legacy_position"]
          and not reveal["only"]["row"]["public"] and not reveal["only"]["row"]["candidate"],
          reveal["only"])
    check("plain facedown: no reveal byte and no public bit",
          ((reveal["plain"]["legacy_position"] or 0) >> 24) & 0xFF == 0x08
          and not reveal["plain"]["row"]["public"], reveal["plain"])
    # timing control: without QUERY_POSITION the legacy reveal check does not run
    d, _ = mc_arm(w, mzone=[(REVEAL_WRITE, POS_FACEDOWN_DEFENSE)])
    try:
        q_nopos = d.query_field(H.LOCATION_MZONE, flags=H.LEGACY_FLAGS & ~H.QUERY_POSITION)
    finally:
        d.close()
    row_nopos = _rows_by(q_nopos["rows"], H.LOCATION_MZONE)[0]
    out["cases"]["reveal"]["no_position_flag"] = row_nopos
    check("reveal timing: the public bit needs the preceding QUERY_POSITION evaluation",
          row_nopos["public"] is False and reveal["write"]["row"]["public"] is True,
          {"without_position": row_nopos["public"], "with_position": reveal["write"]["row"]["public"]})
    edo_reveal = _edo_states(cards, mzone=[(REVEAL_EDO, POS_FACEDOWN_DEFENSE)], arm=True,
                             loc=H.LOCATION_MZONE)
    out["arms"]["edo_reveal_reader"] = edo_reveal
    check("reveal: EDOPro comparison is a recorded boundary, not a masked pass",
          edo_reveal and edo_reveal[0]["public"] is False,
          {"reason": "EFFECT_REVEAL_ONFIELD has no EDOPro definition", "edo": edo_reveal})

    # --- chain term --------------------------------------------------------------------------
    d, idle = mc_arm(w, hand=[CHAIN, STARTER], arm=False)
    try:
        idx = P_idle_index(idle, CHAIN)
        d.respond(struct.pack("<i", (idx << 16) | 5))
        d.drive_to("chain")
        chain_on = d.query_field(H.LOCATION_HAND)
    finally:
        d.close()
    d, idle = mc_arm(w, hand=[CHAIN, STARTER], arm=False)
    try:
        idx = P_idle_index(idle, STARTER)
        d.respond(struct.pack("<i", (idx << 16) | 5))
        d.drive_to("chain")
        chain_ctl = d.query_field(H.LOCATION_HAND)
    finally:
        d.close()
    d, idle = mc_arm(w, hand=[CHAIN, STARTER], arm=False)
    try:
        idx = P_idle_index(idle, CHAIN)
        d.respond(struct.pack("<i", (idx << 16) | 5))
        d.drive_to("chain")
        chain_off = d.query_field(H.LOCATION_HAND, enabled=False)
    finally:
        d.close()
    chain_row = _rows_by(chain_on["rows"], H.LOCATION_HAND)[0]
    chain_ctl_row = _rows_by(chain_ctl["rows"], H.LOCATION_HAND)[0]
    out["cases"]["chain"] = {"on": chain_row, "control": chain_ctl_row,
                             "oracle_off": first_divergence(
                                 _oracle_query(cards, hand=[CHAIN, STARTER], arm=False,
                                               query=("field", H.LOCATION_HAND)), chain_off),
                             "on_off": first_divergence(chain_on, chain_off)}
    check("chain: hand card on the chain is public by the chain term",
          chain_row["public"] and chain_row["chain"] and not chain_row["evaluated"], chain_row)
    check("chain: same hand card off the chain is not public",
          not chain_ctl_row["public"] and not chain_ctl_row["chain"], chain_ctl_row)
    edo_chain = _edo_states(cards, hand=[CHAIN, STARTER], arm=False)
    # EDOPro's batch query would evaluate both; use the chain window instead
    e = EDuel(cards, hand=[CHAIN, STARTER])
    try:
        e.drive_to("idle")
        e.drive_to("chain", activate_code=CHAIN)
        ec = e.query_card(0, H.LOCATION_HAND, 0)
        edo_chain = {"code": ec.code, "public": bool(ec.public), "position": ec.position}
    finally:
        e.close()
    out["cases"]["chain"]["edo"] = edo_chain
    check("chain: EDOPro matches", edo_chain["public"], edo_chain)

    # --- baseline: face-up, plain hidden, deck location gate, aura, pure negative ------------
    base = {}
    for tag, kwargs, loc in (
        ("faceup_mzone", dict(mzone=[(FILLER, POS_FACEUP_ATTACK)], arm=False), H.LOCATION_MZONE),
        ("facedown_mzone", dict(mzone=[(FILLER, POS_FACEDOWN_DEFENSE)], arm=False), H.LOCATION_MZONE),
        ("deck_public", dict(hand=[], deck=[DECK_PUBLIC] + [FILLER] * 5, arm=False), H.LOCATION_DECK),
        ("aura", dict(hand=[FILLER, FILLER], mzone=[(BELL, POS_FACEUP_ATTACK)], arm=False), H.LOCATION_HAND),
    ):
        q = _mc_query(w, query=("field", loc), **kwargs)
        rows = [r for r in q["rows"] if r["loc"] == loc]
        base[tag] = {"rows": rows, "ret": q["ret"]}
        qo = _oracle_query(cards, query=("field", loc), **kwargs)
        qoff = _mc_query(w, query=("field", loc), enabled=False, **kwargs)
        base[tag]["oracle_off"] = first_divergence(qo, qoff)
        base[tag]["on_off"] = first_divergence(q, qoff)
        check(f"baseline {tag}: oracle vs witness-off old bytes", base[tag]["oracle_off"] is None,
              base[tag]["oracle_off"])
    out["cases"]["baseline"] = base
    check("baseline: face-up mzone card is public by the face-up term",
          base["faceup_mzone"]["rows"][0]["faceup"] and base["faceup_mzone"]["rows"][0]["public"],
          base["faceup_mzone"]["rows"][0])
    check("baseline: face-down mzone card is hidden",
          not base["facedown_mzone"]["rows"][0]["public"], base["facedown_mzone"]["rows"][0])
    deck_pub = next(r for r in base["deck_public"]["rows"] if r["candidate"])
    check("baseline: deck card with a public key stays hidden by the location gate",
          deck_pub["candidate"] and not deck_pub["location_ok"] and not deck_pub["public"]
          and not deck_pub["evaluated"], deck_pub)
    check("baseline: aura makes every hand card a candidate and public",
          all(r["candidate"] and r["public"] and r["containers"] & 0x10 for r in base["aura"]["rows"]),
          base["aura"]["rows"])
    edo_base = {
        "faceup": _edo_states(cards, mzone=[(FILLER, POS_FACEUP_ATTACK)], arm=False, loc=H.LOCATION_MZONE),
        "facedown": _edo_states(cards, mzone=[(FILLER, POS_FACEDOWN_DEFENSE)], arm=False, loc=H.LOCATION_MZONE),
        "aura": _edo_states(cards, hand=[FILLER, FILLER], mzone=[(BELL, POS_FACEUP_ATTACK)], arm=False,
                            loc=H.LOCATION_HAND),
        "deck": _edo_states(cards, hand=[], deck=[DECK_PUBLIC] + [FILLER] * 5, arm=False,
                            loc=H.LOCATION_DECK),
    }
    out["cases"]["baseline"]["edo"] = edo_base
    check("baseline: EDOPro matches face-up/face-down/aura and the deck location gate",
          edo_base["faceup"][0]["public"] and not edo_base["facedown"][0]["public"]
          and all(s["public"] for s in edo_base["aura"])
          and not any(s["public"] for s in edo_base["deck"]), edo_base)

    # --- diagnostics -------------------------------------------------------------------------
    q = _mc_query(w, hand=[ERR_CARD], arm=True)
    err_row = q["rows"][0]
    q = _mc_query(w, hand=[ERR_CARD], arm=False)
    err_off = q["rows"][0]
    before = w.stats()["missing_scripts"]
    q = _mc_query(w, hand=[MISS_CARD], arm=True)
    miss_row = q["rows"][0]
    after = w.stats()["missing_scripts"]
    out["cases"]["diagnostics"] = {"error": err_row, "error_disarmed": err_off, "reader_miss": miss_row,
                                   "missing_before": before, "missing_after": after}
    check("diagnostics: Lua error is false plus the diagnostic flag, not a plain false",
          not err_row["public"] and err_row["diag"] and not err_off["diag"], {"on": err_row, "off": err_off})
    check("diagnostics: reader miss is false plus the diagnostic flag and a reader miss count",
          not miss_row["public"] and miss_row["diag"] and after > before,
          {"row": miss_row, "missing": [before, after]})
    e = EDuel(cards, hand=[ERR_CARD])
    try:
        e.drive_to("idle")
        e.arm("pw_reset.lua")
        e.arm("pw_arm.lua")
        c = e.query_card(0, H.LOCATION_HAND, 0)
        edo_err = {"public": bool(c.public), "log": e.duel.log[-3:]}
    finally:
        e.close()
    out["cases"]["diagnostics"]["edo_error"] = edo_err
    check("diagnostics: EDOPro errors fail closed and log an error",
          edo_err["public"] is False and any(t == 0 for t, _ in edo_err["log"]), edo_err)

    out["probe"] = {
        "status": "implemented and exercised at the pinned insertion point",
        "old_abi_parity": "exact on every fixture (oracle vs witness-off)",
        "direct_shadow": "on/off old-byte divergence recorded per case; consequence reported, not hidden",
        "lua_error": "false plus diagnostic flag",
        "reader_miss": "false plus diagnostic flag plus reader miss count",
    }
    out["isolation"] = {
        "status": "in-process snapshot only; not process/fork isolation",
        "per_card": "falsified for the two-card fixture (later card differs from the batch)",
        "per_decision": "falsified for the two-decision fixture (D2 read differs)",
        "fork_child": "UNVERIFIED: no fork from the Python callback path; native one-thread "
                      "callback/process requirements not demonstrated",
        "release": "NO release contract; measurement, live adaptation and full corpus remain open",
    }
    out["numbers"] = {
        "witness_stats": w.stats(),
        "duels": w.duel_count,
        "checks": len(out["checks"]),
        "failed": sum(1 for c in out["checks"] if not c["pass"]),
        "symbols": sorted(WITNESS_SYMBOLS),
    }
    return out
