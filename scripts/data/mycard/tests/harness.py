"""Shared machinery for the ADR 0013 stage 1a.0 raw-ABI parity harness.

No project module is imported here except `yrp2_replay` through an explicit path; the harness must work on a copy
of the source tree and must not change any writer, RNG or response path.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
MC = ROOT / "data/cache/mycard/src"

# MyCard query flags (common.h at 1f7769c) and the two 1a.0 instrumentation flags.
QUERY_CODE = 0x1
QUERY_POSITION = 0x2
QUERY_ALIAS = 0x4
QUERY_TYPE = 0x8
QUERY_LEVEL = 0x10
QUERY_RANK = 0x20
QUERY_ATTRIBUTE = 0x40
QUERY_RACE = 0x80
QUERY_ATTACK = 0x100
QUERY_DEFENSE = 0x200
QUERY_BASE_ATTACK = 0x400
QUERY_BASE_DEFENSE = 0x800
QUERY_REASON = 0x1000
QUERY_REASON_CARD = 0x2000
QUERY_EQUIP_CARD = 0x4000
QUERY_TARGET_CARD = 0x8000
QUERY_OVERLAY_CARD = 0x10000
QUERY_COUNTERS = 0x20000
QUERY_OWNER = 0x40000
QUERY_STATUS = 0x80000
QUERY_LSCALE = 0x200000
QUERY_RSCALE = 0x400000
QUERY_LINK = 0x800000
QUERY_CARDID = 0x4000000
QUERY_STATUS_FULL = 0x10000000

LEGACY_FLAGS = (QUERY_CODE | QUERY_POSITION | QUERY_ALIAS | QUERY_TYPE | QUERY_LEVEL | QUERY_RANK | QUERY_ATTRIBUTE
                | QUERY_RACE | QUERY_ATTACK | QUERY_DEFENSE | QUERY_BASE_ATTACK | QUERY_BASE_DEFENSE | QUERY_REASON
                | QUERY_REASON_CARD | QUERY_EQUIP_CARD | QUERY_TARGET_CARD | QUERY_OVERLAY_CARD | QUERY_COUNTERS
                | QUERY_OWNER | QUERY_STATUS | QUERY_LSCALE | QUERY_RSCALE | QUERY_LINK)
EXT_FLAGS = QUERY_CARDID | QUERY_STATUS_FULL
OLD_STATUS_MASK = 0x1 | 0x8 | 0x4000000  # DISABLED | PROC_COMPLETE | FORBIDDEN

LOCATION_DECK, LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE = 0x01, 0x02, 0x04, 0x08
LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA = 0x10, 0x20, 0x40
P_LEN, P_WAITING, P_END = 0x0FFFFFFF, 0x10000000, 0x20000000
MSG_RETRY = 1
MSG_SELECT_IDLECMD = 11
MSG_SELECT_CARD = 15
MSG_SELECT_TRIBUTE = 20
MSG_SELECT_COUNTER = 22
MSG_SELECT_SUM = 23
MSG_SELECT_UNSELECT_CARD = 26
MSG_SELECT_CHAIN = 16

SELECT_MSG = {MSG_SELECT_CARD: "select_card", MSG_SELECT_UNSELECT_CARD: "select_unselect_card",
              MSG_SELECT_TRIBUTE: "select_tribute", MSG_SELECT_COUNTER: "select_counter",
              MSG_SELECT_SUM: "select_sum", MSG_SELECT_CHAIN: "select_chain"}  # fmt: skip


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(data: bytes) -> str:
    """Git's object name for a blob: SHA-1 over `blob <len>\\0` + the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def load_yrp2():
    spec = importlib.util.spec_from_file_location("yrp2_replay", ROOT / "scripts/data/mycard/yrp2_replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bind_core(lib) -> None:
    """Bind every ABI the harness uses explicitly; never rely on ctypes' defaults."""
    L = lib
    L.create_duel_v2.argtypes = [ct.POINTER(ct.c_uint32)]
    L.create_duel_v2.restype = ct.c_void_p
    for name, args in (("start_duel", [ct.c_void_p, ct.c_uint32]), ("end_duel", [ct.c_void_p]),
                       ("set_player_info", [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32]),
                       ("get_message", [ct.c_void_p, ct.c_char_p]), ("process", [ct.c_void_p]),
                       ("set_responseb", [ct.c_void_p, ct.c_char_p]),
                       ("new_card", [ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint8,
                                     ct.c_uint8]),
                       ("new_tag_card", [ct.c_void_p, ct.c_uint32, ct.c_uint8, ct.c_uint8])):  # fmt: skip
        getattr(L, name).argtypes = args
    L.process.restype = ct.c_uint32
    L.get_message.restype = ct.c_int32
    L.query_card.argtypes = [ct.c_void_p, ct.c_uint8, ct.c_uint8, ct.c_uint8, ct.c_uint32, ct.c_void_p, ct.c_int32]
    L.query_card.restype = ct.c_int32
    L.query_field_card.argtypes = [ct.c_void_p, ct.c_uint8, ct.c_uint8, ct.c_uint32, ct.c_void_p, ct.c_int32]
    L.query_field_card.restype = ct.c_int32
    L.query_field_info.argtypes = [ct.c_void_p, ct.c_void_p]
    L.query_field_info.restype = ct.c_int32
    if hasattr(L, "query_select_info"):
        L.query_select_info.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int32]
        L.query_select_info.restype = ct.c_int32


class QueryBuffers:
    def __init__(self, size: int = 0x40000):
        self.buf = ct.create_string_buffer(size)
        self.size = size

    def field_info(self, lib, pd):
        n = int(lib.query_field_info(pd, self.buf))
        return n, self.buf.raw[:max(n, 0)]

    def field_card(self, lib, pd, player, location, flags, use_cache):
        n = int(lib.query_field_card(pd, player, location, flags, self.buf, use_cache))
        return n, self.buf.raw[:max(n, 0)]

    def card(self, lib, pd, player, location, sequence, flags, use_cache):
        n = int(lib.query_card(pd, player, location, sequence, flags, self.buf, use_cache))
        return n, self.buf.raw[:max(n, 0)]


def _q(tag: str, n: int, data: bytes) -> dict:
    row = {"tag": tag, "ret": n, "len": len(data), "sha": sha256_bytes(data)}
    if len(data) <= 48:
        row["hex"] = data.hex()
    return row


def old_queries(lib, pd, qb: QueryBuffers, use_cache: int) -> list[dict]:
    """The legacy-only query trace. Identical calls run on both cores in this order."""
    out = []
    n, data = qb.field_info(lib, pd)
    out.append(_q("field_info", n, data))
    locs = (LOCATION_HAND, LOCATION_MZONE, LOCATION_SZONE, LOCATION_GRAVE, LOCATION_REMOVED, LOCATION_EXTRA,
            LOCATION_DECK)  # fmt: skip
    for player in (0, 1):
        for loc in locs:
            n, data = qb.field_card(lib, pd, player, loc, LEGACY_FLAGS, use_cache)
            out.append(_q(f"field_card:{player}:{loc}", n, data))
        for loc, seqs in ((LOCATION_MZONE, (0, 4)), (LOCATION_SZONE, (0, 4)), (LOCATION_HAND, (0,)),
                          (LOCATION_DECK, (0,)), (LOCATION_EXTRA, (0,)), (LOCATION_GRAVE, (0,)),
                          (LOCATION_REMOVED, (0,))):  # fmt: skip
            for seq in seqs:
                n, data = qb.card(lib, pd, player, loc, seq, LEGACY_FLAGS, use_cache)
                out.append(_q(f"card:{player}:{loc}:{seq}", n, data))
    return out


def extension_queries(lib, pd, qb: QueryBuffers) -> list[dict]:
    """Extension-only queries on the patched arm, each paired with a native no-flag reference.

    The reference distinguishes a native query failure (empty slot / out of range, ret 0 or 4) from a missing
    extension tail on a real card (reference ret 8). They must not disturb the legacy cache.
    """
    out = []
    for player in (0, 1):
        for loc, seq in ((LOCATION_MZONE, 0), (LOCATION_MZONE, 4), (LOCATION_SZONE, 0), (LOCATION_HAND, 0),
                         (LOCATION_DECK, 0)):  # fmt: skip
            ref_n, _ = qb.card(lib, pd, player, loc, seq, 0, 0)
            n, data = qb.card(lib, pd, player, loc, seq, EXT_FLAGS, 1)
            row = _q(f"ext:{player}:{loc}:{seq}", n, data)
            row["ref_ret"] = ref_n
            if ref_n == 8 and n >= 8:
                try:
                    row.update(decode_ext_tail(data, 8))
                except ValueError as exc:
                    row["tail_error"] = str(exc)
            out.append(row)
    return out


def mixed_query(lib, pd, qb: QueryBuffers, player, loc, seq, with_ext: bool) -> dict:
    flags = QUERY_CODE | QUERY_STATUS | (EXT_FLAGS if with_ext else 0)
    n, data = qb.card(lib, pd, player, loc, seq, flags, 1)
    return _q("mixed", n, data)


def parse_query_payload(data: bytes) -> dict:
    """Return the record header and the extension tail of one `get_infos` record."""
    if len(data) < 8:
        return {"len": len(data), "flag": None, "payload": b""}
    length, flag = int.from_bytes(data[0:4], "little", signed=True), int.from_bytes(data[4:8], "little")
    return {"len": length, "flag": flag, "payload": data[8:max(length, 8)]}


def decode_ext_tail(data: bytes, legacy_len: int) -> dict:
    """Split the appended fields (card ID then raw status) from a mixed record."""
    if legacy_len < 8 or legacy_len > len(data):
        raise ValueError(f"bad legacy length {legacy_len} for a {len(data)}-byte record")
    tail = data[legacy_len:]
    out = {}
    if tail:
        if len(tail) not in (4, 8, 12):
            raise ValueError(f"unexpected extension tail length {len(tail)}")
        # 1a.0 advertises no public flag: card ID (8) then raw status (4) when both are requested.
        if len(tail) == 12:
            out["cardid"] = int.from_bytes(tail[:8], "little")
            out["status_full"] = int.from_bytes(tail[8:12], "little")
        elif len(tail) == 8:
            out["cardid"] = int.from_bytes(tail, "little")
        else:
            out["status_full"] = int.from_bytes(tail, "little")
    return out


def first_difference(a: bytes, b: bytes) -> dict:
    """Where two byte strings differ, for the negative control and failure reports."""
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return {"index": i, "a": a[i], "b": b[i]}
    if len(a) != len(b):
        return {"index": limit, "a": None if len(a) <= limit else a[limit],
                "b": None if len(b) <= limit else b[limit]}
    return {}


def compare_traces(a: list[dict], b: list[dict], *, label: str = "") -> dict:
    """Exact comparison of the two traces; raises on the first differing call or byte."""
    if len(a) != len(b):
        raise AssertionError(f"{label}: step count differs: {len(a)} != {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        for key in ("status", "msg_len", "msg", "used", "response"):
            if x.get(key) != y.get(key):
                raise AssertionError(f"{label}: step {i} {key}: {x.get(key)!r} != {y.get(key)!r}")
        for phase in ("uncached", "cached"):
            qa, qb = x.get(phase, []), y.get(phase, [])
            if len(qa) != len(qb):
                raise AssertionError(f"{label}: step {i} {phase} query count: {len(qa)} != {len(qb)}")
            for j, (qx, qy) in enumerate(zip(qa, qb)):
                if qx["tag"] != qy["tag"] or qx["ret"] != qy["ret"]:
                    raise AssertionError(f"{label}: step {i} {phase} query {j} {qx['tag']}: "
                                         f"ret {qx['ret']} != {qy['ret']}")
                if qx["sha"] != qy["sha"]:
                    raise AssertionError(f"{label}: step {i} {phase} query {j} {qx['tag']}: first differing "
                                         f"byte after {qx['len']} vs {qy['len']} bytes")
        # The mixed cached call keeps the legacy prefix and appends the extension fields.
        if len(x.get("mixed", [])) != len(y.get("mixed", [])):
            raise AssertionError(f"{label}: step {i} mixed query count differs")
        for j, (mx, my) in enumerate(zip(x.get("mixed", []), y.get("mixed", []))):
            for key in ("legacy_ret", "legacy_flag", "legacy_sha"):
                if mx.get(key) != my.get(key):
                    raise AssertionError(f"{label}: step {i} mixed query {j} {key}: "
                                         f"{mx.get(key)!r} != {my.get(key)!r}")
            if mx.get("ext"):
                if "cardid" not in mx and "status_full" not in mx:
                    raise AssertionError(f"{label}: step {i} mixed query {j} has no extension tail")
    return {"steps": len(a)}


def force_snapshot(core, bundle: Path) -> dict:
    """Make `Core.as_of` use only the pinned snapshot, never live Git (ADR 0013 §6)."""
    yrp2 = load_yrp2()
    core.trees = {k: yrp2.SnapshotTree(bundle, k) for k in ("scripts", "db", "pre")}
    core.git = {}  # prevents as_of from replacing the snapshot trees with GitTree
    return core.trees


def response_window(data: bytes, response: bytes) -> dict:
    return {"msg": data.hex(), "response": response.hex()}
