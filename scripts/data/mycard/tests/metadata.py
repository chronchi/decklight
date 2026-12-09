"""Runtime evidence for the ADR 0013 writer-metadata checkpoint.

The duels are real MyCard duels driven through `process`; every paired byte and row comes from the
built metadata sibling. The hand-authored expected values live in `EXPECTED`, separately from the
writer hook and from the adapter. Nothing here writes a fixture used by `capture_fixtures.py`.

Run through `core_patch_check.py _metadata` (one core per fresh child process) or directly with a
core path in `run()`.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import struct
from pathlib import Path

from . import harness as H
import metadata_adapter as A
from decklight.mycard import legacy, reencode

LUA_DIR = Path(__file__).with_name("metadata_lua")
MC = H.MC
CARDS_CDB = MC / "cards.cdb"

# Synthetic spell codes used only by this harness (script files live in metadata_lua/).
SETUP_DECK_POSITIONS = 92000001
RELOAD = 92000004
OVERFLOW = 92000005

SPELL = 0x2
CARD_DATA = {
    SETUP_DECK_POSITIONS: (0, 0, SPELL, 0, 0, 0, 0, 0),
    RELOAD: (0, 0, SPELL, 0, 0, 0, 0, 0),
    OVERFLOW: (0, 0, SPELL, 0, 0, 0, 0, 0),
}

# ADR 0013 metadata contract §"Source sites": every native DECK_TOP writer in the pinned source.
SITES = [
    ("card.cpp", 1592, "card::xyz_overlay player 0 top", "unwitnessed: xyz-overlay branch on a reversed deck"),
    ("card.cpp", 1604, "card::xyz_overlay player 1 top", "unwitnessed: xyz-overlay branch on a reversed deck"),
    ("libcard.cpp", 3358, "Card.ReverseInDeck top", "witness deck_top_high"),
    ("libduel.cpp", 997, "Duel.ConfirmDecktop", "unwitnessed: confirm-decktop with deck_reversed"),
    ("operations.cpp", 390, "draw top", "unwitnessed: draw while the deck is reversed"),
    ("operations.cpp", 4250, "sendto case 9 show_decktop loop", "two frames in one batch; unwitnessed"),
    ("operations.cpp", 4431, "discard_deck top", "unwitnessed: discard from a reversed deck"),
    ("operations.cpp", 4682, "sendto case 2 top leaves", "unwitnessed: top card leaving the deck"),
    ("field.cpp", 999, "shuffle deck top", "unwitnessed: shuffle while the deck is reversed"),
    ("processor.cpp", 701, "sort_deck top", "unwitnessed: sort a reversed deck"),
    ("processor.cpp", 5075, "reverse_deck player 0", "witness deck_top_clear player 0"),
    ("processor.cpp", 5085, "reverse_deck player 1", "witness deck_top_clear player 1"),
]
SWAP_SITE = ("field.cpp", 1105, "swap_deck_and_grave", "witness swap (pre-insert count 1)")

# Hand-authored writer/position/pre-insert facts. They are independent of the patch and the adapter.
EXPECTED = {
    "deck_top_clear": {
        "writer": "processor.cpp:5075/5085 (reverse_deck on)",
        "rows": [(1, A.MSG_DECK_TOP, 1), (8, A.MSG_DECK_TOP, 8)],
        "values": {1, 8},
        "why": "player 0 top object is the distinct POS_FACEUP_ATTACK (0x1) card after reverse_deck; "
               "player 1 top is the other deck position POS_FACEDOWN_DEFENSE (0x8)",
        "frame": "252600001a7706002601001a770600",
    },
    "deck_top_high": {
        "writer": "libcard.cpp:3358 (Card.ReverseInDeck)",
        "rows": [(0, A.MSG_DECK_TOP, 4)],
        "values": {4},
        "why": "ReverseInDeck sets POS_FACEUP_DEFENSE (0x4) and ORs the native high bit",
        "frame": "2600001a770680",
    },
    "swap": {
        "writer": "field.cpp:1105-1107 (SwapDeckAndGrave)",
        "rows": [(0, A.MSG_SWAP_GRAVE_DECK, 1)],
        "values": {1},
        "why": "one face-down Extra monster is already present, one face-up Pendulum is excluded "
               "(extra_p_count=1), and the incoming Extra monster is not inserted yet: 2-1=1",
        "frame": "2300",
    },
    "reload": {
        "writer": "libcard.cpp:3358 then duel::clear() (native test hook)",
        "rows": [(0, A.MSG_DECK_TOP, 4)],
        "values": {4},
        "why": "duel::clear() preserves message_buffer; the DECK_TOP row written before the reload "
               "must still be returned with the untouched raw frame",
        "frame": "2600001a770680",
    },
}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def _core_class():
    yrp2 = H.load_yrp2()

    class MetaCore(yrp2.Core):
        def _script(self, name, ln):
            base = Path(name.decode(errors="replace")).name
            p = LUA_DIR / base
            if p.is_file():
                data = p.read_bytes()
                buf = ct.create_string_buffer(data, len(data))
                self._bufs.append(buf)
                ln[0] = len(data)
                return ct.addressof(buf)
            return super()._script(name, ln)

    return MetaCore


class Duel:
    def __init__(self, lib: Path):
        cls = _core_class()
        self.core = cls(H.MC, lib=lib)
        H.bind_core(self.core.lib)
        A.bind(self.core.lib)
        self.core.cards.update(CARD_DATA)
        self.L = self.core.lib
        self.pd = None
        self.buf = ct.create_string_buffer(0x40000)
        self._native()

    def _native(self):
        # Test-only access to exported methods on the built core; nothing is added to the binary.
        self.read_buffer = getattr(self.L, "_ZN4duel11read_bufferEPh")
        self.read_buffer.argtypes = [ct.c_void_p, ct.c_void_p]
        self.read_buffer.restype = ct.c_int32
        self.clear_duel = getattr(self.L, "_ZN4duel5clearEv")
        self.clear_duel.argtypes = [ct.c_void_p]
        self.clear_duel.restype = None

    def close(self):
        if self.pd:
            self.L.end_duel(self.pd)
            self.pd = None

    def start(self, hand, *, deck=20, deck_positions=None, opponent_hand=0, opponent_deck=20):
        self.pd = self.L.create_duel_v2((ct.c_uint32 * 8)(*[1, 2, 3, 4, 5, 6, 7, 8]))
        self.L.set_player_info(self.pd, 0, 8000, len(hand), 0)
        self.L.set_player_info(self.pd, 1, 8000, opponent_hand, 0)
        positions = list(deck_positions or [0x8] * deck)
        for p in (0, 1):
            for i in range(opponent_deck if p else deck):
                pos = 0x8 if p else positions[i]
                self.L.new_card(self.pd, 423706, p, p, H.LOCATION_DECK, 0, pos)
        for code in hand:  # last cards are the top cards, drawn into the hand
            self.L.new_card(self.pd, code, 0, 0, H.LOCATION_DECK, 0, 0x8)
        self.L.start_duel(self.pd, 0x50000)

    def peek(self) -> bytes:
        n = self.read_buffer(self.pd, self.buf)
        return self.buf.raw[:n]

    def process_paired(self):
        res = int(self.L.process(self.pd))
        n = res & H.P_LEN
        if not n:
            return res, None
        d = A.drain(self.L, self.pd)
        A.validate(d.raw, d.rows)
        return res, d

    def process_legacy(self):
        res = int(self.L.process(self.pd))
        n = res & H.P_LEN
        if not n:
            return res, None
        got = int(self.L.get_message(self.pd, self.buf))
        if got != n:
            raise AssertionError(f"legacy get_message returned {got} != process size {n}")
        return res, self.buf.raw[:n]

    def respond(self, payload: bytes):
        self.L.set_responseb(self.pd, ct.create_string_buffer((payload + bytes(256))[:256], 256))


def _place(sel: bytes) -> bytes:
    flag = int.from_bytes(sel[3:7], "little")
    player = sel[1]
    for p in (player, 1 - player):
        base = 0 if p == player else 16
        for loc, seqs, off in ((H.LOCATION_MZONE, range(7), 0), (H.LOCATION_SZONE, range(5), 8)):
            for s in seqs:
                if not flag & (1 << (base + off + s)):
                    return bytes([p, loc, s])
    raise AssertionError(f"no placement for flag {flag:#x}")


def _select(frame: bytes) -> bytes | None:
    return frame


def _answer(sel: bytes, wanted: list[int], used: set[int]) -> bytes | None:
    """The deterministic driver policy: activate the wanted cards in `wanted` order, then end."""
    t = sel[0]
    if t == H.MSG_SELECT_IDLECMD:
        m = legacy.parse_select(sel)
        codes = [o.card.code for o in m.activatable]
        want = next((c for c in wanted if c not in used and c in codes), None)
        if want is not None:
            used.add(want)
            return struct.pack("<I", (codes.index(want) << 16) | 5)
        return struct.pack("<i", 7)
    if t == H.MSG_SELECT_CHAIN:
        return struct.pack("<i", -1)
    if t in (12, 13):
        return struct.pack("<i", 0)
    if t in (18, 24):
        return _place(sel)
    if t == 19:
        return struct.pack("<i", 1)
    if t == 15:
        return bytes([1, 0])
    return None


def _frames(data: bytes):
    return list(reencode._walk(data))


def _last_select(data: bytes) -> bytes | None:
    return next((f for _, f in reversed(_frames(data)) if f[0] in reencode.SELECT_TYPES), None)


def _drive(duel: Duel, wanted: list[int], *, until_rows: bool = True, max_steps: int = 400):
    used: set[int] = set()
    for _ in range(max_steps):
        res, item = duel.process_paired()
        if item is None:
            if res & H.P_END:
                return None
            continue
        if item.rows and until_rows:
            return item
        sel = _last_select(item.raw)
        if sel is not None:
            ans = _answer(sel, wanted, used)
            if ans is None:
                raise AssertionError(f"no driver answer for select {sel[0]}: {sel.hex()}")
            duel.respond(ans)
        elif res & H.P_END:
            return item
    raise AssertionError("duel did not reach the requested metadata frame")


def _first_with_deck_top(duel: Duel, wanted: list[int], max_steps: int = 400):
    """Stop on a process buffer with a DECK_TOP frame, before draining it."""
    used: set[int] = set()
    for _ in range(max_steps):
        res = int(duel.L.process(duel.pd))
        n = res & H.P_LEN
        if not n:
            if res & H.P_END:
                return None
            continue
        peek = duel.peek()
        frames = _frames(peek)
        if any(f[0] == A.MSG_DECK_TOP for _, f in frames):
            return res, peek, frames
        d = A.drain(duel.L, duel.pd)
        A.validate(d.raw, d.rows)
        sel = _last_select(d.raw)
        if sel is not None:
            ans = _answer(sel, wanted, used)
            if ans is None:
                raise AssertionError(f"no driver answer for select {sel[0]}: {sel.hex()}")
            duel.respond(ans)
    raise AssertionError("duel never produced a DECK_TOP frame")


def _evidence(name: str, d: A.Drain, writer: str, expected: dict, extra: dict | None = None) -> dict:
    return {
        "case": name,
        "writer": writer,
        "raw_hex": d.raw.hex(),
        "raw_sha256": sha_bytes(d.raw),
        "rows": [list(t) for t in d.tuples()],
        "expected_rows": [list(t) for t in expected["rows"]],
        "expected_values": sorted(expected["values"]),
        "why": expected["why"],
        "meta_hex": d.meta.hex(),
        **(extra or {}),
    }


def _identity(duel: Duel, lib: Path) -> dict:
    return {
        "core_sha256": sha_file(lib),
        "cards_cdb_sha256": sha_file(CARDS_CDB),
        "scripts": {p.name: sha_file(p) for p in sorted(LUA_DIR.glob("*.lua"))},
        "real_script_62966332_sha256": sha_file(MC / "scripts/c62966332.lua"),
        "bundle_manifest_sha256": (sha_file(MC / "bundle/manifest.json")
                                   if (MC / "bundle/manifest.json").is_file() else None),
    }


def _case_deck_top_clear(lib: Path) -> dict:
    d = Duel(lib)
    try:
        d.start([SETUP_DECK_POSITIONS, 62966332])  # setup places deck positions, then Convulsion reverses
        item = _drive(d, [SETUP_DECK_POSITIONS, 62966332])
        assert item is not None, "no DECK_TOP batch"
        exp = EXPECTED["deck_top_clear"]
        A.validate(item.raw, item.rows, expected=exp["rows"])
        if {row.value for row in item.rows} != exp["values"]:
            raise AssertionError(f"clear-bit values {[r.value for r in item.rows]} != {exp['values']}")
        if item.raw.hex() != exp["frame"]:
            raise AssertionError(f"clear-bit frame {item.raw.hex()} != hand-authored {exp['frame']}")
        return _evidence("deck_top_clear", item, exp["writer"], exp)
    finally:
        d.close()


def _case_deck_top_high(lib: Path) -> dict:
    d = Duel(lib)
    try:
        d.start([53129443])
        item = _drive(d, [53129443])
        assert item is not None
        exp = EXPECTED["deck_top_high"]
        A.validate(item.raw, item.rows, expected=exp["rows"])
        if item.raw.hex() != exp["frame"]:
            raise AssertionError(f"high-bit frame {item.raw.hex()} != hand-authored {exp['frame']}")
        return _evidence("deck_top_high", item, exp["writer"], exp)
    finally:
        d.close()


def _case_swap(lib: Path) -> dict:
    d = Duel(lib)
    try:
        d.start([55144522])
        item = _drive(d, [55144522])
        assert item is not None
        exp = EXPECTED["swap"]
        A.validate(item.raw, item.rows, expected=exp["rows"])
        if item.raw.hex() != exp["frame"]:
            raise AssertionError(f"swap frame {item.raw.hex()} != hand-authored {exp['frame']}")
        return _evidence("swap", item, exp["writer"], exp)
    finally:
        d.close()


def _case_reload(lib: Path) -> dict:
    """Pending DECK_TOP across a full duel::clear(); the test-only hook is the exported method."""
    d = Duel(lib)
    try:
        d.start([53129443])
        found = _first_with_deck_top(d, [53129443])
        assert found is not None
        _, before, frames = found
        if any(f[0] in reencode.SELECT_TYPES for _, f in frames):
            raise AssertionError("reload witness buffer unexpectedly contains a select")
        d.clear_duel(d.pd)
        after = A.drain(d.L, d.pd)
        A.validate(after.raw, after.rows, expected=EXPECTED["reload"]["rows"])
        if after.raw != before:
            raise AssertionError(f"raw bytes changed across duel::clear(): {before.hex()} != {after.raw.hex()}")
        if after.raw.hex() != EXPECTED["reload"]["frame"]:
            raise AssertionError(f"reload frame {after.raw.hex()} != hand-authored")
        again = A.drain(d.L, d.pd)
        if again.raw or again.rows:
            raise AssertionError("a second drain after the reload returned data")
        # A new batch on the cleared duel: restart it and drain a normal (rowless) batch.
        d.L.new_card(d.pd, 423706, 0, 0, H.LOCATION_DECK, 0, 0x8)
        d.L.new_card(d.pd, 423706, 1, 1, H.LOCATION_DECK, 0, 0x8)
        d.L.set_player_info(d.pd, 0, 8000, 1, 0)
        d.L.set_player_info(d.pd, 1, 8000, 1, 0)
        d.L.start_duel(d.pd, 0x50000)
        res, item = d.process_paired()
        if item is None:
            raise AssertionError("cleared duel produced no new batch")
        return _evidence("reload", after, EXPECTED["reload"]["writer"], EXPECTED["reload"],
                         {"pre_reload_raw_hex": before.hex(), "second_drain_rows": len(again.rows),
                          "new_batch_raw_len": len(item.raw), "new_batch_rows": len(item.rows)})
    finally:
        d.close()


def _pending_high(lib: Path) -> tuple[Duel, bytes, list]:
    d = Duel(lib)
    d.start([53129443])
    found = _first_with_deck_top(d, [53129443])
    assert found is not None
    _, before, frames = found
    return d, before, frames


def _case_contract(lib: Path) -> dict:
    """Short capacities, sentinels, null/overlap arguments, two drains, legacy-first drain."""
    out: dict = {}
    d, before, frames = _pending_high(lib)
    try:
        rows_expected = EXPECTED["deck_top_high"]["rows"]
        raw_len = len(before)
        meta_len = 9 * len(rows_expected)
        # Short raw and short meta with sentinels: -2 and nothing changed.
        for name, rcap, mcap in (("short_raw", raw_len - 1, A.ROW_LIMIT * A.ROW_BYTES),
                                 ("short_meta", raw_len, meta_len - 1)):
            raw = ct.create_string_buffer(b"\xA5" * max(rcap, 1), max(rcap, 1))
            meta = ct.create_string_buffer(b"\x5A" * max(mcap, 1), max(mcap, 1))
            rl, ml = ct.c_uint32(0xDEADBEEF), ct.c_uint32(0xBADC0DE)
            ret = d.L.get_message_with_meta_v1(d.pd, raw, rcap, meta, mcap, ct.byref(rl), ct.byref(ml))
            if ret != -2:
                raise AssertionError(f"{name} returned {ret}, expected -2")
            if raw.raw[:rcap] != b"\xA5" * rcap or meta.raw[:mcap] != b"\x5A" * mcap:
                raise AssertionError(f"{name} changed a data buffer")
            if rl.value != 0xDEADBEEF or ml.value != 0xBADC0DE:
                raise AssertionError(f"{name} changed a length output")
            out[name] = ret
        # Null and overlap argument checks.
        out["null_raw_with_cap"] = d.L.get_message_with_meta_v1(d.pd, None, 1, None, 0, ct.byref(ct.c_uint32(0)),
                                                                ct.byref(ct.c_uint32(0)))
        out["null_length"] = d.L.get_message_with_meta_v1(d.pd, ct.create_string_buffer(8), 8,
                                                          ct.create_string_buffer(8), 8, None, None)
        shared = ct.create_string_buffer(64)
        out["overlap"] = d.L.get_message_with_meta_v1(d.pd, shared, 32, shared, 32,
                                                      ct.byref(ct.c_uint32(0)), ct.byref(ct.c_uint32(0)))
        if (out["null_raw_with_cap"], out["null_length"], out["overlap"]) != (-1, -1, -1):
            raise AssertionError(f"invalid-argument returns are {out}")
        # Wrong values must fail the comparator (the native row is correct).
        good = A.drain(d.L, d.pd)
        A.validate(good.raw, good.rows, expected=rows_expected)
        bad = [(0, A.MSG_DECK_TOP, 3)]
        try:
            A.validate(good.raw, bad, expected=bad)
        except A.MetadataError:
            pass
        else:
            raise AssertionError("a wrong DECK_TOP value passed validation")
        bad2 = [(0, A.MSG_SWAP_GRAVE_DECK, 2)]
        try:
            A.validate(good.raw, bad2, expected=bad2)
        except A.MetadataError:
            pass
        else:
            raise AssertionError("a wrong SWAP value passed validation")
        out["wrong_value_rejected"] = 2
        # Two drains.
        second = A.drain(d.L, d.pd)
        if second.raw or second.rows:
            raise AssertionError("the second drain was not 0/0")
        out["two_drains"] = "0/0"
    finally:
        d.close()
    # Legacy-first drain on a fresh pending batch.
    d2, before2, _ = _pending_high(lib)
    try:
        legacy_buf = ct.create_string_buffer(0x40000)
        n = int(d2.L.get_message(d2.pd, legacy_buf))
        if n != len(before2) or legacy_buf.raw[:n] != before2:
            raise AssertionError("legacy get_message bytes differ from the pending paired bytes")
        after = A.drain(d2.L, d2.pd)
        if after.raw or after.rows:
            raise AssertionError("paired drain after a legacy drain was not 0/0")
        out["legacy_first"] = {"legacy_len": n, "paired_after": "0/0"}
    finally:
        d2.close()
    return out


def _edopro_trace(codes: list[int]) -> list[bytes]:
    """The same named duel on the pinned EDOPro core with the same Lua scripts and deck order."""
    from collections import namedtuple

    from decklight.engine import constants as C
    from decklight.engine import responses as R
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.engine.resources import index_scripts

    Deck = namedtuple("Deck", "main extra")
    scripts = dict(index_scripts())
    for p in LUA_DIR.glob("c*.lua"):
        scripts[p.name] = p

    def place(msg):
        flag = msg.flag
        for player in (msg.player, 1 - msg.player):
            base = 0 if player == msg.player else 16
            for loc, seqs, off in ((C.LOCATION_MZONE, range(7), 0), (C.LOCATION_SZONE, range(5), 8)):
                for seq in seqs:
                    if not flag & (1 << (base + off + seq)):
                        return R.place([(player, loc, seq)])
        raise AssertionError(f"no EDOPro placement for flag {flag:#x}")

    engine = Engine(scripts=scripts)
    config = DuelConfig(Deck(tuple([423706] * 20 + codes), ()), Deck((423706,) * 20, ()),
                        seed=1, hand=len(codes), draw=0, shuffle=False)
    duel = engine.new_duel(config)
    used: set[int] = set()
    try:
        for _ in range(500):
            msg = duel.advance()
            if msg is None:
                break
            t = msg.type
            if t == C.MSG_SELECT_IDLECMD:
                opts = [o.card.code for o in msg.activatable]
                want = next((c for c in codes if c not in used and c in opts), None)
                if want is not None:
                    used.add(want)
                    duel.respond(R.command(R.IDLE_ACTIVATE, opts.index(want)))
                else:
                    duel.respond(R.command(R.IDLE_END))
            elif t == C.MSG_SELECT_BATTLECMD:
                duel.respond(R.command(R.BATTLE_END))
            elif t == C.MSG_SELECT_PLACE:
                duel.respond(place(msg))
            elif t == C.MSG_SELECT_CHAIN:
                duel.respond(R.int32(-1))
            elif t in (C.MSG_SELECT_YESNO, C.MSG_SELECT_EFFECTYN):
                duel.respond(R.int32(0))
            elif t == C.MSG_SELECT_POSITION:
                duel.respond(R.int32(C.POS_FACEUP_ATTACK))
            elif t == C.MSG_SELECT_CARD:
                duel.respond(R.cards([0]))
            else:
                raise AssertionError(f"EDOPro witness has no policy for {t:#x}")
        return list(duel.trace)
    finally:
        duel.close()


def edopro_evidence() -> dict:
    """Same-prefix EDOPro values for the three witnesses (source 1 of ADR 0013 §7.5)."""
    from decklight.engine import constants as C

    out: dict = {}
    runs = {"deck_top_clear": [SETUP_DECK_POSITIONS, 62966332],
            "deck_top_high": [53129443], "swap": [55144522]}
    for name, codes in runs.items():
        trace = _edopro_trace(codes)
        tops, swaps = [], []
        for m in trace:
            if m[0] == C.MSG_DECK_TOP:
                tops.append({"player": m[1], "count": int.from_bytes(m[2:6], "little"),
                             "code": int.from_bytes(m[6:10], "little"),
                             "position": int.from_bytes(m[10:14], "little"), "hex": m.hex()})
            elif m[0] == C.MSG_SWAP_GRAVE_DECK:
                swaps.append({"player": m[1], "extra_count": int.from_bytes(m[2:6], "little"),
                              "mask_size": int.from_bytes(m[6:10], "little"), "hex": m.hex()})
        values = sorted({t["position"] for t in tops}) or sorted({s["extra_count"] for s in swaps})
        if set(values) != EXPECTED[name]["values"]:
            raise AssertionError(f"EDOPro {name} values {values} != MyCard expected {sorted(EXPECTED[name]['values'])}")
        out[name] = {"deck_top": tops, "swap": swaps, "values": values}
    out["note"] = ("same decks/hand/scripts/policy as the MyCard witnesses; the EDOPro SWAP mask is "
                   "recorded but native mask parity is not claimed (ADR 0013 §2b.2)")
    return out


def _case_overflow(lib: Path) -> dict:
    out: dict = {}
    d = Duel(lib)
    try:
        d.start([OVERFLOW])
        used: set[int] = set()
        for _ in range(400):
            res = int(d.L.process(d.pd))
            n = res & H.P_LEN
            if not n:
                if res & H.P_END:
                    raise AssertionError("overflow duel ended before a batch")
                continue
            before = d.peek()
            raw = ct.create_string_buffer(b"\xA5" * max(len(before), 1), max(len(before), 1))
            meta = ct.create_string_buffer(b"\x5A" * (A.ROW_LIMIT * A.ROW_BYTES), A.ROW_LIMIT * A.ROW_BYTES)
            rl, ml = ct.c_uint32(0xDEADBEEF), ct.c_uint32(0xBADC0DE)
            ret = d.L.get_message_with_meta_v1(d.pd, raw, len(before), meta, A.ROW_LIMIT * A.ROW_BYTES,
                                               ct.byref(rl), ct.byref(ml))
            if len(_frames(before)) < 4097:
                # The 4097 DECK_TOP frames are written in one operation; keep driving until they are.
                sel = _last_select(before)
                if sel is not None:
                    ans = _answer(sel, [OVERFLOW], used)
                    if ans is not None:
                        d.respond(ans)
                continue
            if ret != -3:
                raise AssertionError(f"overflow drain returned {ret}, expected -3")
            if raw.raw[:len(before)] != b"\xA5" * len(before):
                raise AssertionError("overflow error changed the raw buffer")
            if meta.raw[: A.ROW_LIMIT * A.ROW_BYTES] != b"\x5A" * (A.ROW_LIMIT * A.ROW_BYTES):
                raise AssertionError("overflow error changed the meta buffer")
            if rl.value != 0xDEADBEEF or ml.value != 0xBADC0DE:
                raise AssertionError("overflow error changed a length output")
            out["overflow_ret"] = ret
            out["overflow_frames"] = len(_frames(before))
            # Old get_message keeps the raw bytes available and clears the side channel.
            legacy_buf = ct.create_string_buffer(0x40000)
            n = int(d.L.get_message(d.pd, legacy_buf))
            if n != len(before) or legacy_buf.raw[:n] != before:
                raise AssertionError("legacy get_message after overflow did not return the raw batch")
            after = A.drain(d.L, d.pd)
            if after.raw or after.rows:
                raise AssertionError("paired drain after the legacy overflow drain was not 0/0")
            out["legacy_after_overflow"] = n
            break
        else:
            raise AssertionError("overflow duel produced no 4097-frame batch")
        # A new batch after the legacy drain proves the sticky flag was cleared.
        d2 = Duel(lib)
        try:
            d2.start([53129443])
            d2.L.process(d2.pd)
            d2.process_paired()
            out["new_batch_after_overflow"] = "ok"
        finally:
            d2.close()
        return out
    finally:
        d.close()


def run(lib: Path) -> dict:
    """Run every named metadata duel and contract check on one freshly loaded core."""
    result = {
        "core_sha256": sha_file(lib),
        "identity": _identity(None, lib),
        "expected": {k: {**v, "values": sorted(v["values"])} for k, v in EXPECTED.items()},
    }
    result["deck_top_clear"] = _case_deck_top_clear(lib)
    result["deck_top_high"] = _case_deck_top_high(lib)
    result["swap"] = _case_swap(lib)
    result["reload"] = _case_reload(lib)
    result["contract"] = _case_contract(lib)
    result["overflow"] = _case_overflow(lib)
    result["edopro"] = edopro_evidence()
    result["counts"] = {
        "duels": 3 + 1 + 2 + 1,
        "rows": sum(len(v.get("rows", [])) for v in (result["deck_top_clear"], result["deck_top_high"],
                                                     result["swap"], result["reload"])),
        "wrong_values_rejected": result["contract"]["wrong_value_rejected"],
    }
    return result
