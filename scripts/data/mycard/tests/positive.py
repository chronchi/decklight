"""Positive raw-ABI cases for the ADR 0013 stage 1a.0 instrumentation.

Every case runs one duel on one newly loaded core in this process and exercises one writer family:
SELECT_CARD, SELECT_UNSELECT_CARD, SELECT_TRIBUTE, SELECT_COUNTER, SELECT_SUM, and SELECT_CARD followed by
SELECT_CHAIN with the old card list still present. A family that is not reached is reported as a failure, never
as a skip.
"""

from __future__ import annotations

import ctypes as ct
import struct
from pathlib import Path

from . import harness as H

LUA_DIR = Path(__file__).with_name("lua")

# Synthetic card codes used only by this harness.
FILLER = 91000001
DUPE_A = 91000002
DUPE_B = 91000003
TRIBUTE_TARGET = 91000004
COUNTER_MONSTER = 91000005
SUM_MONSTER = 91000006
TRIGGER_MONSTER = 91000007
STARTER_CARD = 91000011
STARTER_UNSELECT = 91000012
STARTER_COUNTER = 91000014
STARTER_SUM = 91000015
STARTER_CHAIN = 91000016

MONSTER = 0x1 | 0x20
SPELL = 0x2
POS_FACEUP_ATTACK = 0x1
POS_FACEUP = 0x2
POS_FACEDOWN_DEFENSE = 0x8


def _monster(level=4, atk=1000):
    return (0, 0, MONSTER, atk, atk, level, 0x1, 0x1)


def _spell():
    return (0, 0, SPELL, 0, 0, 0, 0, 0)


CARD_DATA = {
    FILLER: _monster(), DUPE_A: _monster(), DUPE_B: _monster(), TRIBUTE_TARGET: _monster(level=6),
    COUNTER_MONSTER: _monster(), SUM_MONSTER: _monster(), TRIGGER_MONSTER: _monster(),
    STARTER_CARD: _spell(), STARTER_UNSELECT: _spell(), STARTER_COUNTER: _spell(), STARTER_SUM: _spell(),
    STARTER_CHAIN: _spell(),
}  # fmt: skip


def _core_class():
    yrp2 = H.load_yrp2()

    class TestCore(yrp2.Core):
        def __init__(self, lib: Path):
            self._test_scripts = LUA_DIR
            super().__init__(H.MC, lib=lib)

        def _script(self, name, ln):
            base = Path(name.decode(errors="replace")).name
            path = self._test_scripts / base
            if path.is_file():
                data = path.read_bytes()
                buf = ct.create_string_buffer(data, len(data))
                self._bufs.append(buf)
                ln[0] = len(data)
                return ct.addressof(buf)
            return super()._script(name, ln)

    return TestCore


def _pad(payload: bytes) -> bytes:
    return (payload + bytes(256))[:256]


def _u8(data, off):
    return data[off], off + 1


def _u16(data, off):
    return struct.unpack_from("<H", data, off)[0], off + 2


def _u32(data, off):
    return struct.unpack_from("<I", data, off)[0], off + 4


def parse_idle(data: bytes) -> dict:
    off = 2  # type, playerid
    counts = {}
    for name in ("summon", "spsummon", "reposition", "mset", "sset"):
        n, off = _u8(data, off)
        off += 7 * n
        counts[name] = n
    n, off = _u8(data, off)
    off += 11 * n
    counts["activate"] = n
    if off + 3 > len(data):
        raise ValueError("truncated SELECT_IDLECMD")
    return counts


def parse_rows(data: bytes, off: int, n: int, width: int) -> tuple[list[dict], int]:
    rows = []
    for _ in range(n):
        if width == 6:  # SELECT_CARD / SELECT_UNSELECT_CARD: code + loc_info
            code, off = _u32(data, off)
            loc, off = _u32(data, off)
            rows.append({"code": code, "loc": loc})
        elif width == 8:  # SELECT_TRIBUTE
            code, off = _u32(data, off)
            controler, off = _u8(data, off)
            location, off = _u8(data, off)
            sequence, off = _u8(data, off)
            release, off = _u8(data, off)
            rows.append({"code": code, "controler": controler, "location": location, "sequence": sequence,
                         "release": release})  # fmt: skip
        elif width == 9:  # SELECT_COUNTER
            code, off = _u32(data, off)
            controler, off = _u8(data, off)
            location, off = _u8(data, off)
            sequence, off = _u8(data, off)
            counter, off = _u16(data, off)
            rows.append({"code": code, "controler": controler, "location": location, "sequence": sequence,
                         "counter": counter})  # fmt: skip
        elif width == 11:  # SELECT_SUM
            code, off = _u32(data, off)
            controler, off = _u8(data, off)
            location, off = _u8(data, off)
            sequence, off = _u8(data, off)
            value, off = _u32(data, off)
            rows.append({"code": code, "controler": controler, "location": location, "sequence": sequence,
                         "value": value})  # fmt: skip
        else:
            raise ValueError(f"unknown row width {width}")
    return rows, off


def parse_select(data: bytes) -> dict:
    msg = data[0]
    if msg == H.MSG_SELECT_CARD:
        player, cancelable, minimum, maximum = data[1], data[2], data[3], data[4]
        n = data[5]
        rows, _ = parse_rows(data, 6, n, 6)
        return {"type": msg, "player": player, "cancelable": cancelable, "min": minimum, "max": maximum,
                "select": rows, "unselect": [], "must": []}  # fmt: skip
    if msg == H.MSG_SELECT_UNSELECT_CARD:
        player, finishable, cancelable, minimum, maximum = data[1], data[2], data[3], data[4], data[5]
        nsel = data[6]
        select, off = parse_rows(data, 7, nsel, 6)
        nunsel = data[off]
        unselect, _ = parse_rows(data, off + 1, nunsel, 6)
        return {"type": msg, "player": player, "finishable": finishable, "cancelable": cancelable,
                "min": minimum, "max": maximum, "select": select, "unselect": unselect, "must": []}  # fmt: skip
    if msg == H.MSG_SELECT_TRIBUTE:
        player, cancelable, minimum, maximum = data[1], data[2], data[3], data[4]
        n = data[5]
        rows, _ = parse_rows(data, 6, n, 8)
        return {"type": msg, "player": player, "cancelable": cancelable, "min": minimum, "max": maximum,
                "select": rows, "unselect": [], "must": []}  # fmt: skip
    if msg == H.MSG_SELECT_COUNTER:
        player = data[1]
        countertype, off = _u16(data, 2)
        count, off = _u16(data, off)
        n, off = _u8(data, off)
        rows, _ = parse_rows(data, off, n, 9)
        return {"type": msg, "player": player, "countertype": countertype, "count": count,
                "select": rows, "unselect": [], "must": []}  # fmt: skip
    if msg == H.MSG_SELECT_SUM:
        flag, player = data[1], data[2]
        acc, off = _u32(data, 3)
        minimum, off = _u8(data, off)
        maximum, off = _u8(data, off)
        nmust, off = _u8(data, off)
        must, off = parse_rows(data, off, nmust, 11)
        nsel, off = _u8(data, off)
        select, _ = parse_rows(data, off, nsel, 11)
        return {"type": msg, "player": player, "flag": flag, "acc": acc, "min": minimum, "max": maximum,
                "must": must, "select": select, "unselect": []}  # fmt: skip
    raise ValueError(f"not a select message: {msg}")


def _parse_row16(data: bytes, off: int):
    # The instrumentation row is u64 cardid, u32 true_info_location, u32 position.
    cardid = int.from_bytes(data[off:off + 8], "little")
    loc = int.from_bytes(data[off + 8:off + 12], "little")
    position = int.from_bytes(data[off + 12:off + 16], "little")
    return {"cardid": cardid, "location": loc, "position": position}, off + 16


def decode_select_info(data: bytes) -> dict:
    if len(data) < 4:
        raise ValueError("query_select_info wrote no complete record")
    msg, nsel = data[0], data[1]
    off = 2
    select = []
    for _ in range(nsel):
        row, off = _parse_row16(data, off)
        select.append(row)
    nunsel = data[off]
    unselect = []
    off += 1
    for _ in range(nunsel):
        row, off = _parse_row16(data, off)
        unselect.append(row)
    nmust = data[off]
    must = []
    off += 1
    for _ in range(nmust):
        row, off = _parse_row16(data, off)
        must.append(row)
    if off != len(data):
        raise ValueError(f"query_select_info length {len(data)} != decoded {off}")
    return {"type": msg, "select": select, "unselect": unselect, "must": must}


def loc_parts(loc: int) -> tuple[int, int, int, int]:
    return loc & 0xFF, (loc >> 8) & 0xFF, (loc >> 16) & 0xFF, (loc >> 24) & 0xFF


class Duel:
    def __init__(self, lib: Path):
        cls = _core_class()
        self.core = cls(lib)
        H.bind_core(self.core.lib)
        self.core.cards.update(CARD_DATA)
        self.L = self.core.lib
        self.pd = None
        self.qb = H.QueryBuffers()
        self.buf = ct.create_string_buffer(0x40000)

    def close(self):
        if self.pd:
            self.L.end_duel(self.pd)
            self.pd = None

    def start(self, *, hand, deck, mzone=(), opponent_deck=40):
        L = self.L
        self.pd = L.create_duel_v2((ct.c_uint32 * 8)(*[0x1234 + i for i in range(8)]))
        L.set_player_info(self.pd, 0, 8000, 0, 0)
        L.set_player_info(self.pd, 1, 8000, 0, 0)
        for code in deck:
            L.new_card(self.pd, code, 0, 0, H.LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE)
        for _ in range(opponent_deck):
            L.new_card(self.pd, FILLER, 1, 1, H.LOCATION_DECK, 0, POS_FACEDOWN_DEFENSE)
        for i, code in enumerate(hand):
            L.new_card(self.pd, code, 0, 0, H.LOCATION_HAND, i, POS_FACEUP)
        for i, (code, position) in enumerate(mzone):
            L.new_card(self.pd, code, 0, 0, H.LOCATION_MZONE, i, position)
        L.start_duel(self.pd, 0x50000)

    def process(self):
        res = int(self.L.process(self.pd))
        n = res & H.P_LEN
        data = b""
        if n:
            self.L.get_message(self.pd, self.buf)
            data = self.buf.raw[:n]
        return res, data

    def respond(self, payload: bytes):
        self.L.set_responseb(self.pd, _pad(payload))

    def query_select(self, probe: bool = True) -> dict:
        """Call query_select_info with a large buffer, then prove short buffers are untouched."""
        if int(self.L.query_select_info(0, self.qb.buf, 64)) != -1:
            raise AssertionError("a null duel returned something other than -1")
        if int(self.L.query_select_info(self.pd, None, 64)) != -1:
            raise AssertionError("a null buffer returned something other than -1")
        n = int(self.L.query_select_info(self.pd, self.qb.buf, self.qb.size))
        data = self.qb.buf.raw[:max(n, 0)]
        out = {"ret": n, "raw": data, "decoded": decode_select_info(data) if n > 0 else None}
        if probe and n > 0:
            sentinel = b"\xA5" * 64
            small = ct.create_string_buffer(sentinel, 64)
            short = int(self.L.query_select_info(self.pd, small, n - 1))
            if short != -2 or small.raw[:64] != sentinel:
                raise AssertionError(f"short buffer returned {short} and changed the buffer")
            zero = int(self.L.query_select_info(self.pd, small, 0))
            if zero != -2 or small.raw[:64] != sentinel:
                raise AssertionError(f"zero-capacity buffer returned {zero} or changed the buffer")
        return out

    def card_query(self, player, location, sequence, flags):
        return self.qb.card(self.L, self.pd, player, location, sequence, flags, 0)

    def cardid_at(self, player, location, sequence):
        # Legacy fields have a fixed order in get_infos: CODE, POSITION, then the appended card ID.
        n, data = self.card_query(player, location, sequence, H.QUERY_CODE | H.QUERY_POSITION)
        if n != 16:
            raise AssertionError(f"query_card at {player}:{location}:{sequence} returned {n}")
        payload = H.parse_query_payload(data)
        if payload["len"] != n:
            raise AssertionError(f"query_card header length {payload['len']} != {n}")
        if not (payload["flag"] & H.QUERY_CODE) or not (payload["flag"] & H.QUERY_POSITION):
            raise AssertionError("QUERY_CODE/QUERY_POSITION were not returned")
        body = payload["payload"]
        code = int.from_bytes(body[0:4], "little")
        loc = int.from_bytes(body[4:8], "little")
        n2, data2 = self.card_query(player, location, sequence, H.QUERY_CARDID)
        if n2 != 16:
            raise AssertionError(f"QUERY_CARDID at {player}:{location}:{sequence} returned {n2}")
        if not (int.from_bytes(data2[4:8], "little") & H.QUERY_CARDID):
            raise AssertionError("QUERY_CARDID was not returned")
        cardid = int.from_bytes(data2[8:16], "little")
        return {"code": code, "cardid": cardid, "location": loc, "flag": payload["flag"]}


def _verify_rows(duel: Duel, info: dict, message: dict, *, expect_hidden: bool) -> dict:
    """Rows must be in writer order, match the message codes and name the true locations."""
    if info["type"] != message["type"]:
        raise AssertionError(f"select_msg_type {info['type']} != {message['type']}")
    for info_key in ("select", "unselect", "must"):
        rows, expected = info[info_key], message[info_key]
        if len(rows) != len(expected):
            raise AssertionError(f"{info_key}: {len(rows)} rows != {len(expected)} message rows")
        seen = set()
        for i, (row, msg) in enumerate(zip(rows, expected)):
            if row["cardid"] == 0 or row["cardid"] in seen:
                raise AssertionError(f"{info_key}[{i}]: cardid {row['cardid']} is zero or duplicated")
            seen.add(row["cardid"])
            if row["cardid"] >> 32:
                raise AssertionError(f"{info_key}[{i}]: cardid high word is set ({row['cardid']:#x})")
            controler, location, sequence, position = loc_parts(row["location"])
            if row["position"] != position:
                raise AssertionError(f"{info_key}[{i}]: row position {row['position']} != location position {position}")
            source = duel.cardid_at(controler, location, sequence)
            if source["cardid"] != row["cardid"]:
                raise AssertionError(f"{info_key}[{i}]: cardid {row['cardid']} != query_card {source['cardid']}")
            if source["code"] != msg["code"]:
                raise AssertionError(f"{info_key}[{i}]: code {msg['code']} != true card {source['code']}")
            src_loc = loc_parts(source["location"])
            if (controler, location, sequence) != src_loc[:3]:
                raise AssertionError(f"{info_key}[{i}]: true location {src_loc[:3]} != {(controler, location, sequence)}")
            if position != src_loc[3]:
                raise AssertionError(f"{info_key}[{i}]: position {position} != query_card position {src_loc[3]}")
    if expect_hidden:
        presented = [(msg.get("loc", 0) >> 16) & 0xFF for msg in message["select"]]
        true = [(row["location"] >> 16) & 0xFF for row in info["select"]]
        if not any(p != t for p, t in zip(presented, true)):
            raise AssertionError(f"no hidden-deck row differs: presented {presented} true {true}")
        codes = [msg["code"] for msg in message["select"]]
        if len(codes) == len(set(codes)):
            raise AssertionError("the positive case was meant to use duplicate card codes")
    return {"select": len(info["select"]), "unselect": len(info["unselect"]), "must": len(info["must"])}


def _run_until_select(duel: Duel, target: int, *, chain_after: bool = False, status_after_set: bool = False):
    """Drive one duel to `target`; answer intervening prompts with the canonical valid choice."""
    did_set = False
    info = None
    message = None
    for _ in range(2000):
        res, data = duel.process()
        if not data:
            if res & H.P_END:
                break
            continue
        msg = data[0]
        if msg == H.MSG_RETRY:
            raise AssertionError(f"core answered RETRY with {data.hex()}")
        if status_after_set and did_set and msg == H.MSG_SELECT_IDLECMD:
            return {"status": _status_case(duel)}
        if msg == H.MSG_SELECT_IDLECMD:
            if not did_set:
                idle_probe = duel.query_select(probe=False)
                if idle_probe["ret"] != 0:
                    raise AssertionError(f"query_select_info returned {idle_probe['ret']} at an idle command")
            counts = parse_idle(data)
            if counts["summon"]:
                duel.respond(struct.pack("<i", 0))
                continue
            if counts["sset"] and (status_after_set or not counts["activate"]):
                did_set = True
                duel.respond(struct.pack("<i", 4))
                continue
            if counts["activate"]:
                duel.respond(struct.pack("<i", 5))
                continue
            raise AssertionError(f"no action in idle command: {counts}")
        if msg == target:
            info = duel.query_select()
            message = parse_select(data)
            rows = _verify_rows(duel, info["decoded"], message, expect_hidden=(msg == H.MSG_SELECT_CARD))
            if not chain_after:
                return {"info": {"ret": info["ret"], "decoded": info["decoded"]}, "message": message,
                        "rows": rows}  # fmt: skip
            duel.respond(_answer(data))
            continue
        if chain_after and info is not None and msg == H.MSG_SELECT_CHAIN:
            stale = duel.query_select(probe=False)
            if stale["ret"] != 0:
                raise AssertionError(f"query_select_info returned {stale['ret']} at SELECT_CHAIN (stale list)")
            return {"info": {"ret": info["ret"], "decoded": info["decoded"]}, "message": message,
                    "rows": rows, "chain_ret": 0}  # fmt: skip
        if not (res & H.P_WAITING):
            continue
        answer = _answer(data)
        if answer is None:
            raise AssertionError(f"no canned response for message {msg}")
        duel.respond(answer)
    raise AssertionError(f"duel did not reach message {target}")


def _answer(data: bytes) -> bytes | None:
    msg = data[0]
    if msg == H.MSG_SELECT_CARD:
        parsed = parse_select(data)
        n = max(1, parsed["min"])
        return bytes([n, *range(n)])
    if msg in (H.MSG_SELECT_UNSELECT_CARD, H.MSG_SELECT_TRIBUTE):
        return bytes([1, 0])
    if msg == H.MSG_SELECT_COUNTER:
        n = data[6]
        out = bytearray(2 * n)
        out[0:2] = (1).to_bytes(2, "little")
        return bytes(out)
    if msg == H.MSG_SELECT_SUM:
        parsed = parse_select(data)
        nmust = len(parsed["must"])
        pick = next((i for i, row in enumerate(parsed["select"]) if row["value"] == parsed["acc"]), 0)
        return bytes([nmust + 1, *range(nmust), pick])
    if msg == H.MSG_SELECT_CHAIN:
        return struct.pack("<i", -1)  # do not activate a chain link
    if msg in (12, 13):  # EFFECTYN, YESNO
        return bytes([1])
    if msg == 14:  # OPTION
        return bytes([0])
    if msg == 19:  # POSITION
        return bytes([1])
    if msg in (18, 24):  # PLACE / DISFIELD: `count` triples of player, location, sequence
        # A Set asks for one place with count 0 (operations.cpp sset) or 1; use our first SZONE.
        return bytes([0, H.LOCATION_SZONE, 0])
    if msg == 10:  # BATTLECMD
        return struct.pack("<i", 3)
    return None


def _status_case(duel: Duel) -> dict:
    seq = None
    for candidate in range(5):
        n, _ = duel.card_query(0, H.LOCATION_SZONE, candidate, H.QUERY_CODE)
        if n > 4:
            seq = candidate
            break
    if seq is None:
        raise AssertionError("the Set spell is not in the SZONE")
    n_old, data_old = duel.card_query(0, H.LOCATION_SZONE, seq, H.QUERY_STATUS)
    if n_old != 12:
        raise AssertionError(f"legacy QUERY_STATUS length {n_old} != 12")
    old = int.from_bytes(data_old[8:12], "little")
    n_full, data_full = duel.card_query(0, H.LOCATION_SZONE, seq, H.QUERY_STATUS_FULL)
    if n_full != 12:
        raise AssertionError(f"QUERY_STATUS_FULL length {n_full} != 12")
    full = int.from_bytes(data_full[8:12], "little")
    if old != (full & H.OLD_STATUS_MASK):
        raise AssertionError(f"legacy status {old:#x} != raw status {full:#x} & old mask")
    if full & ~H.OLD_STATUS_MASK == 0:
        raise AssertionError(f"raw status {full:#x} has no bit outside the legacy mask")
    n_id, data_id = duel.card_query(0, H.LOCATION_SZONE, seq, H.QUERY_CARDID)
    if n_id != 16:
        raise AssertionError(f"QUERY_CARDID length {n_id} != 16")
    cardid = int.from_bytes(data_id[8:16], "little")
    nfield, fdata = duel.qb.field_card(duel.L, duel.pd, 0, H.LOCATION_SZONE, H.QUERY_CARDID, 0)
    if nfield < 16 or int.from_bytes(fdata[8:16], "little") != cardid:
        raise AssertionError("QUERY_CARDID differs between query_card and query_field_card")
    nmix, mix = duel.card_query(0, H.LOCATION_SZONE, seq, H.QUERY_CODE | H.QUERY_STATUS | H.EXT_FLAGS)
    if nmix != 8 + 4 + 4 + 12:
        raise AssertionError(f"mixed uncached record length {nmix} != 28")
    tail = H.decode_ext_tail(mix, 16)
    if tail.get("status_full") != full or tail.get("cardid") != cardid:
        raise AssertionError(f"mixed extension tail {tail} != cardid {cardid}/status {full}")
    nmix1, mix1 = duel.qb.card(duel.L, duel.pd, 0, H.LOCATION_SZONE, seq, H.QUERY_ATTACK | H.EXT_FLAGS, 1)
    nmix2, mix2 = duel.qb.card(duel.L, duel.pd, 0, H.LOCATION_SZONE, seq, H.QUERY_ATTACK | H.EXT_FLAGS, 1)
    if nmix1 != 8 + 4 + 12:
        raise AssertionError(f"first cached mixed record length {nmix1} != 24")
    if nmix2 != 8 + 12:
        raise AssertionError(f"second cached mixed record length {nmix2} != 20 (extension must still be written)")
    tail1 = H.decode_ext_tail(mix1, 12)
    tail2 = H.decode_ext_tail(mix2, 8)
    if tail1.get("status_full") != full or tail2.get("status_full") != full:
        raise AssertionError("cached mixed records lost the raw status")
    if tail1.get("cardid") != cardid or tail2.get("cardid") != cardid:
        raise AssertionError("cached mixed records lost the card ID")
    return {"status_old": old, "status_full": full, "cardid": cardid}


def run(lib: Path) -> dict:
    results = {}
    cases = [
        ("card", dict(hand=[STARTER_CARD], deck=[DUPE_A] * 10 + [DUPE_B] * 6 + [FILLER] * 10), H.MSG_SELECT_CARD,
         {}),
        ("unselect_card", dict(hand=[STARTER_UNSELECT], deck=[DUPE_A] * 8 + [DUPE_B] * 8 + [FILLER] * 10),
         H.MSG_SELECT_UNSELECT_CARD, {}),
        ("tribute", dict(hand=[TRIBUTE_TARGET], deck=[FILLER] * 20,
                         mzone=[(FILLER, POS_FACEUP_ATTACK)] * 3), H.MSG_SELECT_TRIBUTE, {}),
        ("counter", dict(hand=[STARTER_COUNTER], deck=[FILLER] * 20,
                         mzone=[(COUNTER_MONSTER, POS_FACEUP_ATTACK)] * 2), H.MSG_SELECT_COUNTER, {}),
        ("sum", dict(hand=[STARTER_SUM], deck=[FILLER] * 20,
                     mzone=[(SUM_MONSTER, POS_FACEUP_ATTACK)] * 2), H.MSG_SELECT_SUM, {}),
        ("card_then_chain", dict(hand=[STARTER_CHAIN], deck=[TRIGGER_MONSTER] * 8 + [FILLER] * 10),
         H.MSG_SELECT_CARD, {"chain_after": True}),
        ("status_cardid", dict(hand=[STARTER_CARD], deck=[FILLER] * 20), -1, {"status_after_set": True}),
    ]  # fmt: skip
    for name, setup, target, kwargs in cases:
        duel = Duel(lib)
        try:
            duel.start(**setup)
            results[name] = _run_until_select(duel, target, **kwargs)
        finally:
            duel.close()
    return results
