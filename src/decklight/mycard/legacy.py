"""Read MyCard's (Fluorohydride ygopro-core) message buffers and responses in our terms (the
database plan).

The old core concatenates messages with no size prefix, so a buffer is split by knowing every message's
length (`ygopro/gframe/single_duel.cpp` `Analyze`; `core/playerop.cpp` for the selects). Old layouts differ
from EDOPro's (`engine/messages.py`):
- card lists use `code u32, con u8, loc u8, seq u8` or `code u32, info_location u32` (c | l<<8 | s<<16 | pos<<24);
- counts are u8, descriptions u32;
- idle/battle activations flag a field-only effect in bit 31 of the code (EDOPro: client_mode RESOLVE);
  the RESET mode is not sent there (only in SELECT_CHAIN), so those options read client_mode 0;
- SELECT_SUM's mode byte comes before the player.
Message type numbers are the same as ours (all 93 checked, NOTEBOOK 2026-11-16).

`parse_select` turns an old select into the `engine.messages` dataclass, so `make_decision` builds the very
options our policy would see; `match` finds the picks that reproduce the human's old-format response.
"""

from __future__ import annotations

import copy
import os
import struct
from pathlib import Path

import numpy as np

from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine.actions import Decision, Kind
from decklight.engine.messages import CardRef, ChainOption

# Fixed lengths after the type byte.
_FIXED = {
    C.MSG_RETRY: 0, C.MSG_HINT: 6, C.MSG_WIN: 2, C.MSG_SHUFFLE_DECK: 1, C.MSG_REFRESH_DECK: 1,
    C.MSG_SWAP_GRAVE_DECK: 1, C.MSG_REVERSE_DECK: 0, C.MSG_DECK_TOP: 6, C.MSG_NEW_TURN: 1, C.MSG_NEW_PHASE: 2,
    C.MSG_MOVE: 16, C.MSG_POS_CHANGE: 9, C.MSG_SET: 8, C.MSG_SWAP: 16, C.MSG_FIELD_DISABLED: 4,
    C.MSG_SUMMONING: 8, C.MSG_SUMMONED: 0, C.MSG_SPSUMMONING: 8, C.MSG_SPSUMMONED: 0, C.MSG_FLIPSUMMONING: 8,
    C.MSG_FLIPSUMMONED: 0, C.MSG_CHAINING: 16, C.MSG_CHAINED: 1, C.MSG_CHAIN_SOLVING: 1, C.MSG_CHAIN_SOLVED: 1,
    C.MSG_CHAIN_END: 0, C.MSG_CHAIN_NEGATED: 1, C.MSG_CHAIN_DISABLED: 1, C.MSG_DAMAGE: 5, C.MSG_RECOVER: 5,
    C.MSG_EQUIP: 8, C.MSG_LPUPDATE: 5, C.MSG_UNEQUIP: 4, C.MSG_CARD_TARGET: 8, C.MSG_CANCEL_TARGET: 8,
    C.MSG_PAY_LPCOST: 5, C.MSG_ADD_COUNTER: 7, C.MSG_REMOVE_COUNTER: 7, C.MSG_ATTACK: 8, C.MSG_BATTLE: 26,
    C.MSG_ATTACK_DISABLED: 0, C.MSG_DAMAGE_STEP_START: 0, C.MSG_DAMAGE_STEP_END: 0, C.MSG_MISSED_EFFECT: 8,
    C.MSG_HAND_RES: 1, C.MSG_CARD_HINT: 9, C.MSG_PLAYER_HINT: 6, C.MSG_MATCH_KILL: 4, C.MSG_TAG_SWAP: None,
    C.MSG_SELECT_EFFECTYN: 13, C.MSG_SELECT_YESNO: 5, C.MSG_SELECT_PLACE: 6, C.MSG_SELECT_DISFIELD: 6,
    C.MSG_SELECT_POSITION: 6, C.MSG_ANNOUNCE_RACE: 6, C.MSG_ANNOUNCE_ATTRIB: 6, C.MSG_ROCK_PAPER_SCISSORS: 1,
}  # fmt: skip


def _length(b: bytes, p: int) -> int:
    """Length of the message at `b[p]` (type byte included)."""
    t = b[p]
    n = _FIXED.get(t, -1)
    if n is None:
        raise ValueError(f"old message {t} (tag duel) not supported")
    if n >= 0:
        return 1 + n
    u8 = lambda o: b[p + o]
    match t:
        case C.MSG_SELECT_BATTLECMD:
            o = 2
            o += 1 + 11 * u8(o)
            o += 1 + 8 * u8(o)
            return o + 2
        case C.MSG_SELECT_IDLECMD:
            o = 2
            for _ in range(5):
                o += 1 + 7 * u8(o)
            o += 1 + 11 * u8(o)
            return o + 3
        case C.MSG_SELECT_OPTION | C.MSG_ANNOUNCE_CARD | C.MSG_ANNOUNCE_NUMBER:
            return 3 + 4 * u8(2)
        case C.MSG_SELECT_CARD:
            return 6 + 8 * u8(5)
        case C.MSG_SELECT_TRIBUTE:
            return 6 + 8 * u8(5)
        case C.MSG_SELECT_UNSELECT_CARD:
            o = 7 + 8 * u8(6)
            return o + 1 + 8 * u8(o)
        case C.MSG_SELECT_CHAIN:
            return 12 + 14 * u8(2)
        case C.MSG_SELECT_COUNTER:
            return 7 + 9 * u8(6)
        case C.MSG_SELECT_SUM:
            o = 9
            o += 1 + 11 * u8(o)
            return o + 1 + 11 * u8(o)
        case C.MSG_SORT_CARD | C.MSG_CONFIRM_DECKTOP | C.MSG_CONFIRM_EXTRATOP:
            return 3 + 7 * u8(2)
        case C.MSG_CONFIRM_CARDS:
            return 4 + 7 * u8(3)
        case (
            C.MSG_SHUFFLE_HAND
            | C.MSG_SHUFFLE_EXTRA
            | C.MSG_CARD_SELECTED
            | C.MSG_RANDOM_SELECTED
            | C.MSG_DRAW
        ):
            return 3 + 4 * u8(2)
        case C.MSG_BECOME_TARGET:
            return 2 + 4 * u8(1)
        case C.MSG_SHUFFLE_SET_CARD:
            return 3 + 8 * u8(2)
        case C.MSG_TOSS_COIN | C.MSG_TOSS_DICE:
            return 3 + u8(2)
        case C.MSG_AI_NAME | C.MSG_SHOW_HINT:
            return 3 + struct.unpack_from("<H", b, p + 1)[0] + 1
    raise ValueError(f"old message type {t} has no known length")


def split(buf: bytes) -> list[bytes]:
    """One process() buffer → its messages. Raises if the lengths do not add up to the buffer."""
    out, p = [], 0
    while p < len(buf):
        n = _length(buf, p)
        if p + n > len(buf):
            raise ValueError(f"message {buf[p]} at {p} needs {n} bytes, buffer has {len(buf) - p}")
        out.append(buf[p : p + n])
        p += n
    return out


class _R:
    __slots__ = ("b", "p")

    def __init__(self, b: bytes) -> None:
        self.b, self.p = b, 1

    def u8(self) -> int:
        self.p += 1
        return self.b[self.p - 1]

    def u16(self) -> int:
        self.p += 2
        return struct.unpack_from("<H", self.b, self.p - 2)[0]

    def u32(self) -> int:
        self.p += 4
        return struct.unpack_from("<I", self.b, self.p - 4)[0]

    def seq8(self, code: int | None = None) -> CardRef:
        code = self.u32() if code is None else code
        return CardRef(code, self.u8(), self.u8(), self.u8())

    def info(self, code: int | None = None) -> CardRef:
        code = self.u32() if code is None else code
        v = self.u32()
        return CardRef(code, v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, v >> 24)

    def act(self) -> ChainOption:  # idle/battle activatable: bit 31 of the code = field-only (RESOLVE)
        code = self.u32()
        card = self.seq8(code & 0x7FFFFFFF)
        return ChainOption(card, self.u32(), 1 if code & 0x80000000 else 0)

    def n(self, fn):
        return [fn() for _ in range(self.u8())]


def parse_select(raw: bytes) -> M.Select:
    """An old-format select message as the `engine.messages` dataclass `make_decision` takes."""
    t, r = raw[0], _R(raw)
    match t:
        case C.MSG_SELECT_IDLECMD:
            p = r.u8()
            lists = [r.n(r.seq8) for _ in range(5)] + [r.n(r.act)]
            return M.SelectIdleCmd(t, raw, p, *lists, bool(r.u8()), bool(r.u8()), bool(r.u8()))
        case C.MSG_SELECT_BATTLECMD:
            p = r.u8()
            acts = r.n(r.act)
            atks = r.n(lambda: (r.seq8(), bool(r.u8())))
            return M.SelectBattleCmd(t, raw, p, acts, atks, bool(r.u8()), bool(r.u8()))
        case C.MSG_SELECT_EFFECTYN:
            return M.SelectEffectYn(t, raw, r.u8(), r.info(), r.u32())
        case C.MSG_SELECT_YESNO:
            return M.SelectYesNo(t, raw, r.u8(), r.u32())
        case C.MSG_SELECT_OPTION:
            p = r.u8()
            return M.SelectOption(t, raw, p, r.n(r.u32))
        case C.MSG_SELECT_CARD:
            p, cancel, mn, mx = r.u8(), bool(r.u8()), r.u8(), r.u8()
            return M.SelectCard(t, raw, p, cancel, mn, mx, r.n(r.info))
        case C.MSG_SELECT_UNSELECT_CARD:
            p, fin, cancel, mn, mx = r.u8(), bool(r.u8()), bool(r.u8()), r.u8(), r.u8()
            sel = r.n(r.info)
            return M.SelectUnselectCard(t, raw, p, fin, cancel, mn, mx, sel, r.n(r.info))
        case C.MSG_SELECT_CHAIN:
            p, count, spe, h1, h2 = r.u8(), r.u8(), r.u8(), r.u32(), r.u32()
            chains, forced = [], False
            for _ in range(count):
                mode, f = r.u8(), r.u8()
                forced |= bool(f)
                card = r.info()
                chains.append(ChainOption(card, r.u32(), mode))
            return M.SelectChain(t, raw, p, spe, forced, h1, h2, chains)
        case C.MSG_SELECT_PLACE | C.MSG_SELECT_DISFIELD:
            p, count = r.u8(), r.u8()  # count 0 = one zone, cancel allowed (old pendulum placement)
            return M.SelectPlace(t, raw, p, max(count, 1), r.u32())
        case C.MSG_SELECT_POSITION:
            return M.SelectPosition(t, raw, r.u8(), r.u32(), r.u8())
        case C.MSG_SELECT_TRIBUTE:
            p, cancel, mn, mx = r.u8(), bool(r.u8()), r.u8(), r.u8()
            return M.SelectTribute(t, raw, p, cancel, mn, mx, r.n(lambda: (r.seq8(), r.u8())))
        case C.MSG_SELECT_COUNTER:
            p, ctype, count = r.u8(), r.u16(), r.u16()
            return M.SelectCounter(t, raw, p, ctype, count, r.n(lambda: (r.seq8(), r.u16())))
        case C.MSG_SELECT_SUM:
            at_least, p, acc, mn, mx = bool(r.u8()), r.u8(), r.u32(), r.u8(), r.u8()
            must = r.n(lambda: (r.seq8(), r.u32()))
            return M.SelectSum(t, raw, p, at_least, acc, mn, mx, must, r.n(lambda: (r.seq8(), r.u32())))
        case C.MSG_SORT_CARD:
            p = r.u8()
            return M.SortCards(t, raw, p, r.n(r.seq8))
        case C.MSG_ANNOUNCE_RACE:
            return M.AnnounceRace(t, raw, r.u8(), r.u8(), r.u32())
        case C.MSG_ANNOUNCE_ATTRIB:
            return M.AnnounceAttrib(t, raw, r.u8(), r.u8(), r.u32())
        case C.MSG_ANNOUNCE_CARD:
            p = r.u8()
            return M.AnnounceCard(t, raw, p, r.n(r.u32))
        case C.MSG_ANNOUNCE_NUMBER:
            p = r.u8()
            return M.AnnounceNumber(t, raw, p, r.n(r.u32))
        case C.MSG_ROCK_PAPER_SCISSORS:
            return M.RockPaperScissors(t, raw, r.u8())
    raise ValueError(f"old message type {t} is not a select")


_CARD_SETS = (C.MSG_SELECT_CARD, C.MSG_SELECT_TRIBUTE, C.MSG_SELECT_SUM)


def old_meaning(msg: M.Select, resp: bytes) -> tuple:
    """The human's old-format response, normalised (`core/playerop.cpp` reads)."""
    t = msg.type
    i32 = struct.unpack_from("<i", resp.ljust(4, b"\0"))[0]
    if t in _CARD_SETS:
        if i32 == -1:
            return ("cancel",)
        n = resp[0]
        skip = (
            len(msg.must) if t == C.MSG_SELECT_SUM else 0
        )  # sum: the first entries stand for the must cards
        return ("cards", tuple(sorted(resp[1 + skip : 1 + n])))
    if t == C.MSG_SELECT_UNSELECT_CARD:
        return ("cancel",) if i32 == -1 else ("pick", resp[1])
    if t in (C.MSG_SELECT_PLACE, C.MSG_SELECT_DISFIELD):
        return ("zones", tuple(sorted(tuple(resp[i : i + 3]) for i in range(0, 3 * msg.count, 3))))
    if t == C.MSG_SORT_CARD:
        return ("sort", None) if resp[0] == 0xFF else ("sort", tuple(resp[: len(msg.cards)]))
    if t == C.MSG_SELECT_COUNTER:
        return ("counters", struct.unpack_from(f"<{len(msg.cards)}h", resp))
    return ("int", i32)


def new_meaning(msg: M.Select, resp: bytes) -> tuple:
    """One of our (EDOPro-format, `engine/responses.py`) responses, normalised the same way."""
    t = msg.type
    i32 = struct.unpack_from("<i", resp.ljust(4, b"\0"))[0]
    if t in _CARD_SETS:
        if i32 == -1:
            return ("cancel",)
        n = struct.unpack_from("<I", resp, 4)[0]
        return ("cards", tuple(sorted(resp[8 : 8 + n])))
    if t == C.MSG_SELECT_UNSELECT_CARD:
        return ("cancel",) if i32 == -1 else ("pick", struct.unpack_from("<i", resp, 4)[0])
    if t in (C.MSG_SELECT_PLACE, C.MSG_SELECT_DISFIELD):
        return ("zones", tuple(sorted(tuple(resp[i : i + 3]) for i in range(0, len(resp), 3))))
    if t == C.MSG_SORT_CARD:
        return ("sort", None) if resp[:1] == b"\xff" else ("sort", tuple(resp))
    if t == C.MSG_SELECT_COUNTER:
        return ("counters", struct.unpack_from(f"<{len(resp) // 2}h", resp))
    if t == C.MSG_ANNOUNCE_RACE:
        return ("int", struct.unpack_from("<q", resp)[0])
    return ("int", i32)


def _prefer(opts, target: tuple) -> list[int]:
    """Option order for the search: options consistent with the target first (cards picked, the finish)."""
    order = list(range(len(opts)))
    if target[0] == "cards":
        return sorted(order, key=lambda i: (opts[i].kind != Kind.SELECT, i))
    return order


def match(dec: Decision, msg: M.Select, resp: bytes, max_nodes: int = 2000) -> list[int] | None:
    """The picks (option indices per step) whose response means the same as the human's `resp`, or None."""
    target = old_meaning(msg, resp)
    nodes = 0

    def dfs(d: Decision, path: list[int]) -> list[int] | None:
        nonlocal nodes
        opts = d.options()
        for i in _prefer(opts, target):
            nodes += 1
            if nodes > max_nodes:
                return None
            o = opts[i]
            if target[0] == "cards" and o.kind == Kind.SELECT:  # prune: a card outside the human's set
                ref_list = [c for c, _ in msg.cards] if msg.type != C.MSG_SELECT_CARD else msg.cards
                if o.card is not None and o.card in ref_list and ref_list.index(o.card) not in target[1]:
                    continue
            d2 = copy.deepcopy(d)
            out = d2.choose(i)
            if out is not None:
                if new_meaning(msg, out) == target:
                    return path + [i]
                continue
            got = dfs(d2, path + [i])
            if got is not None:
                return got
        return None

    return dfs(dec, [])


# --- non-select messages: old → EDOPro layout (`engine/messages.py`, `edopro/filter.py`, `play/stream.py`) ---

_SAME = frozenset({
    C.MSG_RETRY, C.MSG_WIN, C.MSG_NEW_TURN, C.MSG_NEW_PHASE, C.MSG_SHUFFLE_DECK, C.MSG_REVERSE_DECK,
    C.MSG_POS_CHANGE, C.MSG_FIELD_DISABLED, C.MSG_SUMMONED, C.MSG_SPSUMMONED, C.MSG_FLIPSUMMONED, C.MSG_CHAINED,
    C.MSG_CHAIN_SOLVING, C.MSG_CHAIN_SOLVED, C.MSG_CHAIN_END, C.MSG_CHAIN_NEGATED, C.MSG_CHAIN_DISABLED,
    C.MSG_DAMAGE, C.MSG_RECOVER, C.MSG_LPUPDATE, C.MSG_PAY_LPCOST, C.MSG_ADD_COUNTER, C.MSG_REMOVE_COUNTER,
    C.MSG_ATTACK_DISABLED, C.MSG_DAMAGE_STEP_START, C.MSG_DAMAGE_STEP_END, C.MSG_TOSS_COIN, C.MSG_TOSS_DICE,
    C.MSG_HAND_RES, C.MSG_MATCH_KILL,
})  # fmt: skip
_DROP = frozenset({C.MSG_AI_NAME, C.MSG_SHOW_HINT, C.MSG_REFRESH_DECK, C.MSG_RELOAD_FIELD})
_FACEUP_BIT = 0x80000000  # DRAW / DECK_TOP: the old core flags a face-up card in the code


def _loc(b: bytes, o: int) -> bytes:
    """Old packed location (con, loc, seq, pos/overlay index as u8) → EDOPro loc_info (10 bytes)."""
    return struct.pack("<BBII", b[o], b[o + 1], b[o + 2], b[o + 3])


def _u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


def _code_pos(v: int) -> bytes:
    """DECK_TOP's legacy projection (position is not determined by the flag; a caller with writer-time
    context must override it). Kept for the existing live path."""
    return struct.pack(
        "<II", v & 0x7FFFFFFF, C.POS_FACEUP_ATTACK if v & _FACEUP_BIT else C.POS_FACEDOWN_DEFENSE
    )


def _draw_pos(v: int) -> bytes:
    """MSG_DRAW: MyCard sends only a face-up bit; EDOPro writes the writer-defined position. A drawn card is
    POS_FACEUP (0x05) when the bit is set and POS_FACEDOWN (0x0A) otherwise (ADR 0013 §2b.2; the EDOPro
    draw writer writes the same values for a face-down deck card)."""
    return struct.pack("<II", v & 0x7FFFFFFF, C.POS_FACEUP if v & _FACEUP_BIT else C.POS_FACEDOWN)


def translate(raw: bytes) -> bytes | None:
    """One old non-select message in EDOPro's layout (None: no EDOPro counterpart, dropped)."""
    t, b = raw[0], raw
    head = bytes([t])
    if t in _SAME:
        return raw
    if t in _DROP:
        return None
    match t:
        case C.MSG_HINT | C.MSG_PLAYER_HINT:
            return head + b[1:3] + struct.pack("<Q", _u32(b, 3))
        case C.MSG_CARD_HINT:
            return head + _loc(b, 1) + b[5:6] + struct.pack("<Q", _u32(b, 6))
        case C.MSG_MOVE:
            return head + b[1:5] + _loc(b, 5) + _loc(b, 9) + b[13:17]
        case C.MSG_SET | C.MSG_SUMMONING | C.MSG_FLIPSUMMONING:
            return head + b[1:5] + _loc(b, 5)
        case C.MSG_SPSUMMONING:
            # EDOPro redacts a face-down special summon's code to 0 (operations.cpp:3144-3148);
            # MyCard writes the real code. The canonical record is EDOPro's, so the code is hidden.
            code = 0 if b[8] & C.POS_FACEDOWN else _u32(b, 1)
            return head + struct.pack("<I", code) + _loc(b, 5)
        case C.MSG_SWAP:
            return head + b[1:5] + _loc(b, 5) + b[9:13] + _loc(b, 13)
        case C.MSG_CHAINING:
            cc, cl, cs = b[9], b[10], b[11]
            return head + b[1:5] + _loc(b, 5) + struct.pack("<BBIQI", cc, cl, cs, _u32(b, 12), b[16])
        case C.MSG_DRAW:
            n = b[2]
            return (
                head
                + b[1:2]
                + struct.pack("<I", n)
                + b"".join(_draw_pos(_u32(b, 3 + 4 * i)) for i in range(n))
            )
        case C.MSG_SHUFFLE_HAND | C.MSG_SHUFFLE_EXTRA:
            n = b[2]
            return head + b[1:2] + struct.pack("<I", n) + b[3 : 3 + 4 * n]
        case C.MSG_CONFIRM_DECKTOP | C.MSG_CONFIRM_EXTRATOP | C.MSG_CONFIRM_CARDS:
            o = 3 if t == C.MSG_CONFIRM_CARDS else 2  # CONFIRM_CARDS: player, skip_panel u8, count
            n = b[o]
            rows = b"".join(
                b[o + 1 + 7 * i : o + 7 + 7 * i] + struct.pack("<I", b[o + 7 + 7 * i]) for i in range(n)
            )
            return head + b[1:2] + struct.pack("<I", n) + rows
        case C.MSG_DECK_TOP:
            return head + b[1:2] + struct.pack("<I", b[2]) + _code_pos(_u32(b, 3))
        case C.MSG_SHUFFLE_SET_CARD:
            n = b[2]
            return head + b[1:3] + b"".join(_loc(b, 3 + 4 * i) for i in range(2 * n))
        case C.MSG_BECOME_TARGET:
            n = b[1]
            return head + struct.pack("<I", n) + b"".join(_loc(b, 2 + 4 * i) for i in range(n))
        case C.MSG_CARD_SELECTED | C.MSG_RANDOM_SELECTED:
            n = b[2]
            return head + b[1:2] + struct.pack("<I", n) + b"".join(_loc(b, 3 + 4 * i) for i in range(n))
        case C.MSG_EQUIP | C.MSG_CARD_TARGET | C.MSG_CANCEL_TARGET | C.MSG_ATTACK:
            return head + _loc(b, 1) + _loc(b, 5)
        case C.MSG_UNEQUIP:
            return head + _loc(b, 1)
        case C.MSG_BATTLE:
            return head + _loc(b, 1) + b[5:14] + _loc(b, 14) + b[18:27]
        case C.MSG_MISSED_EFFECT:
            return head + _loc(b, 1) + b[5:9]
        case C.MSG_SWAP_GRAVE_DECK:
            return raw  # EDOPro appends an extra-deck bitmask; our readers use the player byte only
    raise ValueError(f"old message type {t} has no translation")


def hide_select(msg: M.Select) -> M.Select:
    """What the server shows the chooser: opponent cards' codes zeroed in card selections
    (`single_duel.cpp` Analyze; `edopro/filter.py` does the same on EDOPro bytes)."""

    def h(c: CardRef) -> CardRef:
        return c if c.controller == msg.player else c._replace(code=0)

    if isinstance(msg, M.SelectCard):
        msg.cards = [h(c) for c in msg.cards]
    elif isinstance(msg, M.SelectTribute):
        msg.cards = [(h(c), p) for c, p in msg.cards]
    elif isinstance(msg, M.SelectUnselectCard):
        msg.selectable = [h(c) for c in msg.selectable]
        msg.unselectable = [h(c) for c in msg.unselectable]
    return msg


# --- board queries (old `query_field_card` / `card::get_infos`, use_cache 0) ---

QUERY_FLAGS = (
    C.QUERY_CODE | C.QUERY_POSITION | C.QUERY_TYPE | C.QUERY_LEVEL | C.QUERY_RANK | C.QUERY_ATTRIBUTE | C.QUERY_RACE
    | C.QUERY_ATTACK | C.QUERY_DEFENSE | C.QUERY_BASE_ATTACK | C.QUERY_BASE_DEFENSE | C.QUERY_OVERLAY_CARD
    | C.QUERY_OWNER | C.QUERY_STATUS | C.QUERY_LSCALE | C.QUERY_RSCALE | C.QUERY_LINK
)  # fmt: skip
_ORDER = (
    (C.QUERY_CODE, "code"), (C.QUERY_POSITION, "position"), (C.QUERY_TYPE, "type"), (C.QUERY_LEVEL, "level"),
    (C.QUERY_RANK, "rank"), (C.QUERY_ATTRIBUTE, "attribute"), (C.QUERY_RACE, "race"), (C.QUERY_ATTACK, "attack"),
    (C.QUERY_DEFENSE, "defense"), (C.QUERY_BASE_ATTACK, "base_attack"), (C.QUERY_BASE_DEFENSE, "base_defense"),
)  # fmt: skip
LEN_EMPTY = 4


def parse_field(buf: bytes, player: int, location: int) -> list:
    """`query_field_card(..., QUERY_FLAGS, use_cache=0)` → CardState rows (None = empty zone)."""
    from decklight.engine.query import CardState

    out, p, i = [], 0, 0
    while p < len(buf):
        n = _u32(buf, p)
        if n == LEN_EMPTY:
            out.append(None)
            p, i = p + 4, i + 1
            continue
        flag = _u32(buf, p + 4)
        if flag != QUERY_FLAGS:
            raise ValueError(f"query flag {flag:#x} != {QUERY_FLAGS:#x} (cache in use?)")
        q, card = p + 8, CardState(player, location, i)
        for bit, name in _ORDER:
            v = struct.unpack_from("<i" if "attack" in name or "defense" in name else "<I", buf, q)[0]
            q += 4
            if name == "position":
                card.position = v >> 24  # get_public_info_location: c | l<<8 | s<<16 | pos<<24
            else:
                setattr(card, name, v)
        k = _u32(buf, q)
        card.overlay = struct.unpack_from(f"<{k}I", buf, q + 4)
        q += 4 + 4 * k
        card.owner, card.status, card.lscale, card.rscale, card.link, card.link_marker = struct.unpack_from(
            "<6I", buf, q
        )
        q += 24
        if q != p + n:
            raise ValueError(f"card record {i} at {location:#x}: parsed {q - p} of {n} bytes")
        # EDOPro's QUERY_IS_PUBLIC: a hand card revealed for good (face-up in the hand in the old core)
        card.public = location == C.LOCATION_HAND and bool(card.position & C.POS_FACEUP)
        out.append(card)
        p, i = p + n, i + 1
    return out


# --- card codes: MyCard's alt-art prints and OCG pre-release ids -> our codes (YGO_CODE_MAP; private data) ---

# The map is private data (per-card deck counts from the database's games) and lives outside this repository, so the
# public code never hard-codes its path: export YGO_CODE_MAP to the code_map.tsv the private build writes.
CODE_MAP_ENV = "YGO_CODE_MAP"


def load_code_map(path: Path | None = None) -> dict[int, int]:
    env = os.environ.get(CODE_MAP_ENV)
    path = path if path is not None else Path(env or "")
    if not path.is_file():
        where = str(path) if str(path) else CODE_MAP_ENV
        raise FileNotFoundError(
            f"{where}: MyCard's code map is not here. It is private data, kept outside this repository; "
            f"export {CODE_MAP_ENV} to the code_map.tsv file the private build writes"
        )
    lines = path.read_text().splitlines()[1:]
    return {int(c): int(o) for c, o, *_ in (ln.split("\t") for ln in lines)}


def remap_codes(obs: dict, code_map: dict[int, int]) -> int:
    """Rewrite the obs code columns (`engine.obs.CODE_COLUMNS`) in place; returns how many entries changed."""
    from decklight.engine.obs import CODE_COLUMNS

    old = np.array(sorted(code_map), dtype=np.int64)
    new = np.array([code_map[c] for c in old], dtype=np.int64)
    n = 0
    for e in CODE_COLUMNS:
        a = obs.get(e["key"])
        if a is None:
            continue
        col = a[..., e["col"]].astype(np.int64)
        i = np.searchsorted(old, col).clip(max=len(old) - 1)
        hit = old[i] == col
        if hit.any():
            n += int(hit.sum())
            a[..., e["col"]] = np.where(hit, new[i], col).astype(a.dtype)
    return n
