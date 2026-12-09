"""Decode MyCard's raw old-format `GAME_MSG` frames into the card facts a seat was told (ADR 0013 v2, step 2).

Written from the writers, not from `mycard/legacy.py`:

- the as-of core, MyCard's `ygopro-core` c87afdda: every message is a type byte followed by fixed u8/u16/u32
  fields (`field.cpp`, `operations.cpp`, `processor.cpp`, `card.cpp`; the selects and the announce pool are in
  `playerop.cpp`, which is byte-identical to the c87afdda tree at `data/cache/mycard/src/build-c87afdd/core/`
  — the four files above were checked identical — while the extracted `build-server-0bce48f4` core tree keeps
  only those four);
- the as-of room server, ygopro `0bce48f4`: `build-server-0bce48f4/src/single_duel.cpp` `Analyze` decides, per
  message, which seat receives it and which code/location bytes it zeroes before forwarding. So a code of 0 here
  is not "no card": it is the seat not being told the code (`MSG_MOVE` to the non-controller of a facedown card,
  the opponent's `MSG_DRAW`, `SHUFFLE_HAND` codes, a SELECT_CARD option outside the chooser's control, ...).
  `ShouldHideFacedownCode` / `StripRevealFlag` are inline helpers of the same server (`netserver.h:37,41`, a
  TODO-marked protocol shim): a facedown, unrevealed position hides the code and the `POS_REVEAL` bit is removed
  from every on-field location byte the server forwards.

A frame is one message: `Analyze` forwards `offset..pbuf` per message. `decode` therefore parses exactly the
frame it was given and raises `RawFactError` when the type has no writer here (TAG/unused types) or when the
parsed length is not the frame's length. Nothing is skipped silently.

Lengths are the writers' own arithmetic; every layout below was read off the writer and, independently, the
paired writer fixtures under `tests/fixtures/backend/mycard/` pin the same byte counts.

`CardFact` is the fact shape the comparator uses: `(code, controller, location, sequence, position)` where
`code == 0` means the seat was not told a code, `sequence is None` means the message named no slot (a draw, a
shuffle list, an announce pool), and `location` keeps the core's `LOCATION_OVERLAY` bit (0x80) when the slot is
an extra-deck material rather than a pile/zone row. `role` says what the message did to the slot, which is what
makes a fact "still current":

- `set`    the writer names this slot as now holding `code` (a move destination, a summon, a confirm row, ...);
- `source` the writer names this slot as the card's *previous* location (`MSG_MOVE` only): the card left it;
- `ref`    the writer names the slot but discloses nothing about its identity (a target, an equip, a hint);
- `code`   a code with no slot (draw, shuffle list, announce pool, `MSG_DECK_TOP`, `SELECT_POSITION`);
- `shuffle` a list pile was reordered: every earlier slot fact about that pile is stale.
"""

from __future__ import annotations

import struct
from typing import NamedTuple

from decklight.engine import constants as C


class RawFactError(ValueError):
    """A frame that the as-of writers cannot have produced."""


class CardFact(NamedTuple):
    """One fact a seat was delivered. `role` is the slot effect (see the module docstring)."""

    code: int
    controller: int | None
    location: int | None
    sequence: int | None
    position: int | None
    role: str = "set"


HOST_ONLY = frozenset({C.MSG_WAITING, C.MSG_START, C.MSG_UPDATE_DATA, C.MSG_UPDATE_CARD})


class _R:
    """Byte reader that refuses to run past the end of the frame."""

    __slots__ = ("b", "p")

    def __init__(self, b: bytes) -> None:
        self.b, self.p = b, 1  # the type byte is consumed by the caller

    def take(self, n: int) -> bytes:
        if self.p + n > len(self.b):
            raise RawFactError(f"{len(self.b)}-byte frame ends inside a field ({self.p}+{n})")
        out = self.b[self.p : self.p + n]
        self.p += n
        return out

    def u8(self) -> int:
        return self.take(1)[0]

    def u16(self) -> int:
        return struct.unpack("<H", self.take(2))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def end(self, t: int) -> None:
        if self.p != len(self.b):
            raise RawFactError(f"type {t}: writer length {self.p} != frame length {len(self.b)}")


def _cut(v: int) -> tuple[int, int, int, int]:
    """`get_info_location()`: c | l<<8 | s<<16 | pos<<24 (card.cpp:389-403)."""
    return v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, (v >> 24) & 0xFF


def _info_fact(code: int, v: int, role: str = "set") -> CardFact:
    con, loc, seq, pos = _cut(v)
    return CardFact(code, con, loc, seq, pos, role)


def _seq_fact(code: int, r: _R, pos: int | None = None, role: str = "set") -> CardFact:
    """`code u32, con u8, loc u8, seq u8` (the select/idle/attack/tribute list entry)."""
    return CardFact(code, r.u8(), r.u8(), r.u8(), pos, role)


def decode(raw: bytes) -> tuple[int, tuple[CardFact, ...]]:
    """`(type, facts)` for one forwarded `GAME_MSG` frame. Raises on an unknown type or a length mismatch.

    Every branch ends with `r.end(t)`: a frame that carries bytes the writer did not write is refused, so a
    type whose layout changed upstream cannot be read as the old one.
    """
    if not raw:
        raise RawFactError("empty frame")
    t, r = raw[0], _R(raw)
    match t:
        # --- no card facts --------------------------------------------------------------------------------
        case C.MSG_RETRY:  # playerop.cpp:77 (no payload)
            pass
        case C.MSG_WIN:  # processor.cpp:4864-4871: player u8, type u8
            r.u8(), r.u8()
        case C.MSG_NEW_TURN:  # processor.cpp:3759-3760
            r.u8()
        case C.MSG_NEW_PHASE:  # processor.cpp:3790-3791
            r.u16()
        case C.MSG_SHUFFLE_DECK:  # field.cpp:993-994: player u8
            r.u8()
        case C.MSG_SWAP_GRAVE_DECK:  # field.cpp:1095-1096: player u8
            r.u8()
        case C.MSG_REVERSE_DECK:  # processor.cpp:5082 (no payload)
            pass
        case C.MSG_REFRESH_DECK:
            raise RawFactError("MSG_REFRESH_DECK has no writer in core c87afdda")
        case C.MSG_SUMMONED:  # operations.cpp:1952
            pass
        case C.MSG_SPSUMMONED:  # operations.cpp:2952, 3188, 3396
            pass
        case C.MSG_FLIPSUMMONED:  # operations.cpp:2061
            pass
        case C.MSG_CHAIN_END:  # processor.cpp:4575 (no payload)
            pass
        case C.MSG_ATTACK_DISABLED:  # processor.cpp:2753 (no payload)
            pass
        case C.MSG_DAMAGE_STEP_START:  # processor.cpp:2835
            pass
        case C.MSG_DAMAGE_STEP_END:  # processor.cpp:3247
            pass
        case C.MSG_CHAINED | C.MSG_CHAIN_SOLVING | C.MSG_CHAIN_SOLVED | C.MSG_CHAIN_NEGATED | C.MSG_CHAIN_DISABLED:
            # processor.cpp:4282, 4399, 4503, 4452; operations.cpp:31, 52: chain count u8
            r.u8()
        case C.MSG_HINT:  # operations.cpp:849-851: hint type u8, player u8, u32 value
            r.u8(), r.u8(), r.u32()
        case C.MSG_PLAYER_HINT:  # field.cpp:1228-1230: player u8, hint type u8, u32 value
            r.u8(), r.u8(), r.u32()
        case C.MSG_ROCK_PAPER_SCISSORS:  # operations.cpp:6518: player u8
            r.u8()
        case C.MSG_HAND_RES:  # operations.cpp:6531-6532: one packed byte
            r.u8()
        case C.MSG_TOSS_COIN | C.MSG_TOSS_DICE:  # operations.cpp:6414-6421, 6482-6490
            r.u8(), r.u8()
            for _ in range(raw[2]):
                r.u8()
        case C.MSG_DAMAGE | C.MSG_RECOVER:  # operations.cpp:528-529, 598-599: player u8, value u32
            r.u8(), r.u32()
        case C.MSG_LPUPDATE:  # libduel.cpp:42-44 (debug.set_player_info): player u8, lp u32
            r.u8(), r.u32()
        case C.MSG_PAY_LPCOST:  # operations.cpp:677-678: player u8, cost u32
            r.u8(), r.u32()
        case C.MSG_ADD_COUNTER | C.MSG_REMOVE_COUNTER:
            # card.cpp:2354-2360, 2376-2382, 1973-1979: countertype u16, con u8, loc u8, seq u8, count u16
            r.u16(), r.u8(), r.u8(), r.u8(), r.u16()
        case C.MSG_FIELD_DISABLED:  # processor.cpp:4663-4664: one u32 location mask
            r.u32()
        case C.MSG_MATCH_KILL:  # operations.cpp:534-535: code u32
            r.u32()
        case C.MSG_ANNOUNCE_RACE | C.MSG_ANNOUNCE_ATTRIB:  # playerop.cpp:803-806, 843-846
            r.u8(), r.u8(), r.u32()
        case C.MSG_SELECT_YESNO:  # playerop.cpp:202-204: player u8, description u32
            r.u8(), r.u32()
        case C.MSG_SELECT_OPTION:  # playerop.cpp:224-227: player u8, count u8, count*u32
            r.u8()
            for _ in range(r.u8()):
                r.u32()
        case C.MSG_SELECT_PLACE | C.MSG_SELECT_DISFIELD:  # playerop.cpp:444-450: player u8, count u8, flag u32
            r.u8(), r.u8(), r.u32()
        case C.MSG_SELECT_POSITION:
            # playerop.cpp:500-504: player u8, code u32, positions u8 -- the code is a card the chooser owns
            r.u8()
            code = r.u32()
            r.u8()
            facts = (CardFact(code, None, None, None, None, "code"),)
            r.end(t)
            return t, facts
        case C.MSG_SORT_CHAIN:
            raise RawFactError("MSG_SORT_CHAIN has no writer in core c87afdda")

        # --- slot identities the seat was told ---------------------------------------------------------------
        case C.MSG_MOVE:
            # card.cpp:1615-1620, field.cpp:265-267,300-302,340-347,443-467, processor.cpp:690-692,
            # operations.cpp:4092-4098,4147-4153,4202-4207,4462-4468,4690-4696:
            # code u32, previous info u32, current info u32, reason u32
            code = r.u32()
            src = r.u32()
            dst = r.u32()
            r.u32()
            facts = (_info_fact(code, src, "source"), _info_fact(code, dst, "set"))
            r.end(t)
            return t, facts
        case C.MSG_SET:  # operations.cpp:2406-2409, 2484-2487, 2612-2615: code u32, info u32
            code, info = r.u32(), r.u32()
            facts = (_info_fact(code, info),)
            r.end(t)
            return t, facts
        case C.MSG_SWAP:
            # field.cpp:443-447: card1 code u32, info1 u32, card2 code u32, info2 u32, written before the swap
            # (`swap_card`, field.cpp:405-420: card1 takes card2's slot and card2 card1's). The server forwards
            # it whole to both seats (single_duel.cpp:1264-1274): both identities are disclosed.
            c1, i1, c2, i2 = r.u32(), r.u32(), r.u32(), r.u32()
            facts = (_info_fact(c2, i1), _info_fact(c1, i2))
            r.end(t)
            return t, facts
        case C.MSG_CHAINING:
            # processor.cpp:4068-4074: code u32, info u32, controler u8, location u8, sequence u8,
            # description u32, chain count u8
            code, info = r.u32(), r.u32()
            r.u8(), r.u8(), r.u8(), r.u32(), r.u8()
            facts = (_info_fact(code, info, "ref"),)
            r.end(t)
            return t, facts
        case C.MSG_SUMMONING:  # operations.cpp:1873-1875: code u32, info u32
            code, info = r.u32(), r.u32()
            facts = (_info_fact(code, info),)
            r.end(t)
            return t, facts
        case C.MSG_SPSUMMONING:  # operations.cpp:2870-2872, 3103-3105, 3305-3307: code u32, public info u32
            code, info = r.u32(), r.u32()
            facts = (_info_fact(code, info),)
            r.end(t)
            return t, facts
        case C.MSG_FLIPSUMMONING:  # operations.cpp:2014-2016: code u32, info u32
            code, info = r.u32(), r.u32()
            facts = (_info_fact(code, info),)
            r.end(t)
            return t, facts
        case C.MSG_POS_CHANGE:
            # operations.cpp:4897-4903: code u32, con u8, loc u8, seq u8, previous position u8, position u8
            code = r.u32()
            con, loc, seq, _prev = r.u8(), r.u8(), r.u8(), r.u8()
            facts = (CardFact(code, con, loc, seq, r.u8()),)
            r.end(t)
            return t, facts
        case C.MSG_CONFIRM_CARDS:
            # operations.cpp:406-410, 2633-2639: viewer u8, skip-panel u8, count u8,
            # count * (code u32, con u8, loc u8, seq u8)
            r.u8(), r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r))
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_CONFIRM_DECKTOP | C.MSG_CONFIRM_EXTRATOP:
            # libduel.cpp:1008-1016 (duel.confirm_decktop), 1030-1038 (duel.confirm_extratop):
            # viewer u8, count u8, count * (code u32, con u8, loc u8, seq u8)
            r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r))
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_CARD_HINT:
            # card.cpp:1903-1906, 1983-1986, 2213-2216: info u32, hint type u8, value u32. The writer sends
            # the slot only; the seat resolves the code from what it already holds there.
            info = r.u32()
            r.u8(), r.u32()
            facts = (_info_fact(0, info, "ref"),)
            r.end(t)
            return t, facts
        case C.MSG_SHUFFLE_SET_CARD:
            # operations.cpp:2656-2668: location u8, count u8, count * info u32, count * u32 (zeroed). Rows
            # are locations only; the server forwards the whole frame to both seats.
            r.u8()
            n = r.u8()
            rows = [_info_fact(0, r.u32(), "ref") for _ in range(n)]
            for _ in range(n):
                r.u32()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_BECOME_TARGET:
            # operations.cpp:87-89, processor.cpp:2623-2625, libduel.cpp:3134-3136,3493-3501,3793-3795:
            # count u8, count * info u32
            facts = tuple(_info_fact(0, r.u32(), "ref") for _ in range(r.u8()))
            r.end(t)
            return t, facts
        case C.MSG_CARD_TARGET | C.MSG_CANCEL_TARGET | C.MSG_EQUIP | C.MSG_ATTACK:
            # card.cpp:2466-2468, 2479-2481, 1524-1527; processor.cpp:2697-2704; libduel.cpp:1691-1698:
            # two info u32 (card then target; MSG_ATTACK's target may be 0)
            first, second = r.u32(), r.u32()
            facts = (_info_fact(0, first, "ref"), _info_fact(0, second, "ref"))
            r.end(t)
            return t, facts
        case C.MSG_UNEQUIP:  # common.h:327: MSG_UNEQUIP is disabled in core c87afdda (never written)
            raise RawFactError("MSG_UNEQUIP has no writer in core c87afdda")
        case C.MSG_BATTLE:
            # processor.cpp:2984-2999: attacker info u32, atk u32, atk def u32, destroy u8, target info u32,
            # target atk u32, target def u32, destroy u8
            first = r.u32()
            r.u32(), r.u32(), r.u8()
            second = r.u32()
            r.u32(), r.u32(), r.u8()
            facts = (_info_fact(0, first, "ref"), _info_fact(0, second, "ref"))
            r.end(t)
            return t, facts
        case C.MSG_MISSED_EFFECT:  # processor.cpp:4613-4614: info u32, handler code u32
            info, code = r.u32(), r.u32()
            facts = (_info_fact(code, info, "ref"),)
            r.end(t)
            return t, facts
        case C.MSG_RANDOM_SELECTED:  # libgroup.cpp:354-358: player u8, count u8, count * info u32
            r.u8()
            facts = tuple(_info_fact(0, r.u32(), "ref") for _ in range(r.u8()))
            r.end(t)
            return t, facts
        case C.MSG_CARD_SELECTED:  # common.h:319: MSG_CARD_SELECTED is disabled in core c87afdda
            raise RawFactError("MSG_CARD_SELECTED has no writer in core c87afdda")
        case C.MSG_DRAW:
            # operations.cpp:400-403: player u8, count u8, count * (code u32 | POS_FACEUP in bit 31). The
            # seat is told a count and codes, never a hand slot, so the facts are code-only.
            player = r.u8()
            n = r.u8()
            rows = []
            for _ in range(n):
                v = r.u32()
                pos = C.POS_FACEUP if v & 0x80000000 else C.POS_FACEDOWN
                rows.append(CardFact(v & 0x7FFFFFFF, player, C.LOCATION_HAND, None, pos, "code"))
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SHUFFLE_HAND | C.MSG_SHUFFLE_EXTRA:
            # field.cpp:976-982: player u8, count u8, count * code u32. The owner's copy carries the codes,
            # the opponent's copy is zeroed (single_duel.cpp:1054-1063, 1072-1081).
            player = r.u8()
            loc = C.LOCATION_HAND if t == C.MSG_SHUFFLE_HAND else C.LOCATION_EXTRA
            shuffle = CardFact(0, player, loc, None, None, "shuffle")
            rows = [CardFact(r.u32(), player, loc, None, None, "code") for _ in range(r.u8())]
            facts = (shuffle, *rows)
            r.end(t)
            return t, facts
        case C.MSG_DECK_TOP:
            # operations.cpp:390-394, 4428-4433, 4679-4684; card.cpp:1578-1585, 1590-1597;
            # field.cpp:999-1004: player u8, drawn-count u8, code u32 (bit 31 = face-up). The deck slot index
            # is the top of that player's deck, which the seat does not know.
            player = r.u8()
            r.u8()
            v = r.u32()
            facts = (CardFact(v & 0x7FFFFFFF, player, C.LOCATION_DECK, None,
                              C.POS_FACEUP_DEFENSE if v & 0x80000000 else None, "code"),)  # fmt: skip
            r.end(t)
            return t, facts

        # --- the selects (their code lists are facts the chooser is given) ------------------------------------
        case C.MSG_SELECT_BATTLECMD:
            # playerop.cpp:33-64: player u8, n u8, n * (code u32, con u8, loc u8, seq u8, description u32),
            # n u8, n * (code u32, con u8, loc u8, seq u8, direct u8), to_m2 u8, to_ep u8
            r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(CardFact(code & 0x7FFFFFFF, r.u8(), r.u8(), r.u8(), None, "code"))
                r.u32()
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(CardFact(code, r.u8(), r.u8(), r.u8(), None, "code"))
                r.u8()
            r.u8(), r.u8()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_IDLECMD:
            # playerop.cpp:85-155: player u8, five lists (n u8 + n * (code u32, con u8, loc u8, seq u8)) for
            # summon/spsummon/reposition/mset/sset, then the activatable list (code with bit 31 = field-only,
            # con u8, loc u8, seq u8, description u32), then to_bp u8, to_ep u8, can_shuffle u8
            r.u8()
            rows = []
            for _ in range(5):
                for _ in range(r.u8()):
                    code = r.u32()
                    rows.append(CardFact(code, r.u8(), r.u8(), r.u8(), None, "code"))
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(CardFact(code & 0x7FFFFFFF, r.u8(), r.u8(), r.u8(), None, "code"))
                r.u32()
            r.u8(), r.u8(), r.u8()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_EFFECTYN:
            # playerop.cpp:181-185: player u8, code u32, info u32, description u32
            r.u8()
            code, info = r.u32(), r.u32()
            r.u32()
            facts = (_info_fact(code, info, "code"),)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_CARD:
            # playerop.cpp:258-270: player u8, cancelable u8, min u8, max u8, count u8,
            # count * (code u32, info u32); the server zeroes the code of every card not the chooser's
            # (single_duel.cpp:899-914).
            r.u8(), r.u8(), r.u8(), r.u8()
            facts = tuple(_info_fact(r.u32(), r.u32(), "code") for _ in range(r.u8()))
            r.end(t)
            return t, facts
        case C.MSG_SELECT_UNSELECT_CARD:
            # playerop.cpp:301-320: player u8, finishable u8, cancelable u8, min u8, max u8, count u8,
            # count * (code u32, info u32), count u8, count * (code u32, info u32)
            r.u8(), r.u8(), r.u8(), r.u8(), r.u8()
            rows = [_info_fact(r.u32(), r.u32(), "code") for _ in range(r.u8())]
            facts = tuple(rows) + tuple(_info_fact(r.u32(), r.u32(), "code") for _ in range(r.u8()))
            r.end(t)
            return t, facts
        case C.MSG_SELECT_CHAIN:
            # playerop.cpp:354-381: player u8, count u8, spe u8, hint u32, hint u32,
            # count * (mode u8, forced u8, code u32, info u32, description u32)
            r.u8()
            n = r.u8()
            r.u8(), r.u32(), r.u32()
            rows = []
            for _ in range(n):
                r.u8(), r.u8()
                code, info = r.u32(), r.u32()
                r.u32()
                rows.append(_info_fact(code, info, "code"))
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_TRIBUTE:
            # playerop.cpp:534-545: player u8, cancelable u8, min u8, max u8, count u8,
            # count * (code u32, con u8, loc u8, seq u8, release param u8)
            r.u8(), r.u8(), r.u8(), r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r, role="code"))
                r.u8()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_COUNTER:
            # playerop.cpp:608-621: player u8, countertype u16, count u16, count u8,
            # count * (code u32, con u8, loc u8, seq u8, counter count u16)
            r.u8(), r.u16(), r.u16()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r, role="code"))
                r.u16()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SELECT_SUM:
            # playerop.cpp:661-690: mode u8 (before the player), player u8, acc u32, min u8, max u8,
            # count u8, count * (code u32, con u8, loc u8, seq u8, sum u32), count u8, count * (same)
            r.u8(), r.u8()
            r.u32(), r.u8(), r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r, role="code"))
                r.u32()
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r, role="code"))
                r.u32()
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_SORT_CARD:
            # playerop.cpp:765-775: player u8, count u8, count * (code u32, con u8, loc u8, seq u8)
            r.u8()
            rows = []
            for _ in range(r.u8()):
                code = r.u32()
                rows.append(_seq_fact(code, r, role="code"))
            facts = tuple(rows)
            r.end(t)
            return t, facts
        case C.MSG_ANNOUNCE_CARD:
            # playerop.cpp:1008-1011: player u8, count u8, count * code u32 (the announce pool; the codes
            # name no slot)
            r.u8()
            facts = tuple(CardFact(r.u32(), None, None, None, None, "code") for _ in range(r.u8()))
            r.end(t)
            return t, facts
        case C.MSG_ANNOUNCE_NUMBER:  # playerop.cpp:1039-1042: player u8, count u8, count * number u32
            r.u8()
            for _ in range(r.u8()):
                r.u32()
        case _:
            raise RawFactError(f"message type {t} has no writer in core c87afdda")

    r.end(t)
    return t, ()


def host_packet(raw: bytes) -> str:
    """Verify one server-synthesized frame and name it. These carry no core facts (a refresh is host-side)."""
    t = raw[0]
    if t == C.MSG_WAITING:  # single_duel.cpp:1876-1878: the bare MSG_WAITING byte
        if len(raw) != 1:
            raise RawFactError(f"MSG_WAITING frame is {len(raw)} bytes, the server writes 1")
        return "MSG_WAITING"
    if t == C.MSG_START:  # single_duel.cpp:608-616: player u8, rule u8, lp i32 x2, u16 x4
        if len(raw) != 19:
            raise RawFactError(f"MSG_START frame is {len(raw)} bytes, the server writes 19")
        return "MSG_START"
    if t == C.MSG_UPDATE_DATA:
        # single_duel.cpp:2018-2022: player u8, location u8, then query_field_card records (len u32 each).
        # An empty zone is a bare 4-byte length record (query.h `LEN_EMPTY`); a card record is
        # len >= 8 (length, query flag, values).
        if len(raw) < 3:
            raise RawFactError(f"MSG_UPDATE_DATA frame is {len(raw)} bytes")
        p = 3
        while p < len(raw):
            n = struct.unpack_from("<I", raw, p)[0]
            if (n != 4 and n < 8) or p + n > len(raw):
                raise RawFactError(f"MSG_UPDATE_DATA record at {p} claims {n} of {len(raw) - p} bytes")
            p += n
        return "MSG_UPDATE_DATA"
    if t == C.MSG_UPDATE_CARD:
        # single_duel.cpp:2256-2262: player u8, location u8, sequence u8, then one query_card record, whose
        # length u32 counts itself. A hidden code is rewritten as a 16-byte CODE|POSITION record (2271-2285).
        if len(raw) < 8:
            raise RawFactError(f"MSG_UPDATE_CARD frame is {len(raw)} bytes")
        n = struct.unpack_from("<I", raw, 4)[0]
        if n != len(raw) - 4:
            raise RawFactError(f"MSG_UPDATE_CARD record claims {n}, frame has {len(raw) - 4}")
        return "MSG_UPDATE_CARD"
    raise RawFactError(f"type {t} is not a host packet")
