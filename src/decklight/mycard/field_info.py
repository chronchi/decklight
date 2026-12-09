"""Parse MyCard's `query_field_info` buffer (LP, zone positions, counts, chain) in our terms.

The writer is `data/cache/mycard/src/core/ocgapi.cpp:310-350` on the pinned untouched oracle
(`1b949fe5...`); the layout is *not* EDOPro's `query_field` (`engine/query.py:172-198`):

- `MSG_RELOAD_FIELD` (162), the duel rule byte, then per player: `lp` int32, seven monster zones
  (`1, position u8, xyz_count u8` if occupied, `0` otherwise), eight spell/trap zones
  (`1, position u8` if occupied, `0` otherwise), then six u8 counts (main, hand, grave, removed,
  extra, extra_pendulum);
- a u8 chain length, then per link: code u32, `get_info_location()` u32
  (`card.cpp:390-402`: controller | location << 8 | sequence << 16 | position << 24),
  triggering controller u8, triggering location u8, triggering sequence u8, description u32.

`get_info_location` is the *private* location, not `get_public_info_location` (no `POS_REVEAL` bit),
so a link's position is the handler's current position. This module has no core dependency on import;
it parses bytes the caller read.

`MetaFold` is the message-side companion: MyCard's core has no turn/phase getter, so the board source
(the observation's `turn`, `phase`, `first_player`, `turn_player`) folds them from the same message
stream the replay feeds (`MSG_NEW_TURN` / `MSG_NEW_PHASE`, identical in both cores,
`engine/obs.py:272-279`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from decklight.engine import constants as C
from decklight.engine import query as Q
from decklight.mycard import legacy

HEADER = 2  # MSG_RELOAD_FIELD + duel rule
MZONE_SLOTS = 7  # `field.cpp:69` list_mzone
SZONE_SLOTS = 8  # 5 S/T + field spell + 2 pendulum zones
COUNT_SLOTS = 6  # main, hand, grave, removed, extra, extra pendulum
CHAIN_LINK = 15  # code u32 + info_location u32 + 3 u8 + description u32


class FieldInfoError(ValueError):
    """The buffer does not match the pinned writer's layout (never parsed partially)."""


@dataclass(frozen=True, slots=True)
class Zone:
    position: int
    overlays: int = 0  # xyz material count; spell/trap zones always 0


@dataclass(frozen=True, slots=True)
class FieldInfo:
    rule: int
    lp: tuple[int, int]
    mzone: tuple[tuple[Zone | None, ...], tuple[Zone | None, ...]]
    szone: tuple[tuple[Zone | None, ...], tuple[Zone | None, ...]]
    counts: tuple[tuple[int, ...], tuple[int, ...]]  # per player, COUNT_SLOTS values
    chain: tuple[Q.ChainLink, ...]


def _zone(buf: bytes, p: int, *, overlays: bool) -> tuple[Zone | None, int]:
    if p >= len(buf):
        raise FieldInfoError(f"zone flag at {p} past the {len(buf)}-byte buffer")
    if not buf[p]:
        return None, p + 1
    width = 2 if overlays else 1
    if p + 1 + width > len(buf):
        raise FieldInfoError(f"zone record at {p} needs {1 + width} bytes")
    return Zone(buf[p + 1], buf[p + 2] if overlays else 0), p + 1 + width


def _chain_link(buf: bytes, p: int, i: int) -> tuple[Q.ChainLink, int]:
    if p + CHAIN_LINK > len(buf):
        raise FieldInfoError(f"chain link {i} at {p} needs {CHAIN_LINK} bytes, {len(buf) - p} left")
    code, loc = struct.unpack_from("<II", buf, p)
    tcon, tloc, tseq = buf[p + 8], buf[p + 9], buf[p + 10]
    (desc,) = struct.unpack_from("<I", buf, p + 11)
    return (
        Q.ChainLink(
            code=code,
            controller=loc & 0xFF,
            location=(loc >> 8) & 0xFF,
            sequence=(loc >> 16) & 0xFF,
            position=(loc >> 24) & 0xFF,
            triggering_controller=tcon,
            triggering_location=tloc,
            triggering_sequence=tseq,
            description=desc,
        ),
        p + CHAIN_LINK,
    )


def parse_field_info(buf: bytes) -> FieldInfo:
    """One `query_field_info` buffer -> `FieldInfo`; raises unless every byte is consumed."""
    if len(buf) < HEADER or buf[0] != C.MSG_RELOAD_FIELD:
        raise FieldInfoError(
            f"not a query_field_info buffer: first byte {buf[0] if buf else None!r} "
            f"!= {C.MSG_RELOAD_FIELD}"
        )
    rule, p = buf[1], HEADER
    lp: list[int] = []
    mzone: list[tuple[Zone | None, ...]] = []
    szone: list[tuple[Zone | None, ...]] = []
    counts: list[tuple[int, ...]] = []
    for player in (0, 1):
        if p + 4 > len(buf):
            raise FieldInfoError(f"player {player}: lp at {p} past the {len(buf)}-byte buffer")
        (value,) = struct.unpack_from("<i", buf, p)
        lp.append(value)
        p += 4
        mrows = []
        for _ in range(MZONE_SLOTS):
            zone, p = _zone(buf, p, overlays=True)
            mrows.append(zone)
        s = []
        for _ in range(SZONE_SLOTS):
            zone, p = _zone(buf, p, overlays=False)
            s.append(zone)
        if p + COUNT_SLOTS > len(buf):
            raise FieldInfoError(f"player {player}: counts at {p} need {COUNT_SLOTS} bytes")
        counts.append(tuple(buf[p : p + COUNT_SLOTS]))
        p += COUNT_SLOTS
        mzone.append(tuple(mrows))
        szone.append(tuple(s))
    if p >= len(buf):
        raise FieldInfoError("chain length byte missing")
    n, p = buf[p], p + 1
    chain = []
    for i in range(n):
        link, p = _chain_link(buf, p, i)
        chain.append(link)
    if p != len(buf):
        raise FieldInfoError(f"parsed {p} of {len(buf)} bytes (chain length {n})")
    return FieldInfo(rule, (lp[0], lp[1]), (mzone[0], mzone[1]), (szone[0], szone[1]),
                     (counts[0], counts[1]), tuple(chain))  # fmt: skip


def lps(buf: bytes) -> tuple[int, int]:
    return parse_field_info(buf).lp


def chain(buf: bytes) -> tuple[Q.ChainLink, ...]:
    return parse_field_info(buf).chain


@dataclass(slots=True)
class MetaFold:
    """`turn` / `phase` / `first_player` / `turn_player`, folded from old-format messages."""

    turn: int = 0
    phase: int = 0
    first_player: int | None = None
    turn_player: int = 0
    seen: int = field(default=0, compare=False)

    def fold(self, data: bytes) -> None:
        """Fold one `process()` buffer (its messages are old-format, `legacy.split`)."""
        for msg in legacy.split(data) if data else ():
            self.seen += 1
            t = msg[0]
            if t == C.MSG_NEW_TURN:
                self.turn += 1
                self.turn_player = msg[1] & 1
                if self.first_player is None:
                    self.first_player = self.turn_player
            elif t == C.MSG_NEW_PHASE:
                (phase,) = struct.unpack_from("<H", msg, 1)
                self.phase = phase
