"""Player-visible training v2 visibility ledger (ADR 0013 §4.3.1, V2-S0).

The ledger is a pure, backend-independent fold over **canonical, per-seat filtered** duel
messages. It never calls a core query, never evaluates a card effect and never reads an
authoritative (unfiltered) buffer. Input is a `Delivery`: one EDOPro-layout message already
filtered for exactly one engine seat, plus the native disclosure class the adapter derived
(`public=True` means the native class is delivered to both seats with the identity present).

Five facts are kept apart on purpose (review B1/B12/B13):

* current identity -- `identity(seat, slot)`
* current stats   -- `stats(seat, slot)` (a `CONFIRM_CARDS` grants identity only)
* current public  -- `public(slot)` / `public_code(slot)` (opponent-facing, not "both seats know")
* memory          -- `memory(seat, slot)` / `floating(seat, location, code)`
* event disclosure-- `event_public(index)`, snapshotted at the event and revoked by negation

Slot identity always carries provenance. A known deck list grants no slot identity. Code-only
matching is refused (`slots_for_code` is a listing, never a binding). Unsupported visibility,
stale grants and ambiguous/uncertain row bindings fail closed with a reason (an exception or a
recorded refusal), never with a silent zero.

Layouts are the canonical EDOPro ones (`third_party/ygopro-core`); see ADR 0013 §2b and
`../ygo-architect/CLAUDE.md`. `CONFIRM_CARDS`/`CONFIRM_DECKTOP`/`DECK_TOP`/`CHAINING` offsets are
pinned by the hand-derived fixtures in `tests/fixtures/backend/player_view/`.

Parsers: refresh records use `engine.query.parse_location/parse_card`; selects are not folded
here. The event headers are parsed locally because the existing knowledge/events/obs consumers
do not expose the ordered row provenance this ledger needs, and carry the known SPSUMMONING
and POS_REVEAL deviations. No parser here calls a core or evaluates an effect.

A refresh is a host row query, not a core frame, and the EDOPro core hides the private fields
of a card in the copy it sends to the other seat: `core_utils.cpp:149-159` drops every query
flag that `IsPublicQuery` rejects, and `core_utils.cpp:224-232` accepts a private query only
when `QUERY_IS_PUBLIC` is set and `is_public` is true. The core computes that bit as face-up,
chain-related or EFFECT_PUBLIC (`card.cpp:193-197`), so a hand record that reaches the
non-owner seat with a code and `QUERY_IS_PUBLIC=1` is a disclosure the core deliberately made:
it is the opponent's knowledge of a revealed/chain-related hand card. The ledger grants it with
`public=True`, and it ends like any other hand grant (move, list reseq, conceal/shuffle). The
breach check stays for every refresh the core would never send -- a hand code on a private
packet, or a code whose record does not carry the public bit -- because that is a filter or
stream fault, not a disclosure.
"""

from __future__ import annotations

import struct
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from decklight.engine import constants as C
from decklight.engine import query as Q

# --- refusal reasons -------------------------------------------------------------------------

REASON_MALFORMED_MESSAGE = "malformed_message"
REASON_UNSUPPORTED_MESSAGE = "unsupported_message"
REASON_UNSUPPORTED_OVERLAY = "unsupported_overlay_binding"
REASON_UNSUPPORTED_CONTROL_SWAP = "unsupported_control_swap"
REASON_UNSUPPORTED_SHUFFLE_SET = "unsupported_shuffle_set_card"
REASON_UNSUPPORTED_SWAP = "unsupported_swap_grave_deck"
REASON_UNSUPPORTED_POS_REVEAL = "unsupported_pos_reveal"
REASON_UNEXPECTED_DISCLOSURE = "unexpected_identity_disclosure"
REASON_STALE_GRANT = "stale_grant"
REASON_ROW_UNBOUND = "row_unbound"
REASON_NO_CODE_ONLY = "no_code_only_matching"
REASON_BAD_SEAT = "bad_seat"
REASON_BAD_DELIVERY = "bad_delivery"
REASON_SLOT_AMBIGUOUS = "slot_ambiguous"


class VisibilityRefused(Exception):
    """A visibility fact cannot be represented or trusted; the caller must quarantine the sample."""

    def __init__(
        self,
        reason: str,
        detail: str = "",
        *,
        index: int | None = None,
        seat: int | None = None,
        slot: Slot | None = None,
    ) -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.index = index
        self.seat = seat
        self.slot = slot

    def refusal(self) -> Refusal:
        return Refusal(self.reason, self.detail, self.index, self.seat, self.slot)


class StaleGrant(VisibilityRefused):
    """A grant token is no longer the ledger's current binding for its slot."""


class AmbiguousRow(VisibilityRefused):
    """A row binding is missing, duplicated or code-only; no row may be inferred."""


class UnsupportedVisibility(VisibilityRefused):
    """A message can change visibility but this contract does not model it."""


# --- types -----------------------------------------------------------------------------------


# list piles the core keeps compact (renumbered on removal and on a mid-list insert); zones keep their index
LIST_PILES = frozenset({C.LOCATION_HAND, C.LOCATION_GRAVE, C.LOCATION_REMOVED, C.LOCATION_EXTRA})
PRIVATE_PILES = frozenset({C.LOCATION_HAND, C.LOCATION_DECK, C.LOCATION_EXTRA})


@dataclass(frozen=True, order=True)
class Slot:
    """A row key: absolute controller, location, list/zone index, overlay index."""

    controller: int
    location: int
    sequence: int
    overlay_index: int = 0

    def __post_init__(self) -> None:
        if self.controller not in (0, 1):
            raise ValueError(f"controller must be 0 or 1, got {self.controller}")
        if self.sequence < 0 or self.overlay_index < 0:
            raise ValueError("negative slot index")

    @property
    def key(self) -> tuple[int, int, int, int]:
        return (self.controller, self.location, self.sequence, self.overlay_index)


@dataclass(frozen=True)
class Provenance:
    """Where a grant came from; ordered by `order` (monotonic across deliveries)."""

    backend: str
    cause: str
    message_type: int
    message_index: int
    order: int
    seat: int
    turn: int
    phase: int
    public: bool = False
    detail: str = ""


@dataclass(frozen=True)
class Stats:
    """The stat columns a refresh actually delivered; identity alone never fills these.

    A value stays the slot's latest *delivered* value: a later stat-less grant of the same card
    (summon, set, activation, chain) keeps it, an older refresh than the current grant included.
    """

    type: int = 0
    attribute: int = 0
    race: int = 0
    level: int = 0
    rank: int = 0
    link: int = 0
    link_marker: int = 0
    attack: int = 0
    defense: int = 0
    base_attack: int = 0
    base_defense: int = 0
    lscale: int = 0
    rscale: int = 0
    status: int = 0
    position: int = 0

    @classmethod
    def from_card(cls, card: Q.CardState) -> Stats:
        return cls(
            type=card.type, attribute=card.attribute, race=card.race, level=card.level,
            rank=card.rank, link=card.link, link_marker=card.link_marker, attack=card.attack,
            defense=card.defense, base_attack=card.base_attack, base_defense=card.base_defense,
            lscale=card.lscale, rscale=card.rscale, status=card.status, position=card.position,
        )  # fmt: skip


@dataclass(frozen=True)
class Grant:
    """A current identity at one slot for one seat."""

    seat: int
    slot: Slot
    code: int
    provenance: Provenance
    stats: Stats | None = None
    divergent: str | None = None

    @property
    def order(self) -> int:
        return self.provenance.order


@dataclass(frozen=True)
class MemoryGrant:
    """An identity the seat still remembers at a slot whose current grant ended (e.g. conceal)."""

    seat: int
    slot: Slot
    code: int
    provenance: Provenance


@dataclass(frozen=True)
class PublicGrant:
    slot: Slot
    code: int
    provenance: Provenance
    divergent: str | None = None


@dataclass(frozen=True)
class EventRecord:
    """One seat's copy of one core message; `public` is the disclosure at the event's time."""

    index: int
    seat: int
    message_type: int
    actor: int
    slot: Slot | None
    code: int
    public: bool
    order: int
    revoked: bool = False
    revoked_reason: str | None = None


@dataclass(frozen=True)
class Refusal:
    reason: str
    detail: str
    index: int | None
    seat: int | None
    slot: Slot | None


@dataclass(frozen=True)
class ChainLink:
    count: int
    index: int
    slot: Slot
    code: int
    provenance: Provenance


@dataclass(frozen=True)
class Delivery:
    """One canonical message copy as one seat received it.

    `public` is the native disclosure class the adapter mapped for this backend: True only when
    the class is a both-seat public disclosure (e.g. a face-up summon or a public refresh). The
    ledger never derives identity from this flag; it only decides whether an opponent-facing
    identity is public. `origin` is evidence text (source file/line), never a policy input.
    """

    backend: str
    seat: int
    index: int
    raw: bytes
    public: bool = False
    origin: str = ""
    redactions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.seat not in (0, 1):
            raise ValueError(f"seat must be 0 or 1, got {self.seat}")
        if not self.backend:
            raise ValueError("backend tag is required")


# --- message helpers -------------------------------------------------------------------------


def _u8(raw: bytes, off: int) -> int:
    return raw[off]


def _u16(raw: bytes, off: int) -> int:
    return struct.unpack_from("<H", raw, off)[0]


def _u32(raw: bytes, off: int) -> int:
    return struct.unpack_from("<I", raw, off)[0]


def _loc(raw: bytes, off: int) -> tuple[int, int, int, int]:
    """loc_info: controller u8, location u8, sequence u32, position u32 (10 bytes)."""
    return raw[off], raw[off + 1], _u32(raw, off + 2), _u32(raw, off + 6)


def _need(raw: bytes, size: int, what: str) -> None:
    if len(raw) < size:
        raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, f"{what}: need {size} bytes, have {len(raw)}")


def _faceup(position: int) -> bool:
    # canonical EDOPro positions are 0x1/0x2/0x4/0x8; 0x80 is MyCard's POS_REVEAL and is not
    # a shared source (review B11). A caller that passes it gets a refusal, not a silent mask.
    if position & 0x80:
        raise UnsupportedVisibility(
            REASON_UNSUPPORTED_POS_REVEAL, f"position {position:#x} carries MyCard POS_REVEAL"
        )
    return bool(position & C.POS_FACEUP)


def _public_destination(location: int, position: int) -> bool:
    """A destination whose identity the native clients materialise to both seats."""
    if location & C.LOCATION_OVERLAY:
        return True
    if location == C.LOCATION_GRAVE:
        return True
    if location == 0:
        # the card leaves the duel (a token leaving the field): both servers send its code to both seats
        return True
    if location in (C.LOCATION_REMOVED, C.LOCATION_EXTRA):
        return _faceup(position)
    if location in (C.LOCATION_MZONE, C.LOCATION_SZONE):
        return _faceup(position)
    return False


def _own_slot_location(location: int) -> bool:
    """Own hidden cards whose slot this seat can point at without a refresh."""
    return location in (C.LOCATION_HAND, C.LOCATION_MZONE, C.LOCATION_SZONE, C.LOCATION_REMOVED)


_STAT_FLAGS = frozenset({
    C.QUERY_TYPE, C.QUERY_LEVEL, C.QUERY_RANK, C.QUERY_ATTRIBUTE, C.QUERY_RACE,
    C.QUERY_ATTACK, C.QUERY_DEFENSE, C.QUERY_BASE_ATTACK, C.QUERY_BASE_DEFENSE,
    C.QUERY_LSCALE, C.QUERY_RSCALE, C.QUERY_LINK, C.QUERY_STATUS,
})  # fmt: skip


def _record_flags(buf: bytes, pos: int) -> tuple[frozenset[int], int]:
    """Flags in one get_infos record; returns (flags, position after QUERY_END)."""
    flags: set[int] = set()
    while pos + 6 <= len(buf):
        size, flag = struct.unpack_from("<HI", buf, pos)
        pos += 2 + size
        if flag == C.QUERY_END:
            return frozenset(flags), pos
        flags.add(flag)
    raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "unterminated get_infos record")


def _location_flags(buf: bytes) -> list[frozenset[int] | None]:
    """One flags set per QueryLocation slot (None for an empty slot)."""
    out: list[frozenset[int] | None] = []
    pos = 4  # u32 total length
    while pos < len(buf):
        (size,) = struct.unpack_from("<H", buf, pos)
        if size == 0:
            out.append(None)
            pos += 2
        else:
            flags, pos = _record_flags(buf, pos)
            out.append(flags)
    return out


def _stats_for(card: Q.CardState, flags: frozenset[int] | None) -> Stats | None:
    if not flags or not (flags & _STAT_FLAGS):
        return None
    return Stats.from_card(card)


# --- the ledger ------------------------------------------------------------------------------


class VisibilityLedger:
    """Ordered, seat-specific grants over one duel's canonical seat streams."""

    def __init__(self) -> None:
        self.turn = 0
        self.phase = 0
        self.turn_player = 0
        self.order = 0
        self._current: dict[tuple[int, Slot], Grant] = {}
        self._stats: dict[tuple[int, Slot], Stats] = {}
        self._memory: dict[tuple[int, Slot], MemoryGrant] = {}
        self._floating: Counter[tuple[int, int, int]] = Counter()
        self._public: dict[Slot, PublicGrant] = {}
        self._deck_list: dict[int, Counter[int]] = {0: Counter(), 1: Counter()}
        self._sizes: dict[tuple[int, int], int | None] = {}
        self._events: dict[int, dict[int, EventRecord]] = {}
        self._refusals: list[Refusal] = []
        self._chains: dict[tuple[int, int], ChainLink] = {}  # (seat, link count): each seat folds its own copy
        self._turns_seen: set[int] = set()
        self._quarantine: str | None = None

    # --- setup / queries ---------------------------------------------------------------------

    def begin_duel(
        self,
        *,
        deck_lists: Mapping[int, Sequence[int]] | None = None,
        deck_counts: Mapping[int, int] | None = None,
        extra_counts: Mapping[int, int] | None = None,
        hand_sizes: Mapping[int, int] | None = None,
    ) -> None:
        """Start a fresh duel. A deck list is composition only: no order, no slots."""
        self.__init__()
        for seat in (0, 1):
            if deck_lists and seat in deck_lists:
                self._deck_list[seat] = Counter(int(c) for c in deck_lists[seat])
            else:
                self._deck_list[seat] = Counter()
            sizes = {
                C.LOCATION_DECK: int(deck_counts[seat])
                if deck_counts and seat in deck_counts
                else sum(self._deck_list[seat].values()),
                C.LOCATION_EXTRA: int(extra_counts[seat]) if extra_counts and seat in extra_counts else 0,
                C.LOCATION_HAND: int(hand_sizes[seat]) if hand_sizes and seat in hand_sizes else 0,
            }
            for viewer in (0, 1):
                for loc, n in sizes.items():
                    self._sizes[(viewer, seat, loc)] = n

    def deck_list_count(self, seat: int, code: int) -> int:
        """Composition prior from the deck list; explicitly not a slot grant."""
        return self._deck_list[seat][code]

    def pile_size(self, seat: int, location: int, viewer: int | None = None) -> int | None:
        """Tracked length of `seat`'s pile as `viewer` (default: the pile's owner) folded it; `None` when the
        prefix did not establish it. Each viewer keeps its own count from its own copies, so a one-seat feed and a
        two-seat feed with per-seat delivery indices agree."""
        return self._sizes.get((seat if viewer is None else viewer, seat, location))

    def identity(self, seat: int, slot: Slot) -> Grant | None:
        return self._current.get((seat, slot))

    def stats(self, seat: int, slot: Slot) -> Stats | None:
        """Latest delivered stats for the slot's current card; `None` until a refresh delivers them.

        They survive a later stat-less grant of the same code (a summon, set, activation or chain
        re-binds the row but the seat was already told these values) and end with the grant.
        """
        grant = self._current.get((seat, slot))
        if grant is None:
            return None
        return self._stats.get((seat, slot))

    def public_code(self, slot: Slot) -> int:
        rec = self._public.get(slot)
        return 0 if rec is None else rec.code

    def public(self, slot: Slot) -> bool:
        return self.public_code(slot) != 0

    def memory(self, seat: int, slot: Slot) -> MemoryGrant | None:
        """Remembered identity at a slot whose current grant ended; current is separate."""
        return self._memory.get((seat, slot))

    def floating(self, seat: int, location: int, code: int) -> int:
        """Known copies in a pile whose slot is unknown; includes nothing from the deck list."""
        return self._floating[(seat, location, code)]

    def known_count(self, seat: int, location: int, code: int) -> int:
        """Current slot grants plus floating copies in one pile (a count, not a row binding)."""
        slots = sum(
            1
            for (s, slot), grant in self._current.items()
            if s == seat and slot.location == location and grant.code == code
        )
        return slots + self.floating(seat, location, code)

    def slots_for_code(self, seat: int, code: int, location: int | None = None) -> tuple[Slot, ...]:
        """All current slot grants for a code. A listing; never a binding (no code-only matching)."""
        out = [
            slot
            for (s, slot), grant in self._current.items()
            if s == seat and grant.code == code and (location is None or slot.location == location)
        ]
        return tuple(sorted(out))

    def grant_for_code(self, seat: int, code: int, location: int | None = None) -> Grant:
        """Refuse code-only matching: the caller must name the slot it saw."""
        raise AmbiguousRow(
            REASON_NO_CODE_ONLY,
            f"code {code} never binds a row; pass the Slot named by the message"
            + (f" (location {location})" if location is not None else ""),
            seat=seat,
        )

    def validate(self, grant: Grant) -> Grant:
        """Return the live grant or raise `StaleGrant` if the slot has moved on."""
        live = self._current.get((grant.seat, grant.slot))
        if live is None or live.provenance.order != grant.provenance.order or live.code != grant.code:
            raise StaleGrant(
                REASON_STALE_GRANT,
                f"grant order {grant.provenance.order} is not current for seat {grant.seat} "
                f"slot {grant.slot.key}",
                seat=grant.seat,
                slot=grant.slot,
            )
        return live

    def event(self, index: int, seat: int | None = None) -> EventRecord | None:
        rows = self._events.get(index, {})
        return rows.get(seat) if seat is not None else next(iter(rows.values()), None)

    def event_public(self, index: int) -> bool:
        rows = self._events.get(index, {})
        return bool(rows) and all(
            rows.get(seat) is not None and rows[seat].public and not rows[seat].revoked for seat in (0, 1)
        )

    def event_visible_to(self, seat: int, index: int) -> bool:
        row = self._events.get(index, {}).get(seat)
        return row is not None and not row.revoked

    def refusals(self) -> tuple[Refusal, ...]:
        return tuple(self._refusals)

    def quarantine_reason(self) -> str | None:
        """First sovereignty/row reason that makes this sample unqualified, if any."""
        return self._quarantine

    # --- apply ------------------------------------------------------------------------------

    def apply(self, delivery: Delivery) -> EventRecord | None:
        if delivery.seat not in (0, 1):
            raise UnsupportedVisibility(REASON_BAD_SEAT, str(delivery.seat))
        if not delivery.raw:
            raise UnsupportedVisibility(REASON_BAD_DELIVERY, "empty message")
        self.order += 1
        raw = delivery.raw
        t = raw[0]
        event: EventRecord | None = None
        if t == C.MSG_START:
            self._start(raw)
        elif t == C.MSG_NEW_TURN:
            _need(raw, 2, "NEW_TURN")
            if delivery.index not in self._turns_seen:  # one increment per core message
                self._turns_seen.add(delivery.index)
                self.turn += 1
                self.turn_player = raw[1] & 1
        elif t == C.MSG_NEW_PHASE:
            _need(raw, 3, "NEW_PHASE")
            self.phase = _u16(raw, 1)
        elif t == C.MSG_MOVE:
            event = self._move(raw, delivery)
        elif t == C.MSG_DRAW:
            event = self._draw(raw, delivery)
        elif t in (C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP):
            event = self._confirm_list(raw, delivery)
        elif t == C.MSG_CONFIRM_CARDS:
            event = self._confirm_cards(raw, delivery)
        elif t == C.MSG_DECK_TOP:
            event = self._deck_top(raw, delivery)
        elif t == C.MSG_POS_CHANGE:
            event = self._pos_change(raw, delivery)
        elif t == C.MSG_SET:
            event = self._set(raw, delivery)
        elif t in (C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING):
            event = self._summon(raw, delivery)
        elif t in (C.MSG_SHUFFLE_HAND, C.MSG_SHUFFLE_EXTRA):
            event = self._shuffle_list(raw, delivery)
        elif t == C.MSG_SHUFFLE_DECK:
            event = self._shuffle_deck(raw, delivery)
        elif t == C.MSG_REVERSE_DECK:
            event = self._reverse_deck(raw, delivery)
        elif t == C.MSG_SWAP_GRAVE_DECK:
            event = self._swap_grave_deck(raw, delivery)
        elif t == C.MSG_CHAINING:
            event = self._chaining(raw, delivery)
        elif t == C.MSG_CHAIN_SOLVED:
            event = self._chain_solved(raw, delivery)
        elif t in (C.MSG_CHAIN_NEGATED, C.MSG_CHAIN_DISABLED):
            event = self._chain_revoked(raw, delivery)
        elif t == C.MSG_CHAIN_END:
            event = self._chain_end(raw, delivery)
        elif t == C.MSG_UPDATE_DATA:
            event = self._refresh_location(raw, delivery)
        elif t == C.MSG_UPDATE_CARD:
            event = self._refresh_card(raw, delivery)
        elif t == C.MSG_SHUFFLE_SET_CARD:
            raise UnsupportedVisibility(
                REASON_UNSUPPORTED_SHUFFLE_SET,
                "set-card shuffle can rebind face-down slots; not modelled",
                index=delivery.index,
                seat=delivery.seat,
            )
        elif t == C.MSG_SWAP:
            event = self._swap(raw, delivery)
        elif t in NEUTRAL_TYPES:
            pass
        else:
            raise UnsupportedVisibility(
                REASON_UNSUPPORTED_MESSAGE,
                f"message type {t:#x} is not classified as visibility-neutral",
                index=delivery.index,
                seat=delivery.seat,
            )
        return event

    # --- folds: start / context -------------------------------------------------------------

    def _start(self, raw: bytes) -> None:
        _need(raw, 18, "START")
        _, seat, _lp0, _lp1, n0, e0, n1, e1 = struct.unpack_from("<BBIIHHHH", raw, 0)
        if seat not in (0, 1):
            raise UnsupportedVisibility(REASON_BAD_SEAT, f"START seat {seat}")
        for p, deck, extra in ((0, n0, e0), (1, n1, e1)):
            for viewer in (0, 1):
                self._sizes[(viewer, p, C.LOCATION_DECK)] = int(deck)
                self._sizes[(viewer, p, C.LOCATION_EXTRA)] = int(extra)

    # --- grants / memory --------------------------------------------------------------------

    def _provenance(self, delivery: Delivery, cause: str, *, public: bool, detail: str = "") -> Provenance:
        return Provenance(
            backend=delivery.backend,
            cause=cause,
            message_type=_u8(delivery.raw, 0),
            message_index=delivery.index,
            order=self.order,
            seat=delivery.seat,
            turn=self.turn,
            phase=self.phase,
            public=public,
            detail=detail,
        )

    def _end_current(
        self, seat: int, slot: Slot, reason: str, *, remember_slot: bool = False, remember_float: bool = False
    ) -> Grant | None:
        grant = self._current.pop((seat, slot), None)
        self._stats.pop((seat, slot), None)
        if grant is None:
            return None
        if remember_slot:
            self._memory[(seat, slot)] = MemoryGrant(seat, slot, grant.code, grant.provenance)
        if remember_float:
            self._floating[(seat, slot.location, grant.code)] += 1
        if seat != slot.controller:  # the shared public map is written and cleared by the non-controller only
            self._public.pop(slot, None)
        return grant

    def _bind(
        self,
        seat: int,
        slot: Slot,
        code: int,
        provenance: Provenance,
        *,
        stats: Stats | None = None,
        consume_floating: bool = False,
        divergent: str | None = None,
        public_message: bool = False,
    ) -> Grant:
        if slot.location & C.LOCATION_OVERLAY:
            raise UnsupportedVisibility(
                REASON_UNSUPPORTED_OVERLAY,
                "a MOVE/select does not name an overlay index; the row is ambiguous",
                index=provenance.message_index,
                seat=seat,
                slot=slot,
            )
        current = self._current.get((seat, slot))
        if current is not None and current.code != code:
            self._end_current(seat, slot, "replaced")
            current = None
        if consume_floating and self._floating[(seat, slot.location, code)] > 0:
            self._floating[(seat, slot.location, code)] -= 1
            if self._floating[(seat, slot.location, code)] == 0:
                del self._floating[(seat, slot.location, code)]
        self._memory.pop((seat, slot), None)
        if stats is None:
            if current is not None and current.code == code:
                # the same card is re-granted (summon, set, activation, chain): the seat keeps the
                # stats it was already told, and a refresh older than this grant is still the latest.
                stats = self._stats.get((seat, slot))
            else:
                self._stats.pop((seat, slot), None)
        grant = Grant(seat, slot, code, provenance, stats=stats, divergent=divergent)
        self._current[(seat, slot)] = grant
        if stats is not None:
            self._stats[(seat, slot)] = stats
        if public_message and seat != slot.controller:
            self._public[slot] = PublicGrant(slot, code, provenance, divergent)
        return grant

    def _grant(
        self,
        delivery: Delivery,
        slot: Slot,
        code: int,
        cause: str,
        *,
        stats: Stats | None = None,
        consume_floating: bool = False,
        divergent: str | None = None,
        public: bool | None = None,
    ) -> Grant | None:
        if code == 0:
            return None
        is_public = delivery.public if public is None else public
        return self._bind(
            delivery.seat,
            slot,
            code,
            self._provenance(delivery, cause, public=is_public),
            stats=stats,
            consume_floating=consume_floating,
            divergent=divergent,
            public_message=is_public,
        )

    def _refuse(
        self, reason: str, detail: str, delivery: Delivery, slot: Slot | None = None, *, fatal: bool = False
    ) -> None:
        refusal = Refusal(reason, detail, delivery.index, delivery.seat, slot)
        self._refusals.append(refusal)
        if self._quarantine is None:
            self._quarantine = reason
        if fatal:
            raise UnsupportedVisibility(reason, detail, index=delivery.index, seat=delivery.seat, slot=slot)

    def _breach(self, reason: str, detail: str, delivery: Delivery, slot: Slot) -> None:
        """A seat received an identity its native class cannot disclose."""
        raise UnsupportedVisibility(reason, detail, index=delivery.index, seat=delivery.seat, slot=slot)

    def _event(
        self, delivery: Delivery, *, actor: int, slot: Slot | None, code: int, public: bool
    ) -> EventRecord:
        row = EventRecord(
            index=delivery.index,
            seat=delivery.seat,
            message_type=_u8(delivery.raw, 0),
            actor=actor,
            slot=slot,
            code=code,
            public=public,
            order=self.order,
        )
        self._events.setdefault(delivery.index, {})[delivery.seat] = row
        return row

    def _sync_event_public(self, index: int, slot: Slot | None) -> None:
        """After both seat copies are folded, an event is public iff the opponent has it too."""
        if slot is None:
            return
        rows = self._events.get(index, {})
        if not rows:
            return
        is_public = self.public(slot)
        for seat, row in list(rows.items()):
            rows[seat] = EventRecord(
                index=row.index,
                seat=row.seat,
                message_type=row.message_type,
                actor=row.actor,
                slot=row.slot,
                code=row.code,
                public=row.public or is_public,
                order=row.order,
                revoked=row.revoked,
                revoked_reason=row.revoked_reason,
            )

    def _remember(
        self, seat: int, slot: Slot, code: int, provenance: Provenance, *, floating: bool = False
    ) -> None:
        if code == 0:
            return
        if floating:
            self._floating[(seat, slot.location, code)] += 1
        else:
            self._memory[(seat, slot)] = MemoryGrant(seat, slot, code, provenance)

    # --- pile bookkeeping -------------------------------------------------------------------

    def _size(self, viewer: int, controller: int, location: int) -> int | None:
        return self._sizes.get((viewer, controller, location))

    def _grow(self, viewer: int, controller: int, location: int, sequence: int) -> None:
        cur = self._size(viewer, controller, location)
        if cur is not None and (location in LIST_PILES or location == C.LOCATION_DECK):
            self._sizes[(viewer, controller, location)] = max(cur + 1, sequence + 1)
        else:
            self._sizes[(viewer, controller, location)] = max(cur or 0, sequence + 1)

    def _shrink(self, viewer: int, controller: int, location: int) -> None:
        cur = self._size(viewer, controller, location)
        if cur is not None:
            self._sizes[(viewer, controller, location)] = max(0, cur - 1)

    def _reseq(self, seat: int, controller: int, location: int, start: int, delta: int) -> None:
        """Shift `seat`'s slot-keyed state in one list pile by `delta` for every sequence >= `start`.

        The core keeps hand, Graveyard, banished and Extra Deck lists compact (`field::remove_card` /
        `add_card` + `reset_sequence`), so a removal or a mid-list insert renumbers the cards after it. The
        shared public map is shifted on the non-controller's copy only: that seat is the only one that writes it
        (`_bind`), so a two-seat feed shifts it once."""

        def moved(slot: Slot) -> bool:
            return (
                slot.controller == controller
                and slot.location == location
                and slot.overlay_index == 0
                and slot.sequence >= start
            )

        def shift(slot: Slot) -> Slot:
            return replace(slot, sequence=slot.sequence + delta)

        for table in (self._current, self._stats, self._memory):
            keys = sorted((k for k in table if k[0] == seat and moved(k[1])), key=lambda k: k[1].sequence,
                          reverse=delta > 0)  # fmt: skip
            for k in keys:
                v = table.pop(k)
                if isinstance(v, (Grant, MemoryGrant)):
                    v = replace(v, slot=shift(v.slot))
                table[(seat, shift(k[1]))] = v
        for key, link in list(self._chains.items()):
            if key[0] == seat and moved(link.slot):
                self._chains[key] = replace(link, slot=shift(link.slot))
        if seat != controller:
            keys = sorted((k for k in self._public if moved(k)), key=lambda k: k.sequence, reverse=delta > 0)
            for k in keys:
                v = self._public.pop(k)
                self._public[shift(k)] = replace(v, slot=shift(v.slot))

    def _pile_slots(self, seat: int, controller: int, location: int) -> list[Slot]:
        return sorted(
            slot
            for (s, slot) in self._current
            if s == seat and slot.controller == controller and slot.location == location
        )

    def _memory_slots(self, seat: int, controller: int, location: int) -> list[Slot]:
        return sorted(
            slot
            for (s, slot) in self._memory
            if s == seat and slot.controller == controller and slot.location == location
        )

    def _demote_pile(
        self, seat: int, controller: int, location: int, reason: str, *, keep_seqs: tuple[int, ...] = ()
    ) -> None:
        """A pile changed order or lost unseen cards: slots die, known copies become floating."""
        for slot in self._pile_slots(seat, controller, location):
            if slot.sequence in keep_seqs:
                self._end_current(seat, slot, reason)
            else:
                self._end_current(seat, slot, reason, remember_float=True)
        for slot in self._memory_slots(seat, controller, location):
            mem = self._memory.pop((seat, slot))
            if slot.sequence not in keep_seqs:
                self._floating[(seat, location, mem.code)] += 1

    def _deck_top_leaves(self, seat: int, controller: int, count: int, reason: str) -> None:
        """The top `count` cards left the deck; the rest shifted (positions unknown)."""
        if count <= 0:
            return
        for slot in self._pile_slots(seat, controller, C.LOCATION_DECK):
            if slot.sequence < count:
                self._end_current(seat, slot, reason)  # the card left: no floating copy
            else:
                self._end_current(seat, slot, reason, remember_float=True)
        for slot in self._memory_slots(seat, controller, C.LOCATION_DECK):
            mem = self._memory.pop((seat, slot))
            if slot.sequence >= count:
                self._floating[(seat, C.LOCATION_DECK, mem.code)] += 1

    # --- messages ---------------------------------------------------------------------------

    def _move(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 29, "MOVE")
        code = _u32(raw, 1)
        fc, fl, fs, _fp = _loc(raw, 5)
        tc, tl, ts, tp = _loc(raw, 15)
        reason = _u32(raw, 25)
        if fl & C.LOCATION_OVERLAY or tl & C.LOCATION_OVERLAY:
            raise UnsupportedVisibility(
                REASON_UNSUPPORTED_OVERLAY,
                "MOVE to/from an overlay does not name the overlay index",
                index=d.index,
                seat=d.seat,
                slot=Slot(tc, tl, ts),
            )
        if fc not in (0, 1) or tc not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "MOVE controller", index=d.index)
        source = Slot(fc, fl, fs)
        dest = Slot(tc, tl, ts)
        source_grant = self._current.get((d.seat, source))
        source_code = source_grant.code if source_grant is not None else 0

        following = [k for k, link in self._chains.items() if k[0] == d.seat and link.slot == source]
        # the source slot is gone for this seat; a deck removal shifts every other deck slot
        if fl == C.LOCATION_DECK:
            for slot in self._pile_slots(d.seat, fc, C.LOCATION_DECK):
                if slot == source:
                    self._end_current(d.seat, slot, "moved")
                else:
                    self._end_current(d.seat, slot, "deck_shift", remember_float=True)
            mem = self._memory.pop((d.seat, source), None)
            if mem is not None:
                source_code = source_code or mem.code
        else:
            self._end_current(d.seat, source, "moved", remember_float=False)
            mem = self._memory.pop((d.seat, source), None)
            if mem is not None:
                source_code = source_code or mem.code
            if fl in LIST_PILES:
                self._reseq(d.seat, fc, fl, fs + 1, -1)  # the cards after the source close the gap
        if tl in LIST_PILES:
            self._reseq(d.seat, tc, tl, ts, +1)  # a mid-list insert pushes the cards at and after `ts`
        for key in following:  # the chained card moved; its link follows it (after the piles renumbered)
            self._chains[key] = replace(self._chains[key], slot=dest)
        self._shrink(d.seat, fc, fl)
        self._grow(d.seat, tc, tl, ts)

        known_code = code or source_code
        dest_public = _public_destination(tl, tp)
        if dest_public:
            if code and tl != 0:  # location 0 is no row: the card is gone
                self._grant(d, dest, code, "move", public=True, stats=None)
            return self._event(d, actor=tc, slot=dest, code=code, public=bool(code))

        # hidden destination: only the destination controller may receive the identity in the
        # native stream; a code handed to anyone else is a filter/stream breach (A-B3).
        if code and d.seat != tc:
            detail = (
                f"hidden MOVE {code} to controller {tc} location {tl} was delivered to seat "
                f"{d.seat} (reason {reason:#x})"
            )
            self._breach(REASON_UNEXPECTED_DISCLOSURE, detail, d, dest)
        visible_here = code if d.seat == tc else 0
        if visible_here and _own_slot_location(tl):
            self._grant(d, dest, visible_here, "move", public=False, stats=None)
        elif known_code and d.seat == tc:
            # own deck / face-down extra: composition known, no slot
            self._remember(d.seat, dest, known_code, self._provenance(d, "move", public=False), floating=True)
        elif known_code:
            # the observer watched a known card leave into a hidden pile
            self._remember(
                d.seat,
                dest,
                known_code,
                self._provenance(d, "move", public=False),
                floating=tl in (C.LOCATION_HAND, C.LOCATION_DECK, C.LOCATION_EXTRA, C.LOCATION_REMOVED),
            )
        return self._event(d, actor=tc, slot=dest, code=code, public=False)

    def _swap(self, raw: bytes, d: Delivery) -> EventRecord:
        """Control swap of two field cards: (code1, card1's old slot, code2, card2's old slot), written before the
        swap (`field.cpp:405,464-468`); card1 takes card2's slot and card2 card1's. Both servers send it to both
        seats unchanged (MyCard `single_duel.cpp:1264-1273 @0bce48f4`, EDOPro `generic_duel.cpp:1223-1231`)."""
        _need(raw, 29, "SWAP")
        rows = [(_u32(raw, 1), _loc(raw, 5)), (_u32(raw, 15), _loc(raw, 19))]
        slots = [Slot(c, l, s) for _, (c, l, s, _p) in rows]
        for slot in slots:
            if slot.controller not in (0, 1) or slot.location not in (C.LOCATION_MZONE, C.LOCATION_SZONE):
                raise UnsupportedVisibility(
                    REASON_UNSUPPORTED_CONTROL_SWAP, f"SWAP outside the field: {slot}", index=d.index, seat=d.seat
                )
        links = {k: link.slot for k, link in self._chains.items() if k[0] == d.seat and link.slot in slots}
        for slot in slots:
            self._end_current(d.seat, slot, "swapped")
            self._memory.pop((d.seat, slot), None)
        for key, slot in links.items():  # a chained card that changed control keeps its link
            self._chains[key] = replace(self._chains[key], slot=slots[1 - slots.index(slot)])
        for (code, (_c, _l, _s, pos)), dest in zip(rows, reversed(slots)):
            if code:
                self._grant(d, dest, code, "swap", public=_faceup(pos), stats=None)
        return self._event(d, actor=d.seat, slot=slots[1], code=rows[0][0], public=_faceup(rows[0][1][3]))

    def _draw(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 6, "DRAW")
        player = _u8(raw, 1)
        count = _u32(raw, 2)
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "DRAW player", index=d.index)
        _need(raw, 6 + 8 * count, "DRAW rows")
        self._deck_top_leaves(d.seat, player, count, "drawn")
        hand = self._size(d.seat, player, C.LOCATION_HAND)
        row = self._event(d, actor=player, slot=None, code=0, public=False)
        for i in range(count):
            code = _u32(raw, 6 + 8 * i)
            pos = _u32(raw, 10 + 8 * i)
            faceup = _faceup(pos)
            if code and d.seat != player and not faceup:
                self._breach(
                    REASON_UNEXPECTED_DISCLOSURE,
                    f"face-down DRAW to seat {d.seat} for player {player} carried code {code}",
                    d,
                    Slot(player, C.LOCATION_HAND, (hand or 0) + i),
                )
            seq = None if hand is None else hand + i
            slot = None if seq is None else Slot(player, C.LOCATION_HAND, seq)
            if code:
                if seq is None:
                    self._refuse(
                        REASON_ROW_UNBOUND,
                        f"DRAW code {code} but the hand length is unknown; no slot inferred",
                        d,
                        slot,
                    )
                    self._remember(
                        d.seat,
                        Slot(player, C.LOCATION_HAND, 0),
                        code,
                        self._provenance(d, "draw", public=faceup),
                        floating=True,
                    )
                else:
                    self._grant(d, slot, code, "draw", public=faceup, consume_floating=True)
                    if faceup and d.seat != player:
                        self._public[slot] = PublicGrant(slot, code, self._provenance(d, "draw", public=True))
            if code and slot is not None and row.code == 0:
                row = self._event(d, actor=player, slot=slot, code=code, public=faceup)
        if hand is not None:
            self._sizes[(d.seat, player, C.LOCATION_HAND)] = hand + count
        deck = self._size(d.seat, player, C.LOCATION_DECK)
        if deck is not None:
            self._sizes[(d.seat, player, C.LOCATION_DECK)] = max(0, deck - count)
        self._sync_event_public(d.index, row.slot)
        return row

    def _confirm_rows(self, raw: bytes, off: int) -> Iterator[tuple[int, int, int, int]]:
        """Yield (code, controller, location, sequence) from a canonical confirm list."""
        count = _u32(raw, off)
        pos = off + 4
        for _ in range(count):
            _need(raw, pos + 10, "confirm row")
            yield _u32(raw, pos), raw[pos + 4], raw[pos + 5], _u32(raw, pos + 6)
            pos += 10

    def _confirm_cards(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 6, "CONFIRM_CARDS")
        viewer = _u8(raw, 1)
        if viewer not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "CONFIRM viewer", index=d.index)
        rows = list(self._confirm_rows(raw, 2))
        if not rows:
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "CONFIRM_CARDS has no rows", index=d.index)
        event: EventRecord | None = None
        for code, con, loc, seq in rows:
            if con not in (0, 1):
                raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "CONFIRM controller", index=d.index)
            slot = Slot(con, loc, seq)
            if d.seat != viewer and (loc == C.LOCATION_DECK or not d.public):
                # a deck confirm is confirming-seat only in both natives; a private (non-public)
                # confirm is never delivered to a non-viewer. The public EXTRA copy is MyCard's
                # declared divergence and is labelled on the grant below.
                self._breach(
                    REASON_UNEXPECTED_DISCLOSURE,
                    f"CONFIRM_CARDS to seat {d.seat} but viewer {viewer} (loc {loc}, public={d.public})",
                    d,
                    slot,
                )
            if code:
                self._grant(
                    d,
                    slot,
                    code,
                    "confirm",
                    public=d.public,
                    consume_floating=True,
                    divergent=(
                        "mycard_confirm_extra_both" if loc == C.LOCATION_EXTRA and d.seat != viewer else None
                    ),
                )
            event = self._event(d, actor=viewer, slot=slot, code=code, public=d.public)
        if event is not None:
            self._sync_event_public(d.index, event.slot)
        return event

    def _confirm_list(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 6, "CONFIRM_*TOP")
        player = _u8(raw, 1)
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "confirm player", index=d.index)
        event: EventRecord | None = None
        for code, con, loc, seq in list(self._confirm_rows(raw, 2)):
            slot = Slot(con, loc, seq)
            if code:
                self._grant(d, slot, code, "confirm", public=True, consume_floating=True)
            event = self._event(d, actor=player, slot=slot, code=code, public=True)
        if event is not None:
            self._sync_event_public(d.index, event.slot)
        return event

    def _deck_top(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 14, "DECK_TOP")
        player = _u8(raw, 1)
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "DECK_TOP player", index=d.index)
        code = _u32(raw, 6)
        pos = _u32(raw, 10)
        _faceup(pos)  # validates a stray POS_REVEAL bit
        slot = Slot(player, C.LOCATION_DECK, 0)
        if code:
            self._grant(d, slot, code, "deck_top", public=True, consume_floating=True)
        row = self._event(d, actor=player, slot=slot, code=code, public=bool(code))
        self._sync_event_public(d.index, slot)
        return row

    def _pos_change(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 10, "POS_CHANGE")
        code = _u32(raw, 1)
        con, loc, seq = raw[5], raw[6], raw[7]
        new_pos = raw[9]
        if con not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "POS_CHANGE controller", index=d.index)
        slot = Slot(con, loc, seq)
        faceup = _faceup(new_pos)
        if faceup:
            if code:
                self._grant(d, slot, code, "pos_change", public=True, stats=None, consume_floating=True)
            row = self._event(d, actor=con, slot=slot, code=code, public=bool(code))
            self._sync_event_public(d.index, slot)
            return row
        # conceal: the controller keeps its own current identity; the opponent's current
        # identity ends and becomes a slot memory (they saw the card before it was set).
        if d.seat == con:
            if code:
                self._grant(d, slot, code, "pos_change", public=False, stats=None)
        else:
            if code:
                # POS_CHANGE carries the code to both native clients; the opponent remembers it
                mem = self._current.get((d.seat, slot))
                remember = mem.code if mem is not None else code
                self._end_current(d.seat, slot, "concealed", remember_slot=True)
                if mem is None:
                    self._memory[(d.seat, slot)] = MemoryGrant(
                        d.seat, slot, remember, self._provenance(d, "pos_change", public=False)
                    )
        self._public.pop(slot, None)
        row = self._event(d, actor=con, slot=slot, code=code, public=False)
        return row

    def _set(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 15, "SET")
        code = _u32(raw, 1)
        con, loc, seq, pos = _loc(raw, 5)
        _faceup(pos)  # a POS_REVEAL bit is MyCard-only; refuse it even on a zero-code SET
        if con not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "SET controller", index=d.index)
        slot = Slot(con, loc, seq)
        # both native servers blank MSG_SET's code; a nonzero code is the owner's own copy
        if code:
            if d.seat != con:
                self._breach(
                    REASON_UNEXPECTED_DISCLOSURE,
                    f"SET code {code} delivered to non-controller seat {d.seat}",
                    d,
                    slot,
                )
            self._grant(d, slot, code, "set", public=False, stats=None)
        row = self._event(d, actor=con, slot=slot, code=code, public=False)
        return row

    def _summon(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 15, "SUMMON")
        code = _u32(raw, 1)
        con, loc, seq, pos = _loc(raw, 5)
        if con not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "summon controller", index=d.index)
        slot = Slot(con, loc, seq)
        faceup = _faceup(pos)
        if code and not faceup and d.seat != con:
            self._breach(
                REASON_UNEXPECTED_DISCLOSURE,
                f"face-down summon code {code} delivered to non-controller seat {d.seat}",
                d,
                slot,
            )
        if code:
            self._grant(d, slot, code, "summon", public=faceup, stats=None, consume_floating=True)
        row = self._event(d, actor=con, slot=slot, code=code, public=faceup and bool(code))
        if faceup:
            self._sync_event_public(d.index, slot)
        return row

    def _shuffle_list(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 6, "SHUFFLE_HAND/EXTRA")
        player = _u8(raw, 1)
        loc = C.LOCATION_HAND if raw[0] == C.MSG_SHUFFLE_HAND else C.LOCATION_EXTRA
        count = _u32(raw, 2)
        _need(raw, 6 + 4 * count, "shuffle codes")
        self._demote_pile(d.seat, player, loc, "shuffled")
        for i in range(count):
            code = _u32(raw, 6 + 4 * i)
            if code and d.seat != player:
                self._breach(
                    REASON_UNEXPECTED_DISCLOSURE,
                    f"SHUFFLE code {code} delivered to non-owner seat {d.seat}",
                    d,
                    Slot(player, loc, i),
                )
            if code:
                self._grant(d, Slot(player, loc, i), code, "shuffle", public=False, consume_floating=True)
        self._sizes[(d.seat, player, loc)] = count
        return self._event(d, actor=player, slot=None, code=0, public=False)

    def _shuffle_deck(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 2, "SHUFFLE_DECK")
        player = _u8(raw, 1)
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "SHUFFLE_DECK player", index=d.index)
        self._demote_pile(d.seat, player, C.LOCATION_DECK, "shuffled")
        return self._event(d, actor=player, slot=None, code=0, public=False)

    def _reverse_deck(self, raw: bytes, d: Delivery) -> EventRecord:
        self._demote_pile(d.seat, 0, C.LOCATION_DECK, "reversed")
        self._demote_pile(d.seat, 1, C.LOCATION_DECK, "reversed")
        return self._event(d, actor=d.seat, slot=None, code=0, public=False)

    def _swap_grave_deck(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 2, "SWAP_GRAVE_DECK")
        player = _u8(raw, 1)
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "SWAP_GRAVE_DECK player", index=d.index)
        # The deck and grave multisets are exchanged and the new grave rows are public. The
        # message carries no rows, and MyCard's native form is 2 bytes while EDOPro's is longer;
        # without a refresh we cannot bind the new public rows. Refuse instead of guessing.
        raise UnsupportedVisibility(
            REASON_UNSUPPORTED_SWAP,
            "SWAP_GRAVE_DECK has no row payload; bind via a refresh",
            index=d.index,
            seat=d.seat,
            slot=None,
        )

    def _chaining(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 33, "CHAINING")
        code = _u32(raw, 1)
        con, loc, seq, pos = _loc(raw, 5)
        if con not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "CHAINING controller", index=d.index)
        count = _u32(raw, 29)
        _faceup(pos)  # POS_REVEAL is MyCard-only and not a shared source
        slot = Slot(con, loc, seq)
        # MSG_CHAINING names the activated code to both native clients, including a hand trap;
        # the activation itself is the public disclosure (review A §1.2).
        if code:
            self._grant(d, slot, code, "chain", public=True, stats=None, consume_floating=True)
            if (d.seat, count) not in self._chains:
                self._chains[(d.seat, count)] = ChainLink(
                    count, d.index, slot, code, self._provenance(d, "chain", public=True)
                )
        row = self._event(d, actor=con, slot=slot, code=code, public=bool(code))
        self._sync_event_public(d.index, slot)
        return row

    def _chain_solved(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 2, "CHAIN_SOLVED")
        count = _u8(raw, 1)
        link = self._chains.pop((d.seat, count), None)
        if link is not None:
            # the chain bit ends; the identity survives through the card's current slot
            grant = self._current.get((d.seat, link.slot))
            if grant is not None and grant.provenance.cause == "chain":
                self._memory.pop((d.seat, link.slot), None)  # keep current, just clear the token
        return self._event(d, actor=d.seat, slot=None, code=0, public=False)

    def _chain_revoked(self, raw: bytes, d: Delivery) -> EventRecord:
        _need(raw, 2, "CHAIN_NEGATED/DISABLED")
        count = _u8(raw, 1)
        link = self._chains.pop((d.seat, count), None)
        if link is None:
            return self._event(d, actor=d.seat, slot=None, code=0, public=False)
        # the identity the activation granted does not survive the negation; the seat still remembers that it saw
        # the activation. Both native servers deliver the negation to both seats, so each seat ends its own grant.
        # `link.slot` follows the card (`_move`, `_reseq`); a grant a later message made there (the card sent
        # face-up to the Graveyard as cost, or another card that shifted in) is not the activation's and stays. A
        # card activated where it is shown anyway (Graveyard, field) keeps its identity.
        grant = self._current.get((d.seat, link.slot))
        if (link.slot.location in PRIVATE_PILES and grant is not None and grant.provenance.cause == "chain"
                and grant.provenance.message_index == link.index):  # fmt: skip
            self._end_current(d.seat, link.slot, "chain_negated", remember_slot=True)
        rows = self._events.get(link.index, {})
        for seat, row in list(rows.items()):
            rows[seat] = EventRecord(
                index=row.index,
                seat=row.seat,
                message_type=row.message_type,
                actor=row.actor,
                slot=row.slot,
                code=row.code,
                public=False,
                order=row.order,
                revoked=True,
                revoked_reason="chain_negated",
            )
        return self._event(d, actor=d.seat, slot=link.slot, code=0, public=False)

    def _chain_end(self, raw: bytes, d: Delivery) -> EventRecord:
        for key in [k for k in self._chains if k[0] == d.seat]:
            del self._chains[key]  # chain bits end; identity grants (current slots) stay
        return self._event(d, actor=d.seat, slot=None, code=0, public=False)

    # --- refresh packets --------------------------------------------------------------------

    def _refresh_location(self, raw: bytes, d: Delivery) -> EventRecord | None:
        _need(raw, 7, "UPDATE_DATA")
        player, loc = raw[1], raw[2]
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "UPDATE_DATA player", index=d.index)
        cards = Q.parse_location(raw[3:], player, loc)
        flags = _location_flags(raw[3:])
        if len(flags) != len(cards):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "UPDATE_DATA slot count", index=d.index)
        event: EventRecord | None = None
        for seq, (card, row_flags) in enumerate(zip(cards, flags, strict=True)):
            if card is None:
                slot = Slot(player, loc, seq)
                self._end_current(d.seat, slot, "refresh_empty")
                self._memory.pop((d.seat, slot), None)
                continue
            event = self._refresh_row(d, player, loc, seq, card, row_flags) or event
        return event

    def _refresh_card(self, raw: bytes, d: Delivery) -> EventRecord | None:
        _need(raw, 5, "UPDATE_CARD")
        player, loc, seq = raw[1], raw[2], raw[3]
        if player not in (0, 1):
            raise UnsupportedVisibility(REASON_MALFORMED_MESSAGE, "UPDATE_CARD player", index=d.index)
        card = Q.CardState(player, loc, seq, owner=player)
        Q.parse_card(raw[4:], 0, card)
        flags, _end = _record_flags(raw, 4)
        return self._refresh_row(d, player, loc, seq, card, flags)

    def _refresh_row(
        self,
        d: Delivery,
        player: int,
        loc: int,
        seq: int,
        card: Q.CardState,
        flags: frozenset[int] | None = None,
    ) -> EventRecord | None:
        slot = Slot(player, loc, seq)
        code = card.code
        if code == 0:
            self._end_current(d.seat, slot, "refresh_hidden", remember_slot=True)
            return None
        faceup = _faceup(card.position)
        opponent = d.seat != player
        if opponent and not faceup:
            if loc in (C.LOCATION_MZONE, C.LOCATION_SZONE):
                if not d.public:
                    self._breach(
                        REASON_UNEXPECTED_DISCLOSURE,
                        f"face-down on-field code {code} in a private refresh for seat {d.seat}",
                        d,
                        slot,
                    )
                # EDOPro's public refresh materialises EFFECT_PUBLIC on a set card: declared
                # native divergence, recorded, never inferred from a live query.
                divergent = "effect_public_on_field"
            elif loc == C.LOCATION_HAND and d.public and card.public:
                # A hand record in the non-owner's refresh is sent only because the core marked
                # the card public (chain-related or EFFECT_PUBLIC): card.cpp:193-197,
                # core_utils.cpp:149-159,224-232. The disclosure is the point; the grant is
                # public and ends like any other hand grant.
                divergent = None
            elif loc in (C.LOCATION_GRAVE, C.LOCATION_OVERLAY):
                divergent = None
            else:
                self._breach(
                    REASON_UNEXPECTED_DISCLOSURE,
                    f"hidden refresh code {code} at {loc:#x} delivered to opponent seat {d.seat}",
                    d,
                    slot,
                )
                divergent = None
        else:
            divergent = None
        stats = _stats_for(card, flags)
        self._grant(
            d,
            slot,
            code,
            "refresh",
            stats=stats,
            public=bool(d.public and opponent),
            consume_floating=True,
            divergent=divergent,
        )
        row = self._event(d, actor=player, slot=slot, code=code, public=bool(d.public and opponent))
        self._sync_event_public(d.index, slot)
        return row


NEUTRAL_TYPES = frozenset({
    C.MSG_RETRY, C.MSG_HINT, C.MSG_WAITING, C.MSG_WIN, C.MSG_REQUEST_DECK,
    C.MSG_SELECT_BATTLECMD, C.MSG_SELECT_IDLECMD, C.MSG_SELECT_EFFECTYN, C.MSG_SELECT_YESNO,
    C.MSG_SELECT_OPTION, C.MSG_SELECT_CARD, C.MSG_SELECT_CHAIN, C.MSG_SELECT_PLACE,
    C.MSG_SELECT_POSITION, C.MSG_SELECT_TRIBUTE, C.MSG_SORT_CHAIN, C.MSG_SELECT_COUNTER,
    C.MSG_SELECT_SUM, C.MSG_SELECT_DISFIELD, C.MSG_SORT_CARD, C.MSG_SELECT_UNSELECT_CARD,
    C.MSG_ROCK_PAPER_SCISSORS, C.MSG_ANNOUNCE_RACE, C.MSG_ANNOUNCE_ATTRIB, C.MSG_ANNOUNCE_CARD,
    C.MSG_ANNOUNCE_NUMBER, C.MSG_CARD_SELECTED, C.MSG_RANDOM_SELECTED,
    C.MSG_SUMMONED, C.MSG_SPSUMMONED, C.MSG_FLIPSUMMONED, C.MSG_CHAINED,
    C.MSG_CHAIN_SOLVING, C.MSG_FIELD_DISABLED, C.MSG_ATTACK, C.MSG_BATTLE,
    C.MSG_DAMAGE, C.MSG_RECOVER, C.MSG_LPUPDATE, C.MSG_PAY_LPCOST,
    C.MSG_ADD_COUNTER, C.MSG_REMOVE_COUNTER, C.MSG_EQUIP, C.MSG_UNEQUIP,
    C.MSG_CARD_TARGET, C.MSG_CANCEL_TARGET, C.MSG_BECOME_TARGET,
    C.MSG_ATTACK_DISABLED, C.MSG_DAMAGE_STEP_START, C.MSG_DAMAGE_STEP_END, C.MSG_TOSS_COIN,
    C.MSG_TOSS_DICE, C.MSG_HAND_RES, C.MSG_MATCH_KILL, C.MSG_PLAYER_HINT, C.MSG_CARD_HINT,
    C.MSG_AI_NAME, C.MSG_SHOW_HINT, C.MSG_MISSED_EFFECT,
})  # fmt: skip


def fold(
    deliveries: Sequence[Delivery],
    *,
    deck_lists: Mapping[int, Sequence[int]] | None = None,
    deck_counts: Mapping[int, int] | None = None,
    extra_counts: Mapping[int, int] | None = None,
    hand_sizes: Mapping[int, int] | None = None,
) -> VisibilityLedger:
    """Convenience: begin a duel and fold an ordered delivery list."""
    ledger = VisibilityLedger()
    ledger.begin_duel(
        deck_lists=deck_lists, deck_counts=deck_counts, extra_counts=extra_counts, hand_sizes=hand_sizes
    )
    for delivery in deliveries:
        ledger.apply(delivery)
    return ledger
