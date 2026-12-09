"""V2 board source: every code, stat, public flag and memory from the seat's visibility ledger.

`LedgerBoardSource(base, ledger, me)` wraps any board source (``mycard/board_source.py``,
``engine/obs.DuelSource``, a ``StreamState``) without changing its row layout: ``query_location``
returns the same number of CardStates in the same order, so tensor row indices and option indices
stay v1's.  What changes is content:

* ``code`` -- the ledger's current identity for ``(me, slot)``; 0 when the seat was not told it.
  Own deck and own Extra Deck keep the base rows (composition: the seat submitted the list, and
  the deck's order is never a policy input -- ``Board`` sorts it), overlay materials keep the
  base codes (public by rule: they are face-up under an Xyz monster).
* ``stats`` -- ``ledger.stats(me, slot)``: the values the seat's last native refresh delivered for
  that slot, including ``position``; a stat-less grant of the same card keeps them, so a summon,
  set, activation or chain no longer zeroes a visible row. Every stat column is zeroed when no
  native refresh has delivered it yet (own hand until the host refreshes it).
* ``public`` -- ``ledger.public(slot)`` from a ledger fed *both* seats' deliveries, so a face-up
  card both seats see is public and a card only one seat was shown is not.  Board renders this
  column from ``Row.public``; the row's ``visible`` flag is the separate visible-to-me predicate
  (own rows, or a current identity for this seat, e.g. a confirmed face-down card).
* chain -- link codes come from the ledger's per-seat chain records, never from the query.
* memory -- ``LedgerMemory`` exposes the ledger's slot memory and floating copies to
  ``Board.knowledge`` (``card_known`` / ``known_code``), so an opponent hidden hand row is named
  only from a disclosure the ledger kept.
* history -- ``history_entries`` rewrites an entry's public flag from the ledger: an opponent's
  entry keeps its card code only when this seat was given that code (a current identity, a
  remembered/floating copy, an unrevoked event copy, or the shared public map) or submitted it in
  its own deck list; otherwise, and for a negated activation, the flag is cleared and the history
  transform blanks the code. v1 kept a SPSUMMON/ACTIVATE option's code by kind alone, so an
  opponent's private command list (an Extra Deck link-summon option in SELECT_IDLECMD, EDOPro
  start 124638) named a card this seat was never told.

Named v2 gaps (the column is filled with 0, never with a base/query value):

==============================  ==================================================  ==============
class                           why the ledger cannot supply it today               filled with
==============================  ==================================================  ==============
stats                           no native refresh delivered this slot yet (the        0
                                host's own-hand refresh is the remaining class)
own deck rows                   base composition, code-sorted and order-free        base code
own face-down Extra rows        base composition (the submitted extra list)         base code
overlay material rows           public by rule, no per-overlay slot grant           base code
chain link code                 ledger chain record while the link is unresolved   0 if absent
history public flag             no delivery/own-list/public grant for the code   0
                                -> the flag is cleared, never the base's
own hand stats                  no refresh -> no stats grant                       0
own face-down SPSUMMON code     legacy.translate zeroes MyCard's owner copy        0
own hand slot at a mid-hand     DRAW without an established hand length            0
  prefix                        (row_unbound)
announce-pool option code       the select message names the chooser's pool        option code
==============================  ==================================================  ==============
"""

from __future__ import annotations

from dataclasses import replace

from decklight.engine import constants as C
from decklight.engine.player_view import Slot, VisibilityLedger
from decklight.engine.query import CardState

_STAT_FIELDS = (
    "type", "attribute", "race", "level", "rank", "link", "link_marker",
    "attack", "defense", "base_attack", "base_defense", "lscale", "rscale", "status",
    "position",
)  # fmt: skip


def _static_public(c: CardState) -> bool:
    """v1's `Board._public` rule, used only for the composition pass-through rows."""
    if c.location in (C.LOCATION_GRAVE, C.LOCATION_OVERLAY):
        return True
    return c.public or bool(c.position & C.POS_FACEUP and c.location != C.LOCATION_HAND)


class LedgerMemory:
    """The `memory` surface `Board.knowledge` reads, backed by the ledger.

    ``known[p][i]``: "the seat 1-p ... " in v1 terms "the other player knows p holds a copy of
    this code"; here it is the ledger's own slot memory/current identity for p's hand row (the
    opponent's view is asked for a seat's own rows when the ledger was fed both seats).
    ``slot[p][i]``: the identity can be attached to that exact row (not a floating code).
    """

    def __init__(self, ledger: VisibilityLedger, me: int, sizes: dict[int, int]) -> None:
        self.known = [[False] * sizes[p] for p in (0, 1)]
        self.slot = [[False] * sizes[p] for p in (0, 1)]
        self.codes = [[0] * sizes[p] for p in (0, 1)]
        for p in (0, 1):
            viewer = me if p != me else 1 - me
            for i in range(sizes[p]):
                slot = Slot(p, C.LOCATION_HAND, i)
                mem = ledger.memory(viewer, slot)
                grant = ledger.identity(viewer, slot)
                if p == me:
                    # my own row: the opponent's memory/current identity is what they know
                    self.known[p][i] = mem is not None or grant is not None
                    self.slot[p][i] = self.known[p][i]
                    continue
                if mem is not None:
                    row = mem.code
                elif grant is not None:
                    row = grant.code
                else:
                    row = 0
                self.known[p][i] = row != 0
                self.slot[p][i] = row != 0
                self.codes[p][i] = row


class LedgerBoardSource:
    """A `BoardSource` whose content is the visibility ledger for one seat."""

    def __init__(self, base, ledger: VisibilityLedger, me: int) -> None:
        if me not in (0, 1):
            raise ValueError(f"me must be 0 or 1, got {me}")
        self.base = base
        self.ledger = ledger
        self.me = me
        self._base_rows: dict[tuple[int, int, int], CardState] = {}

    # --- BoardSource surface ------------------------------------------------------------------

    def query_location(self, player: int, location: int, flags=None):
        rows = self.base.query_location(player, location, flags) if flags is not None else \
            self.base.query_location(player, location)  # fmt: skip
        out: list[CardState | None] = []
        for c in rows:
            if c is None:
                out.append(None)
                continue
            self._base_rows[(player, location, c.sequence)] = c
            if player == self.me and location in (C.LOCATION_DECK, C.LOCATION_EXTRA):
                out.append(c)  # composition pass-through (gap table)
                continue
            slot = Slot(player, location, c.sequence)
            grant = self.ledger.identity(self.me, slot)
            memory = self.ledger.memory(self.me, slot) if location == C.LOCATION_HAND else None
            new = replace(c)
            if grant is not None:
                new.code = grant.code
            elif memory is not None:
                # kept so `Board.knowledge` can name the row; the row is still not visible
                new.code = memory.code
            else:
                new.code = 0
            stats = self.ledger.stats(self.me, slot) if grant is not None else None
            if stats is None:
                for name in _STAT_FIELDS:
                    setattr(new, name, 0)
            else:
                for name in _STAT_FIELDS:
                    setattr(new, name, getattr(stats, name))
            new.public = self.ledger.public(slot)
            out.append(new)
        return out

    def field_state(self):
        lps, chain = self.base.field_state()
        out = []
        for count, link in enumerate(chain, 1):
            rec = self.ledger._chains.get((self.me, count))  # read-only: no public chain listing
            out.append(replace(link, code=rec.code if rec is not None else 0))
        return lps, out

    @property
    def turn(self) -> int:
        return self.base.turn

    @property
    def phase(self) -> int:
        return self.base.phase

    @property
    def first_player(self):
        return self.base.first_player

    @property
    def turn_player(self) -> int:
        return self.base.turn_player

    @property
    def memory(self) -> LedgerMemory:
        sizes = {}
        for p in (0, 1):
            n = self.ledger.pile_size(p, C.LOCATION_HAND, viewer=self.me) or 0
            n = max(n, self._hand_rows(p))
            sizes[p] = n
        return LedgerMemory(self.ledger, self.me, sizes)

    # --- the two predicates Board reads -------------------------------------------------------

    def visible(self, controller: int, location: int, sequence: int, overlay_index: int = 0) -> bool:
        if location & C.LOCATION_OVERLAY or location == C.LOCATION_OVERLAY:
            return True  # public by rule
        if controller == self.me:
            return True  # own rows: hand/field/grave/deck/extra composition
        return self.ledger.identity(self.me, Slot(controller, location, sequence, overlay_index)) is not None

    def public(self, controller: int, location: int, sequence: int, overlay_index: int = 0) -> bool:
        if location & C.LOCATION_OVERLAY or location == C.LOCATION_OVERLAY:
            return True  # public by rule
        if controller == self.me and location in (C.LOCATION_DECK, C.LOCATION_EXTRA):
            c = self._base_rows.get((controller, location, sequence))
            return _static_public(c) if c is not None else False
        return self.ledger.public(Slot(controller, location, sequence, overlay_index))

    # --- history ------------------------------------------------------------------------------

    def _revoked(self, msg_type: int, code: int, actor: int) -> bool:
        """A later negation/disable revoked this event for any seat (the chain link's event)."""
        for rows in self.ledger._events.values():  # read-only: no public event listing
            for row in rows.values():
                if row.revoked and row.message_type == msg_type and row.code == code and row.actor == actor:
                    return True
        return False

    def history_entries(self, entries):
        """Copy of `entries` as this seat can hold them: an opponent entry keeps its card code only
        when this seat was given that code (ledger delivery or own deck list), else its public flag
        is cleared and `obs._history_row` blanks the code; a negated activation is cleared the same
        way. Apply to every history window (`history`, `hist_long`, `obs_history`)."""
        out = []
        held: set[int] | None = None
        for e in entries:
            public = e.public
            if public:
                code = int(e.row[2]) if len(e.row) > 2 else 0
                if e.actor != self.me and code:
                    if held is None:
                        held = self._held_codes()
                    if code not in held:
                        public = False
                if public and len(e.row) > 6 and e.row[6] and self._revoked(int(e.row[6]), code, e.actor):
                    public = False
            out.append(e if public == e.public else replace(e, public=public))
        return out

    def _held_codes(self) -> set[int]:
        """Card codes this seat holds evidence for: its own deck list, every unrevoked event copy
        delivered to it, current identities, remembered/floating copies, and the shared public map
        (what both seats were told). Read-only."""
        ledger, me = self.ledger, self.me
        codes = {int(code) for code in ledger._deck_list[me] if ledger._deck_list[me][code]}
        for rows in ledger._events.values():
            row = rows.get(me)
            if row is not None and row.code and not row.revoked:
                codes.add(int(row.code))
        for (seat, _slot), grant in ledger._current.items():
            if seat == me and grant.code:
                codes.add(int(grant.code))
        for (seat, _slot), mem in ledger._memory.items():
            if seat == me and mem.code:
                codes.add(int(mem.code))
        for (seat, _loc, code), n in ledger._floating.items():
            if seat == me and n and code:
                codes.add(int(code))
        for grant in ledger._public.values():
            if grant.code:
                codes.add(int(grant.code))
        return codes

    # --- helpers ------------------------------------------------------------------------------

    def _hand_rows(self, p: int) -> int:
        return 1 + max(
            (seq for (con, loc, seq) in self._base_rows if con == p and loc == C.LOCATION_HAND), default=-1
        )
