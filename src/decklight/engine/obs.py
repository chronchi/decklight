"""Observation arrays for the player to act (docs/design/obs_spec.md). Reference implementation for the C++ env."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from decklight.engine import constants as C
from decklight.engine import query as Q
from decklight.engine.actions import Decision, Kind, Option
from decklight.engine.messages import CardRef

OBS_VERSION = 1
MAX_CARDS, CARD_COLS = 160, 21
MAX_CHAIN, CHAIN_COLS = 16, 5
MAX_OPTIONS, ACTION_COLS = 64, 10
HISTORY, HISTORY_COLS = 32, 13
HISTORY_MAX = 512  # long salient window (obs v2, docs/design/obs_spec.md); v1 HISTORY stays the reference
HLOG_COLS = 14  # history_log: stored option row (10) + actor, turn, phase, public
GLOBAL_COLS = 24

#: Every obs tensor column that holds a card code and is passed to
#: ``CardText`` (decklight.model) (directly, or through ``ActionEmbed`` which both the option
#: head and the history encoder share). ``cards`` col 0 (``encode_cards``),
#: ``chain`` col 1 (chain link handler), ``actions`` cols 2-3,
#: ``history`` cols 2-3 (``code`` and ``effect_code`` via ``ActionEmbed``) and
#: the observable window ``obs_history`` cols 2-3 (fed into ``history`` for an
#: observable net). Columns holding card *rows* (``actions``/``history`` col 1,
#: ``chain`` col 0) are indices into the card tokens, not codes, and are untouched.
CODE_COLUMNS = [
    {"key": "cards", "col": 0},
    {"key": "chain", "col": 1},
    {"key": "actions", "col": 2},
    {"key": "actions", "col": 3},
    {"key": "history", "col": 2},
    {"key": "history", "col": 3},
    {"key": "obs_history", "col": 2},
    {"key": "obs_history", "col": 3},
]

# Option kinds that carry no information for future decisions: PASS answers and zone picks
# (MSG_SELECT_PLACE / DISFIELD). Auto-taken single options are already never recorded.
SALIENT_SKIP = frozenset({Kind.PASS, Kind.PLACE})  # == {11, 19}; row col 0 is the int kind

STATUS_OBS_MASK = (
    C.STATUS_DISABLED | C.STATUS_SET_TURN | C.STATUS_SUMMON_TURN | C.STATUS_FLIP_SUMMON_TURN
    | C.STATUS_SPSUMMON_TURN | C.STATUS_FORM_CHANGED | C.STATUS_ATTACK_CANCELED | C.STATUS_CHAINING
    | C.STATUS_FORBIDDEN
)  # fmt: skip

LOC_ID = {
    C.LOCATION_DECK: 1, C.LOCATION_HAND: 2, C.LOCATION_MZONE: 3, C.LOCATION_SZONE: 4,
    C.LOCATION_GRAVE: 5, C.LOCATION_REMOVED: 6, C.LOCATION_EXTRA: 7, C.LOCATION_OVERLAY: 8,
}  # fmt: skip
_MZONE_POS = {
    C.POS_FACEUP_ATTACK: 1,
    C.POS_FACEDOWN_ATTACK: 2,
    C.POS_FACEUP_DEFENSE: 3,
    C.POS_FACEDOWN_DEFENSE: 4,
}
_ROW_LOCS = (
    C.LOCATION_HAND,
    C.LOCATION_MZONE,
    C.LOCATION_SZONE,
    C.LOCATION_GRAVE,
    C.LOCATION_REMOVED,
    C.LOCATION_EXTRA,
)


def i32(v: int) -> int:
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v >= 1 << 31 else v


def loc_id(location: int) -> int:
    return LOC_ID[C.LOCATION_OVERLAY] if location & C.LOCATION_OVERLAY else LOC_ID.get(location, 0)


def ref_key(ref: CardRef) -> tuple[int, int, int, int]:
    """Row key of a card as messages name it. Overlay units: (holder con, OVERLAY, holder seq, index)."""
    if ref.location & C.LOCATION_OVERLAY:
        return (ref.controller, C.LOCATION_OVERLAY, ref.sequence, ref.position)
    return (ref.controller, ref.location, ref.sequence, 0)


@dataclass(slots=True)
class Row:
    card: Q.CardState
    visible: bool  # identity known to the viewer
    #: rendered public column; None keeps the v1 static rule (`Board._public`). A v2 source
    #: supplies it from the visibility ledger (`LedgerBoardSource.public`).
    public: bool | None = None

    def public_flag(self) -> bool:
        return Board._public(self.card) if self.public is None else self.public


class DuelSource:
    """A `BoardSource` over a live engine duel (absolute engine seats).

    `Board` reads its source only through this surface; a plain duel is wrapped
    automatically, so existing `Board(duel, me)` callers keep working.
    """

    def __init__(self, duel) -> None:
        self._duel = duel

    def query_location(self, player: int, location: int, flags: int = Q.CARD_FLAGS):
        return self._duel.query_location(player, location, flags)

    def field_state(self) -> tuple[tuple[int, int], list[Q.ChainLink]]:
        """(lps, chain links), parsed from the query-field buffer."""
        field = self._duel.query_field()
        return Q.lps(field), Q.parse_chain(field)

    @property
    def turn(self) -> int:
        return self._duel.turn

    @property
    def phase(self) -> int:
        return self._duel.phase

    @property
    def first_player(self):
        return self._duel.first_player

    @property
    def turn_player(self) -> int:
        return self._duel.turn_player

    @property
    def memory(self):
        return self._duel.memory


def _source_of(source) -> DuelSource:
    """Wrap a raw duel; anything with `field_state` already is a board source."""
    return source if hasattr(source, "field_state") else DuelSource(source)


class Board:
    """All cards as seen by `me`, in obs row order, with a lookup from message card refs to rows."""

    def __init__(self, source, me: int) -> None:
        self.me = me
        src = _source_of(source)
        q = {(p, loc): src.query_location(p, loc) for p in (0, 1) for loc in Q.QUERY_LOCATIONS}
        self.counts = {k: sum(c is not None for c in v) for k, v in q.items()}
        self.lp, self.chain = src.field_state()
        # v2 board sources supply the two predicates; a plain source keeps v1's static rule
        see = getattr(src, "visible", None)
        pub = getattr(src, "public", None)
        rows: list[Row] = []
        for p in (me, 1 - me):
            mine = p == me
            for loc in _ROW_LOCS:
                for c in q[(p, loc)]:
                    if c is None:
                        continue
                    if loc == C.LOCATION_EXTRA and not mine and not c.position & C.POS_FACEUP:
                        continue
                    visible = mine or (see(p, loc, c.sequence) if see is not None else self._public(c))
                    public = pub(p, loc, c.sequence) if pub is not None else None
                    rows.append(Row(c, visible, public))
            for c in q[(p, C.LOCATION_MZONE)]:
                for i, code in enumerate(c.overlay if c else ()):
                    rows.append(
                        Row(
                            Q.CardState(
                                p, C.LOCATION_OVERLAY, c.sequence, code, public=True, overlay_index=i
                            ),
                            True,
                            True if pub is not None else None,
                        )
                    )
        deck = sorted((c for c in q[(me, C.LOCATION_DECK)] if c), key=lambda c: (c.code, c.sequence))
        rows += [Row(c, True, pub(me, C.LOCATION_DECK, c.sequence) if pub is not None else None)
                 for c in deck]  # fmt: skip
        self.truncated = max(0, len(rows) - MAX_CARDS)
        self.rows = rows[:MAX_CARDS]
        self.index: dict[tuple[int, int, int, int], int] = {}
        for i, r in enumerate(self.rows):
            c = r.card
            self.index[(c.controller, c.location, c.sequence, c.overlay_index)] = i

    @staticmethod
    def _public(c: Q.CardState) -> bool:
        if c.location in (C.LOCATION_GRAVE, C.LOCATION_OVERLAY):
            return True
        return c.public or bool(c.position & C.POS_FACEUP and c.location != C.LOCATION_HAND)

    def row_of(self, ref: CardRef | None) -> int:
        return -1 if ref is None else self.index.get(ref_key(ref), -1)

    def option_code(self, opt: Option) -> int:
        """The code the viewer may see for an option's card."""
        if opt.card is None:
            return opt.code
        r = self.row_of(opt.card)
        if r >= 0:
            if not self.rows[r].visible:
                return 0
            if opt.code:
                return opt.code
            # A filtered stream names visible cards with code 0 (e.g. an offered card
            # whose ref misses the client's row mapping); the row holds the knowledge.
            return self.rows[r].card.code
        # a card offered from a hidden pile (Deck, face-down Extra Deck) is revealed to the chooser by the effect
        # (e.g. looking at the opponent's Extra Deck); face-down field cards are rows above and stay hidden
        if opt.card.controller == self.me or opt.card.location in (C.LOCATION_DECK, C.LOCATION_EXTRA):
            return opt.code
        return 0

    def visible_codes(self) -> set[int]:
        return {r.card.code for r in self.rows if r.visible and r.card.code}

    # --- arrays ---

    def cards(self, selected: Sequence[CardRef] = ()) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((MAX_CARDS, CARD_COLS), np.int32)
        mask = np.zeros(MAX_CARDS, bool)
        for i, r in enumerate(self.rows):
            out[i] = self._card_row(r)
            mask[i] = True
        for ref in selected:
            if (i := self.row_of(ref)) >= 0:
                out[i, 20] = 1
        return out, mask

    def knowledge(self, memory) -> tuple[np.ndarray, np.ndarray]:
        """Card-knowledge memory (obs v2, docs/design/obs_spec.md): per card row, `card_known` uint8 [160]
        (1 = opponent's hidden card whose identity I remember and can point at, i.e. no shuffle since it was
        revealed; 2 = my own hidden card the opponent knows I hold a copy of, else 0) and `known_code` int32 [160] (the remembered passcode for
        `card_known == 1` rows, else 0)."""
        known = np.zeros(MAX_CARDS, np.uint8)
        code = np.zeros(MAX_CARDS, np.int32)
        for i, r in enumerate(self.rows):
            c = r.card
            if c.location != C.LOCATION_HAND:
                continue
            hk = memory.known[c.controller]
            if not (0 <= c.sequence < len(hk) and hk[c.sequence]):
                continue
            if c.controller == self.me:
                known[i] = 2  # my own hand is visible to me; the flag is about the opponent
            elif not r.visible and memory.slot[c.controller][c.sequence]:  # a floating code names no row
                known[i] = 1
                code[i] = c.code
        return known, code

    def _card_row(self, r: Row) -> list[int]:
        c, me = r.card, self.me
        loc = c.location
        if loc == C.LOCATION_MZONE:
            pos = _MZONE_POS.get(c.position, 0)
        elif loc in (C.LOCATION_HAND, C.LOCATION_DECK, C.LOCATION_OVERLAY):
            pos = 0
        else:
            pos = 5 if c.position & C.POS_FACEUP else 6
        seq = 0 if loc == C.LOCATION_DECK else c.sequence + 1
        public = int(r.public_flag())
        base = [0, LOC_ID[loc], seq, c.controller ^ me, 0, pos, public]
        if not r.visible:
            return base + [0] * 14
        base[0], base[4] = c.code, c.owner ^ me if loc != C.LOCATION_OVERLAY else c.controller ^ me
        race = (c.race & 0xFFFFFFFF) | ((c.race >> 62 & 1) << 31)
        return base + [
            c.type, c.attribute, i32(race), c.level, c.rank, c.link, c.link_marker,
            c.attack, c.defense, c.base_attack, c.base_defense,
            c.lscale | c.rscale << 8, c.status & STATUS_OBS_MASK, 0,
        ]  # fmt: skip

    def chain_array(self) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((MAX_CHAIN, CHAIN_COLS), np.int32)
        mask = np.zeros(MAX_CHAIN, bool)
        for i, ch in enumerate(self.chain[:MAX_CHAIN]):
            ref = CardRef(ch.code, ch.controller, ch.location, ch.sequence, ch.position)
            out[i] = [self.row_of(ref), ch.code, i32(ch.description >> 20), ch.description & 0xFFFFF,
                      ch.triggering_controller ^ self.me]  # fmt: skip
            mask[i] = True
        return out, mask

    def global_array(self, source, msg_type: int, obs_version: int = OBS_VERSION) -> np.ndarray:
        me, opp = self.me, 1 - self.me
        g = [i32(self.lp[me]), i32(self.lp[opp]), source.turn, source.phase, int(source.first_player == me),
             int(source.turn_player == me)]  # fmt: skip
        for p in (me, opp):
            g += [self.counts[(p, loc)] for loc in Q.QUERY_LOCATIONS]
        g += [len(self.chain), msg_type, self.truncated, int(obs_version)]
        return np.array(g, np.int32)

    def option_row(self, opt: Option, msg_type: int, step: int) -> list[int]:
        ref = opt.card
        ctrl = -1 if ref is None else ref.controller ^ self.me
        loc = 0 if ref is None else loc_id(ref.location)
        return [int(opt.kind), self.row_of(ref), self.option_code(opt), i32(opt.desc >> 20), opt.desc & 0xFFFFF,
                i32(opt.arg), msg_type, loc, ctrl, step]  # fmt: skip


def actions_array(board: Board, dec: Decision, opts: Sequence[Option]) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros((MAX_OPTIONS, ACTION_COLS), np.int32)
    mask = np.zeros(MAX_OPTIONS, bool)
    for i, o in enumerate(opts[:MAX_OPTIONS]):
        out[i] = board.option_row(o, dec.msg.type, dec.step)
        mask[i] = True
    return out, mask


# Taking these reveals the card to the opponent.
_REVEALING = frozenset({Kind.ACTIVATE, Kind.SUMMON, Kind.SPSUMMON, Kind.REPOS, Kind.ATTACK})


@dataclass(slots=True)
class HistoryEntry:
    row: list[int]  # option row from the actor's view (card col set to -1)
    actor: int  # absolute player
    turn: int
    phase: int
    public: bool  # does the other player see the card identity?


def history_entry(board: Board, opt: Option, msg_type: int, step: int, turn: int, phase: int) -> HistoryEntry:
    row = board.option_row(opt, msg_type, step)
    row[1] = -1
    if opt.kind in _REVEALING:
        public = True
    elif opt.card is None:
        public = not (opt.kind == Kind.POSITION and opt.arg & C.POS_FACEDOWN)
    else:
        r = board.row_of(opt.card)
        public = opt.card.controller != board.me or (r >= 0 and board.rows[r].public_flag())
    return HistoryEntry(row, board.me, turn, phase, public)


def _history_row(e: HistoryEntry, me: int, turn: int) -> list[int]:
    """One recorded entry as seen by `me`: the single transform both history windows share."""
    row = list(e.row)
    if row[8] >= 0:
        row[8] ^= e.actor ^ me
    if e.actor != me and not e.public:
        row[2] = row[3] = row[4] = 0
    return row + [e.actor ^ me, turn - e.turn, e.phase]


def history_array(
    entries: Sequence[HistoryEntry], me: int, turn: int, n: int = HISTORY, salient: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The most recent ≤ n entries, most-recent-first. `salient` skips PASS / PLACE entries (obs v2
    `hist_long`); the default reproduces the v1 `history` window exactly."""
    if salient:
        entries = [e for e in entries if e.row[0] not in SALIENT_SKIP]
    out = np.zeros((n, HISTORY_COLS), np.int32)
    mask = np.zeros(n, bool)
    for i, e in enumerate(reversed(entries[-n:])):
        out[i] = _history_row(e, me, turn)
        mask[i] = True
    return out, mask


def build_obs(
    board: Board,
    dec: Decision,
    opts: Sequence[Option],
    history: Sequence[HistoryEntry],
    source,
    obs_history: Sequence[HistoryEntry] | None = None,
    obs_version: int = OBS_VERSION,
) -> dict[str, np.ndarray]:
    """The policy input for one pending decision: every view builds it through this
    function, so a network client sees the same arrays as the engine seat (up to what
    the filtered stream cannot reconstruct). `source` is a board source (turn, phase,
    first_player, turn_player, memory). `obs_history`: what a client sees (own decisions + the opponent's public
    events, `engine.events`); a client's own history already is that, so it defaults to `history`.
    `obs_version`: 1 (v1, the default and byte-identical) or 2 (same tensor layout, `global[23] = 2`;
    v2 content comes from a `LedgerBoardSource`, whose `history_entries` also filters `obs_history`)."""
    if obs_version not in (1, 2):
        raise ValueError(f"obs_version must be 1 or 2, got {obs_version}")
    hold = getattr(source, "history_entries", None)
    if hold is not None:  # v2: the seat's ledger filters every history window (own public flag)
        history = hold(history)
        if obs_history is not None:
            obs_history = hold(obs_history)
    cards, card_mask = board.cards(dec.selected)
    card_known, known_code = board.knowledge(source.memory)
    chain, chain_mask = board.chain_array()
    actions, action_mask = actions_array(board, dec, opts)
    history_arr, history_mask = history_array(history, board.me, source.turn)
    hist_long, hist_long_mask = history_array(history, board.me, source.turn, n=HISTORY_MAX, salient=True)
    obs_hist, obs_hist_mask = history_array(
        history if obs_history is None else obs_history, board.me, source.turn
    )
    return {
        "cards": cards, "card_mask": card_mask,
        "card_known": card_known, "known_code": known_code,
        "global": board.global_array(source, dec.msg.type, obs_version),
        "chain": chain, "chain_mask": chain_mask,
        "actions": actions, "action_mask": action_mask,
        "history": history_arr, "history_mask": history_mask,
        "hist_long": hist_long, "hist_long_mask": hist_long_mask,
        "obs_history": obs_hist, "obs_history_mask": obs_hist_mask,
    }  # fmt: skip


WAITING_MSG = 0  # global[21] of a waiting view: no message id is 0 (concession model v2, docs/plans/2026-11-19-concession-v2.md)


def build_waiting_obs(board: Board, history: Sequence[HistoryEntry], source) -> dict[str, np.ndarray]:
    """The encoder inputs of a seat with no pending decision (the other player is deciding): build_obs's cards, global,
    chain and history from this seat's board, nothing selected, message type WAITING_MSG, no options."""
    cards, card_mask = board.cards(())
    chain, chain_mask = board.chain_array()
    history_arr, history_mask = history_array(history, board.me, source.turn)
    return {"cards": cards, "card_mask": card_mask, "global": board.global_array(source, WAITING_MSG),
            "chain": chain, "chain_mask": chain_mask, "history": history_arr, "history_mask": history_mask}  # fmt: skip


def history_log(entries: Sequence[HistoryEntry]) -> np.ndarray:
    """All recorded entries in absolute form [n, 14]: cols 0-9 the stored row (col 1 = -1, col 8 in the
    actor's frame), 10 actor (absolute seat), 11 turn, 12 phase, 13 public (0/1). Shards store this log
    and rebuild windows from it (`bc_data.history_window`)."""
    out = np.zeros((len(entries), HLOG_COLS), np.int32)
    for i, e in enumerate(entries):
        out[i, :ACTION_COLS] = e.row
        out[i, 10] = e.actor
        out[i, 11] = e.turn
        out[i, 12] = e.phase
        out[i, 13] = int(e.public)
    return out
