"""EDOPro seat feed for the v2 visibility ledger (ADR 0013 v2 disposition, step 4).

The 45 EDOPro S2 starts replayed in the Python `Duel` have no recorded native two-seat
stream, so this module builds the ledger feed the pinned host would produce (the oracle
path):

* core frames -> `edopro.filter.filtered_message(seat)` -> `player_view_adapter
  .deliveries_from_frames("edopro", ...)`, in global message order;
* the host's refresh schedule (`filter.before_refreshes` -> packets -> message ->
  `filter.after_refreshes`), each packet encoded per viewer by `filter.refresh_packet`
  and folded through `seat_deliveries(..., public=viewer != player)`.

The host queries refresh rows after `OCG_DuelProcess` returned the whole buffer
(``generic_duel.cpp`` Process -> Analyze -> BeforeParsing -> Sending -> AfterParsing), i.e.
at the same frozen state the Python `Duel` is in when `advance()` returns; feeding a
buffer's messages after `advance()` is therefore faithful, not an approximation.

`payload_codes` is the independent G2 witness: every card code literally present in one
seat's copy, read with the canonical offsets (never from the ledger). `board_snapshot` /
`cut_details` / `start_witness` reproduce the CppEnv-side cut witness (`board_fp` of an S2
starts line, `mycard/start_board.py`) from a Python `Duel`.
"""

from __future__ import annotations

import dataclasses
import struct
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

from decklight.edopro import filter as F
from decklight.engine import constants as C
from decklight.engine import messages as M
from decklight.engine import obs as O
from decklight.engine import player_view_adapter as PVA
from decklight.engine import query as Q
from decklight.engine.duel import DuelConfig, Placement
from decklight.engine.messages import CardRef, ChainOption
from decklight.engine.player_view import VisibilityLedger
from decklight.engine.player_view_board import LedgerBoardSource

EDOPRO = PVA.EDOPRO
#: Refresh packets are host packets, not core frames: their fold indices live in their own space.
REFRESH_INDEX_BASE = 1_000_000


class FeedRefused(Exception):
    """The filter, the adapter or the ledger refused a delivery; the start is quarantined."""

    def __init__(self, reason: str, detail: str, *, seat: int | None = None, message_type: int | None = None):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail
        self.seat = seat
        self.message_type = message_type


# --- independent code readers (G2) -----------------------------------------------------------------


def _u32(raw: bytes, off: int) -> int:
    return struct.unpack_from("<I", raw, off)[0]


def _walk_codes(obj, out: set[int]) -> None:
    if isinstance(obj, CardRef):
        if obj.code:
            out.add(int(obj.code))
    elif isinstance(obj, ChainOption):
        _walk_codes(obj.card, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _walk_codes(item, out)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if f.name in ("raw", "type"):
                continue
            value = getattr(obj, f.name)
            if f.name == "code":  # MSG_SELECT_POSITION names the card being repositioned
                if isinstance(value, int) and value:
                    out.add(int(value))
                continue
            _walk_codes(value, out)


def _record_code(buf: bytes, pos: int) -> int:
    """QUERY_CODE of one get_infos record, scanned by (u16 size, u32 flag) pairs."""
    while pos + 6 <= len(buf):
        size, flag = struct.unpack_from("<HI", buf, pos)
        body = pos + 6
        pos += 2 + size
        if flag == C.QUERY_END:
            return 0
        if flag == C.QUERY_CODE:
            return struct.unpack_from("<I", buf, body)[0]
    return 0


def _location_codes(buf: bytes, out: set[int]) -> None:
    """Codes of one QueryLocation body (u32 length, then records or an empty i16 0)."""
    pos = 4
    while pos + 2 <= len(buf):
        (size,) = struct.unpack_from("<H", buf, pos)
        if size == 0:
            pos += 2
            continue
        code = _record_code(buf, pos)
        if code:
            out.add(int(code))
        pos += 2 + size


def payload_codes(raw: bytes) -> set[int]:
    """Card codes one seat's copy literally names (canonical offsets, no ledger)."""
    if not raw:
        return set()
    t, out = raw[0], set()
    if t in M.SELECT_TYPES:
        _walk_codes(M.parse_one(raw), out)
        return out
    if t == C.MSG_UPDATE_DATA:
        _location_codes(raw[3:], out)
    elif t == C.MSG_UPDATE_CARD:
        code = _record_code(raw, 4)
        if code:
            out.add(int(code))
    elif t in (C.MSG_MOVE, C.MSG_ATTACK, C.MSG_POS_CHANGE, C.MSG_SET, C.MSG_EQUIP,
               C.MSG_CHAINING, C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING):  # fmt: skip
        code = _u32(raw, 1)
        if code:
            out.add(code)
    elif t == C.MSG_DECK_TOP:
        code = _u32(raw, 6)
        if code:
            out.add(code)
    elif t == C.MSG_DRAW:
        count = _u32(raw, 2)
        for i in range(count):
            code = _u32(raw, 6 + 8 * i)
            if code:
                out.add(code)
    elif t in (C.MSG_CONFIRM_CARDS, C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP):
        count = _u32(raw, 2)
        for i in range(count):
            code = _u32(raw, 6 + 10 * i)
            if code:
                out.add(code)
    elif t in (C.MSG_SHUFFLE_HAND, C.MSG_SHUFFLE_EXTRA):
        count = _u32(raw, 2)
        for i in range(count):
            code = _u32(raw, 6 + 4 * i)
            if code:
                out.add(code)
    return out


def payload_slots(raw: bytes) -> set[tuple[int, int, int, int]]:
    """`(controller, location, sequence, code)` rows one message copy discloses an identity for."""
    if not raw:
        return set()
    t, out = raw[0], set()
    if t == C.MSG_MOVE and len(raw) >= 29:
        code = _u32(raw, 1)
        con, loc, seq, pos = raw[15], raw[16], _u32(raw, 17), _u32(raw, 21)
        public = (loc & C.LOCATION_OVERLAY or loc == C.LOCATION_GRAVE
                  or (loc in (C.LOCATION_REMOVED, C.LOCATION_EXTRA, C.LOCATION_MZONE, C.LOCATION_SZONE)
                      and pos & C.POS_FACEUP))  # fmt: skip
        if code and public and loc:
            out.add((con, loc, seq, code))
    elif t == C.MSG_CHAINING and len(raw) >= 29:
        code = _u32(raw, 1)
        if code:
            out.add((raw[5], raw[6], _u32(raw, 7), code))
    elif t in (C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING) and len(raw) >= 15:
        code, pos = _u32(raw, 1), _u32(raw, 11)
        if code and pos & C.POS_FACEUP:
            out.add((raw[5], raw[6], _u32(raw, 7), code))
    elif t == C.MSG_POS_CHANGE and len(raw) >= 10:
        code = _u32(raw, 1)
        if code and raw[9] & C.POS_FACEUP:
            out.add((raw[5], raw[6], raw[7], code))
    elif t == C.MSG_DECK_TOP and len(raw) >= 14:
        code = _u32(raw, 6)
        if code:
            out.add((raw[1], C.LOCATION_DECK, 0, code))
    elif t in (C.MSG_CONFIRM_CARDS, C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP):
        count = _u32(raw, 2)
        for i in range(count):
            code = _u32(raw, 6 + 10 * i)
            if code:
                out.add((raw[10 + 10 * i], raw[11 + 10 * i], _u32(raw, 12 + 10 * i), code))
    elif t == C.MSG_UPDATE_CARD:
        code = _record_code(raw, 4)
        if code:
            out.add((raw[1], raw[2], raw[3], code))
    elif t == C.MSG_UPDATE_DATA:
        pos = 4
        seq = 0
        while pos + 2 <= len(raw[3:]):
            body = raw[3:]
            (size,) = struct.unpack_from("<H", body, pos)
            if size == 0:
                pos += 2
                seq += 1
                continue
            code = _record_code(body, pos)
            if code:
                out.add((raw[1], raw[2], seq, code))
            pos += 2 + size
            seq += 1
    return out


def alias_closure(codes: set[int], cards: Mapping[int, object]) -> set[int]:
    """Close a known-code set over `CardData.alias` (the effect-code column's base-code form).

    `actions[3]`, `history[3]` and `obs_history[3]` hold ``desc >> 20``: the core's effect
    description names the print's base code, so an alt-art card the seat was legitimately told
    (``14558128``) also appears as its base code (``14558127``). That is the same card identity,
    not a new disclosure; anything still outside the closed set is a real G2 violation.
    """
    out = set(codes)
    for code in list(codes):
        card = cards.get(code)
        base = int(getattr(card, "alias", 0) or 0)
        if base:
            out.add(base)
    return out


# --- the feed --------------------------------------------------------------------------------------

class EdoproV2Feed:
    """One duel's EDOPro frames + host refresh packets, folded into one ledger for both seats."""

    def __init__(
        self,
        duel,
        ledger: VisibilityLedger | None = None,
        *,
        skip: Callable[[PVA.Delivery], bool] | None = None,
    ) -> None:
        self.duel = duel
        self.ledger = ledger if ledger is not None else VisibilityLedger()
        self.skip = skip
        self.frames = 0
        self.refresh_packets = 0
        self.seen: dict[int, set[int]] = {0: set(), 1: set()}
        self.applied: list[dict] = []  # (seat, index, type, frame|refresh) for the control's target
        self.refused: list[dict] = []
        self.quarantine: str | None = None
        self.deck_lists: dict[int, list[int]] = {}

    def begin(self, *, deck_lists: Mapping[int, Sequence[int]] | None = None,
              deck_counts: Mapping[int, int] | None = None,
              extra_counts: Mapping[int, int] | None = None) -> None:  # fmt: skip
        if deck_lists is not None:
            self.deck_lists = {seat: list(codes) for seat, codes in deck_lists.items()}
        self.ledger.begin_duel(
            deck_lists=deck_lists, deck_counts=deck_counts, extra_counts=extra_counts
        )

    # -- surface ---------------------------------------------------------------------------------

    def feed_frame(self, raw: bytes) -> None:
        """Fold one canonical core frame: before-refreshes, the frame's seat copies, after-refreshes."""
        try:
            for ref in F.before_refreshes(raw):
                self._refresh(ref)
            for delivery in PVA.deliveries_from_frames(EDOPRO, [(self.frames, raw)]):
                self._offer(delivery, refresh=False)
            self.frames += 1
            for ref in F.after_refreshes(raw):
                self._refresh(ref)
        except PVA.AdapterRefused as e:
            self._refuse(f"adapter_{e.reason}", e.detail, None, raw[0] if raw else None)
        except FeedRefused:
            raise

    def input_codes(self, seat: int) -> set[int]:
        """Every code this seat's filtered copies named so far (G2's delivered set)."""
        return self.seen[seat]

    def size(self) -> dict:
        return {"frames": self.frames, "refresh_packets": self.refresh_packets,
                "deliveries": len(self.applied)}  # fmt: skip

    # -- internals -------------------------------------------------------------------------------

    def _refresh(self, ref: tuple) -> None:
        for viewer in (0, 1):
            packet = F.refresh_packet(self.duel, ref, viewer)
            if packet is None:
                continue
            stream = PVA.SeatStream(
                EDOPRO, viewer, [packet],
                source=f"edopro/filter.py:refresh_packet({ref[0]})", native_capture=True,
            )  # fmt: skip
            public = viewer != ref[1]
            for delivery in PVA.seat_deliveries(
                stream, start_index=REFRESH_INDEX_BASE + self.refresh_packets, public=public
            ):
                self._offer(delivery, refresh=True)
            self.refresh_packets += 1

    def _offer(self, delivery: PVA.Delivery, *, refresh: bool) -> None:
        self.seen[delivery.seat] |= payload_codes(delivery.raw)
        if self.skip is not None and self.skip(delivery):
            return
        try:
            self.ledger.apply(delivery)
        except PVA.AdapterRefused as e:  # seat-level refusals (DECK confirm, cost return, unsupported)
            self._refuse(f"adapter_{e.reason}", e.detail, delivery.seat, delivery.raw[0])
            return
        except Exception as e:  # a ledger refusal is reported, never silent
            reason = getattr(e, "reason", type(e).__name__)
            self.refused.append({"reason": reason, "detail": str(e)[:240], "seat": delivery.seat,
                                 "message_type": int(delivery.raw[0]), "refresh": refresh})  # fmt: skip
            if self.quarantine is None:
                self.quarantine = reason
            raise FeedRefused(reason, str(e), seat=delivery.seat, message_type=int(delivery.raw[0])) from e
        self.applied.append({"seat": delivery.seat, "index": delivery.index,
                             "type": int(delivery.raw[0]), "refresh": refresh,
                             "slots": sorted(payload_slots(delivery.raw))})  # fmt: skip

    def _refuse(self, reason: str, detail: str, seat: int | None, message_type: int | None) -> None:
        self.refused.append({"reason": reason, "detail": detail[:240], "seat": seat,
                             "message_type": message_type, "refresh": False})  # fmt: skip
        if self.quarantine is None:
            self.quarantine = reason
        raise FeedRefused(reason, detail, seat=seat, message_type=message_type)


# --- observations ----------------------------------------------------------------------------------


class CachedBase:
    """One decision's base queries, shared by the v1 and v2 boards (identical rows, no re-query)."""

    def __init__(self, base) -> None:
        self.base = base
        self._q: dict[tuple[int, int], list] = {}
        self._field = None

    def query_location(self, player: int, location: int, flags=None):
        key = (player, location)
        if key not in self._q:
            self._q[key] = (self.base.query_location(player, location, flags) if flags is not None
                            else self.base.query_location(player, location))  # fmt: skip
        return self._q[key]

    def field_state(self):
        if self._field is None:
            self._field = self.base.field_state()
        return self._field

    turn = property(lambda self: self.base.turn)
    phase = property(lambda self: self.base.phase)
    first_player = property(lambda self: self.base.first_player)
    turn_player = property(lambda self: self.base.turn_player)
    memory = property(lambda self: self.base.memory)

    def _hand_rows(self, p: int) -> int:
        return 1 + max(
            (c.sequence for (con, loc), rows in self._q.items() if con == p and loc == C.LOCATION_HAND
             for c in rows if c is not None),
            default=-1,
        )


def build_pair(base: CachedBase, ledger: VisibilityLedger, me: int, dec, opts, history, obs_history):
    """(board1, obs1, board2, obs2) for one decision: v1 over the base, v2 over the ledger."""
    board1 = O.Board(base, me)
    obs1 = O.build_obs(board1, dec, opts, history, base, obs_history, obs_version=1)
    src2 = LedgerBoardSource(base, ledger, me)
    board2 = O.Board(src2, me)
    obs2 = O.build_obs(board2, dec, opts, src2.history_entries(history), src2, obs_history, obs_version=2)
    return board1, obs1, board2, obs2


def leak_source(base: CachedBase, ledger: VisibilityLedger, me: int) -> LedgerBoardSource:
    """Negative control: the owner's copy leaks onto the opponent's hand rows."""

    class _Leak(LedgerBoardSource):
        def query_location(self, player: int, location: int, flags=None):
            if player == self.me or location != C.LOCATION_HAND:
                return super().query_location(player, location, flags)
            return list(self.base.query_location(player, location))

        def visible(self, controller: int, location: int, sequence: int, overlay_index: int = 0) -> bool:
            if controller != self.me and location == C.LOCATION_HAND:
                return True
            return super().visible(controller, location, sequence, overlay_index)

    return _Leak(base, ledger, me)


# --- Python-Duel board witness (the CppEnv `board_fp` of an S2 starts line) -------------------------


def position_class(loc: int, pos: int) -> int | str:
    """Battle position in both engines' terms (`mycard/start_board.py`)."""
    pos = int(pos)
    if loc == C.LOCATION_SZONE:
        return "up" if pos & C.POS_FACEUP else "down"
    for bit in (C.POS_FACEUP_ATTACK, C.POS_FACEDOWN_DEFENSE, C.POS_FACEUP_DEFENSE, C.POS_FACEDOWN_ATTACK):
        if pos & bit:
            return int(bit)
    return pos


def board_snapshot(duel) -> dict:
    """Our engine's board in `board_core`'s shape, team-keyed (Python `Duel` version)."""
    out = {}
    for p in (0, 1):
        rows = {loc: [c for c in duel.query_location(p, loc) if c is not None] for loc in Q.QUERY_LOCATIONS}

        def zipped(loc, table=rows):
            return [(c.sequence, c.code, c.position) for c in table[loc]]

        out[p] = {
            "mzone": {s: (code, position_class(C.LOCATION_MZONE, pos))
                      for s, code, pos in zipped(C.LOCATION_MZONE)},
            "szone": {s: (code, position_class(C.LOCATION_SZONE, pos))
                      for s, code, pos in zipped(C.LOCATION_SZONE)},
            "gy": Counter(code for _, code, _ in zipped(C.LOCATION_GRAVE)),
            "rem": Counter(code for _, code, _ in zipped(C.LOCATION_REMOVED)),
            "hand": Counter(code for _, code, _ in zipped(C.LOCATION_HAND)),
            "deck": len(zipped(C.LOCATION_DECK)),
        }  # fmt: skip
    return out


def cut_details(duel) -> dict:
    """Each team's own rows at the cut (LP, monster stats, materials, grave order)."""
    lps = Q.lps(duel.query_field())
    cut = {}
    for seat in (0, 1):
        board = O.Board(O.DuelSource(duel), seat)
        cards, mask = board.cards()
        rows = [row for row in cards[mask.astype(bool)] if row[3] == 0]
        materials: dict[int, list[int]] = {}
        for row in rows:
            if row[1] == O.LOC_ID[C.LOCATION_OVERLAY]:
                materials.setdefault(int(row[2]) - 1, []).append(int(row[0]))
        grave = sorted((int(row[2]), int(row[0])) for row in rows if row[1] == O.LOC_ID[C.LOCATION_GRAVE])
        cut[seat] = {
            "lp": int(lps[seat]),
            "monster_stats": {int(row[2]) - 1: (int(row[14]), int(row[15]))
                              for row in rows if row[1] == O.LOC_ID[C.LOCATION_MZONE]},
            "materials": {seq: tuple(codes) for seq, codes in materials.items()},
            "grave_order": tuple(code for _, code in grave),
        }  # fmt: skip
    return cut


def start_witness(duel) -> str:
    """The starts line's `board_fp` for this position (`mycard/start_board.board_fingerprint`)."""
    from decklight.mycard.start_board import board_fingerprint

    return board_fingerprint(board_snapshot(duel), cut_details(duel))


def config_from_start(line: Mapping) -> DuelConfig:
    """`DuelConfig` of a v4 S2 starts line (mains already in final order: `shuffle=False`)."""
    return DuelConfig(
        SimpleNamespace(main=list(line["main0"]), extra=list(line["extra0"])),
        SimpleNamespace(main=list(line["main1"]), extra=list(line["extra1"])),
        seed=int(line["seed"]), hand=int(line["hand"]), draw=int(line["draw"]), lp=int(line["lp"]),
        setup=tuple(Placement(*p) for p in line.get("setup", [])), shuffle=False,
    )
