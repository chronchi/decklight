"""Seat-stream adapters for the player-view v2 visibility ledger (ADR 0013 §4.3.1).

One typed boundary for both backends: a `Delivery` is one canonical (EDOPro-layout) message
copy **already filtered for exactly one seat**, plus the native disclosure class. The ledger
(`player_view.py`) is backend-independent; this module is the only place that knows how each
backend produces the two seat streams.

What is proven and what is not
------------------------------
* Canonical layout: the EDOPro writer layout (`third_party/ygopro-core`), which MyCard reaches
  through `legacy.translate` and its recording server (`sd-server.cpp` / `single_duel.cpp`).
* Delivery/filter: `decklight.edopro.filter.filtered_message` is the existing, source-ported
  native filter. It is used only to produce each seat's copy; grants never come from it.
* **No runnable native seat capture exists** for either backend in this checkpoint. The
  fixture messages are the paired writer bytes (`tests/fixtures/backend/mycard/*.json` and
  `.bin`) and hand-derived canonical copies; `NATIVE_CAPTURE` says so explicitly. A capture
  is the next proof (see `GAPS`).
* `deliveries_from_frames` is diagnostic: it filters a core frame per seat before yielding a
  `Delivery`, so the ledger never sees the unfiltered buffer. It also redacts/refuses the
  known A-B3 filter over-grant and refuses swap/set-shuffle/refresh frames before any grant.
  `RAW_ADAPTER_RESTRICTIONS` is the exact list; `V2_ELIGIBLE` is False.

Backend divergences are declared, not hidden:
* MyCard `CONFIRM_CARDS` on the EXTRA deck reaches both seats; EDOPro sends the confirming
  seat only (`sd-server.cpp:1024-1042` vs `generic_duel.cpp:985-1005`). MyCard's copy is
  therefore marked public, EDOPro's is not.
* A set on-field card under `EFFECT_PUBLIC` is visible in EDOPro's public refresh and hidden by
  MyCard's position gate (`core_utils.cpp:225-233` vs `netserver.h:37-45`). The public flag on
  the refresh delivery is where that native difference enters; the ledger never runs the live
  `QUERY_IS_PUBLIC` predicate.
* MyCard's `POS_REVEAL` is not a shared source (review B11); the ledger refuses the bit.
* `SWAP_GRAVE_DECK` and `SHUFFLE_SET_CARD` are visibility-affecting classes this contract does
  not bind; the ledger fails closed on them.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass

from decklight.edopro import filter as F
from decklight.engine import constants as C
from decklight.engine.player_view import NEUTRAL_TYPES, Delivery

MYCARD = "mycard"
EDOPRO = "edopro"

# This checkpoint is a diagnostic/source boundary, not a v2-eligible training path. The
# `deliveries_from_frames` helper starts from core frames and the pinned native filter; a v2
# sample needs an actual complete per-seat capture, which does not exist yet (NATIVE_CAPTURE).
ADAPTER_MODE = "diagnostic"
V2_ELIGIBLE = False


class AdapterRefused(Exception):
    """The adapter cannot produce a complete per-seat delivery for this frame."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


# --- evidence table --------------------------------------------------------------------------

# status: "native" = the class is sent by both native servers in the canonical shape;
#         "declared-divergence" = the two servers/materialisations differ in a named way;
#         "reference-unavailable" = source/writer bytes only, no runnable native seat capture;
#         "unsupported" = the ledger refuses it.
MAPPING: dict[str, dict[str, dict[str, str]]] = {
    "START": {
        MYCARD: {"status": "native", "source": "sd-server.cpp Analyze; play/stream.py:_start"},
        EDOPRO: {"status": "native", "source": "edopro/protocol.py:build_start"},
    },
    "NEW_TURN": {
        MYCARD: {"status": "native", "source": "sd-server.cpp default; processor.cpp NEW_TURN"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "NEW_PHASE": {
        MYCARD: {"status": "native", "source": "sd-server.cpp default; processor.cpp NEW_PHASE"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "MOVE": {
        MYCARD: {
            "status": "declared-divergence",
            "source": "sd-server.cpp:1206-1233; ShouldHideFacedownCode netserver.h:37-45",
        },
        EDOPRO: {
            "status": "declared-divergence",
            "source": "generic_duel.cpp:1023-1041; filter.py:132-138 deletes the "
            "hand->Deck cost/material over-grant",
        },
    },
    "DRAW": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1507-1529; legacy.py:_draw_pos"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp:1070-1094"},
    },
    "CONFIRM_CARDS": {
        MYCARD: {
            "status": "declared-divergence",
            "source": "sd-server.cpp:1024-1042: only the DECK is confirming-seat only",
        },
        EDOPRO: {
            "status": "declared-divergence",
            "source": "generic_duel.cpp:985-1005: DECK and EXTRA are confirming-seat only",
        },
    },
    "CONFIRM_DECKTOP": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:998-1024"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "CONFIRM_EXTRATOP": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1124-1134"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "DECK_TOP": {
        MYCARD: {
            "status": "declared-divergence",
            "source": "sd-server.cpp:998-1024; legacy.py:_code_pos (legacy bit = face-up defence)",
        },
        EDOPRO: {"status": "native", "source": "field.cpp:996-1005; card.cpp:1592-1606"},
    },
    "POS_CHANGE": {
        MYCARD: {"status": "native", "source": "sd-server.cpp default; operations.cpp:5308-5315"},
        EDOPRO: {"status": "native", "source": "operations.cpp:5308-5315"},
    },
    "SET": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1252-1263: code 0 both"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp:1042-1048: code 0 both"},
    },
    "SUMMONING": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1294-1304"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "SPSUMMONING": {
        MYCARD: {
            "status": "declared-divergence",
            "source": "sd-server.cpp:1319-1341 owner keeps a face-down code; "
            "legacy.py:translate zeroes it for every seat (under-grant)",
        },
        EDOPRO: {"status": "native", "source": "generic_duel.cpp:1049-1068"},
    },
    "FLIPSUMMONING": {
        MYCARD: {"status": "native", "source": "sd-server.cpp default SEND"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "SHUFFLE_HAND": {
        MYCARD: {
            "status": "reference-unavailable",
            "source": "sd-server.cpp:1054-1090; writer field.cpp:970-987",
        },
        EDOPRO: {
            "status": "reference-unavailable",
            "source": "generic_duel.cpp:1006-1030; writer field.cpp:970-987",
        },
    },
    "SHUFFLE_EXTRA": {
        MYCARD: {
            "status": "reference-unavailable",
            "source": "sd-server.cpp:1054-1090; writer field.cpp:970-987",
        },
        EDOPRO: {
            "status": "reference-unavailable",
            "source": "generic_duel.cpp:1006-1030; writer field.cpp:970-987",
        },
    },
    "SHUFFLE_DECK": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1043-1053"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp:1133-1138"},
    },
    "REVERSE_DECK": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1090-1123"},
        EDOPRO: {"status": "native", "source": "processor.cpp:5069-5071"},
    },
    "SWAP_GRAVE_DECK": {
        MYCARD: {"status": "declared-divergence", "source": "field.cpp:1105-1107: player u8 only"},
        EDOPRO: {
            "status": "unsupported",
            "source": "field.cpp:1051-1070: player, extra count, mask; ledger refuses",
        },
    },
    "CHAINING": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1382-1475"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp default SEND"},
    },
    "CHAIN_SOLVED": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1382-1475"},
        EDOPRO: {"status": "native", "source": "processor.cpp:4279-4281"},
    },
    "CHAIN_NEGATED": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1382-1475"},
        EDOPRO: {"status": "native", "source": "operations.cpp:36-43"},
    },
    "CHAIN_DISABLED": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1382-1475"},
        EDOPRO: {"status": "native", "source": "processor.cpp:4176-4184"},
    },
    "CHAIN_END": {
        MYCARD: {"status": "native", "source": "sd-server.cpp:1382-1475"},
        EDOPRO: {"status": "native", "source": "processor.cpp:4339"},
    },
    "UPDATE_DATA": {
        MYCARD: {
            "status": "declared-divergence",
            "source": "sd-server.cpp:2032-2070: owner full; opponent position-zeroed",
        },
        EDOPRO: {
            "status": "declared-divergence",
            "source": "core_utils.cpp:225-233: GeneratePublicBuffer keeps is_public/POS_FACEUP",
        },
    },
    "UPDATE_CARD": {
        MYCARD: {"status": "declared-divergence", "source": "sd-server.cpp:2119-2160,2252-2296"},
        EDOPRO: {
            "status": "declared-divergence",
            "source": "generic_duel.cpp:1408-1418; core_utils.cpp:225-233",
        },
    },
    "SHUFFLE_SET_CARD": {
        MYCARD: {"status": "unsupported", "source": "libduel.cpp:1612-1633"},
        EDOPRO: {"status": "unsupported", "source": "libduel.cpp:1423-1444"},
    },
    "SWAP": {
        MYCARD: {"status": "native", "source": "single_duel.cpp:1264-1273 @0bce48f4 (both seats); field.cpp:405,464-468"},
        EDOPRO: {"status": "native", "source": "generic_duel.cpp:1223-1231 (both seats); field.cpp:405,464-468"},
    },
}

FRAME_TYPES: dict[int, str] = {
    getattr(C, f"MSG_{name}"): name for name in MAPPING if hasattr(C, f"MSG_{name}")
}
REFUSED_FRAME_REASONS: dict[int, str] = {
    C.MSG_SWAP_GRAVE_DECK: "no_complete_per_seat_rows",
    C.MSG_SHUFFLE_SET_CARD: "no_overlay_row_binding",
    C.MSG_UPDATE_DATA: "refresh_is_a_host_packet",
    C.MSG_UPDATE_CARD: "refresh_is_a_host_packet",
}
REFUSED_SEAT_REASONS: dict[int, str] = {
    C.MSG_SWAP_GRAVE_DECK: "no_complete_per_seat_rows",
    C.MSG_SHUFFLE_SET_CARD: "no_overlay_row_binding",
}
UNSENT_FOR_BACKEND: dict[str, frozenset[int]] = {
    MYCARD: frozenset({C.MSG_CARD_SELECTED}),  # MyCard never sends MSG_CARD_SELECTED
    EDOPRO: frozenset(),
}

RAW_ADAPTER_RESTRICTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "a-b3-cost-material-return",
        "class": "MOVE HAND->DECK/EXTRA with REASON_COST|REASON_MATERIAL",
        "restriction": "The pinned filter returns the raw code to the opponent (A-B3). The "
        "adapter zeroes it for every seat except the destination controller, or "
        "refuses the frame when redact_over_grants=False. It never creates a "
        "grant for the opponent.",
    },
    {
        "id": "confirm-deck-owner-over-grant",
        "class": "CONFIRM_CARDS on DECK delivered to a non-viewer",
        "restriction": "The pinned filter's owner clause over-grants a DECK confirm to the owner "
        "(review A B3/m-3); both native servers send the confirming seat only. "
        "deliveries_from_frames drops that copy (or refuses when "
        "redact_over_grants=False); seat_deliveries refuses such a recorded "
        "stream.",
    },
    {
        "id": "refresh-not-a-frame",
        "class": "UPDATE_DATA/UPDATE_CARD",
        "restriction": "Host-side packets, not core frames. Use seat_deliveries with an "
        "explicit public flag; deliveries_from_frames refuses them.",
    },
    {
        "id": "no-swap-or-set-shuffle",
        "class": "SWAP_GRAVE_DECK, SHUFFLE_SET_CARD",
        "restriction": "No complete per-seat row provenance (MyCard's SWAP_GRAVE_DECK is two "
        "bytes; overlay/set shuffles carry no overlay index). Refused before any "
        "delivery.",
    },
    {
        "id": "mycard-unsent-card-selected",
        "class": "MSG_CARD_SELECTED",
        "restriction": "MyCard never sends it (sd-server.cpp:1476-1481). Refused for the "
        "MyCard arm instead of inventing a delivery.",
    },
    {
        "id": "canonical-only",
        "class": "all",
        "restriction": "MyCard old layouts must go through legacy.translate first. Short old "
        "forms (MOVE 17B, CHAINING 17B, CONFIRM_CARDS u8 count, ...) are refused "
        "before the ledger; raw authoritative bytes are never policy-facing.",
    },
    {
        "id": "diagnostic-only",
        "class": "all",
        "restriction": "ADAPTER_MODE='diagnostic' and V2_ELIGIBLE=False until a native "
        "two-seat capture exists; both NATIVE_CAPTURE entries are absent.",
    },
)

NATIVE_CAPTURE: dict[str, dict[str, str]] = {
    MYCARD: {
        "status": "absent",
        "detail": "No runnable native MyCard seat-filtered capture of these classes exists in "
        "this checkpoint. The paired writer bytes under tests/fixtures/backend/mycard/ "
        "are single messages, not a recorded two-seat stream.",
        "proof_needed": "record and pin a MyCard duel stream after sd-server Analyze/filter, per "
        "seat, with the source rev and bundle; compare both seats to the ledger.",
    },
    EDOPRO: {
        "status": "absent",
        "detail": "No runnable native EDOPro seat-filtered capture exists here; the existing "
        "mount/replay bytes are not a paired seat stream.",
        "proof_needed": "record and pin a GenericDuel two-seat stream (Sending/BeforeParsing/"
        "AfterParsing) with the edopro checkout rev; compare both seats.",
    },
}

GAPS: tuple[dict[str, str], ...] = (
    {
        "id": "mycard-face-down-sp-spsummon-owner",
        "class": "SPSUMMONING face-down, owner seat",
        "gap": "legacy.translate zeroes the code for every seat (legacy.py:368-372), while the "
        "native server keeps it for the controller. The ledger cannot grant an identity "
        "the MyCard arm never receives.",
        "proof_needed": "a native MyCard face-down SPSUMMONING capture with the owner's code, or "
        "fixing the translate step outside this slice.",
    },
    {
        "id": "edopro-effect-public-set",
        "class": "UPDATE_DATA/CARD, face-down on-field, EFFECT_PUBLIC",
        "gap": "EDOPro's public refresh materialises the code; MyCard's position gate hides it. "
        "Only the EDOPro public-refresh delivery carries this class here; no paired native "
        "capture proves the rate or the exact row.",
        "proof_needed": "paired P4-style fixtures on both cores with the pinned scripts and a "
        "recorded refresh packet per seat.",
    },
    {
        "id": "mycard-confirm-extra-both",
        "class": "CONFIRM_CARDS EXTRA",
        "gap": "MyCard sends both seats, EDOPro only the confirming seat. The adapter models "
        "both; no native capture confirms the deployed MyCard recorder path.",
        "proof_needed": "synthetic confirm with a recorder on the deployed MyCard server, plus "
        "the EDOPro arm, both seats.",
    },
    {
        "id": "hand-draw-sequence",
        "class": "DRAW without a known hand length",
        "gap": "MSG_DRAW names no sequence; the ledger uses the tracked hand length and records "
        "row_unbound rather than inferring a row when the prefix starts mid-hand.",
        "proof_needed": "a stream that starts after the deal, with the hand count re-established "
        "from a public/private refresh; then the row can bind.",
    },
    {
        "id": "summon-set-source-hand",
        "class": "SUMMONING/SET source hand slot",
        "gap": "MSG_SUMMONING and MSG_SET name only the destination. If the core does not emit a "
        "preceding MOVE, the source hand slot grant is not retired by this message alone.",
        "proof_needed": "a native capture (or writer guarantee) of a hand summon/set without a "
        "preceding MOVE, or a source-slot field on the message.",
    },
    {
        "id": "overlay-and-swap",
        "class": "OVERLAY slots, SWAP_GRAVE_DECK, SHUFFLE_SET_CARD",
        "gap": "No explicit overlay index is on these messages; the ledger refuses them.",
        "proof_needed": "a writer/row contract that carries the overlay index and a paired "
        "control; do not guess overlay_index=0.",
    },
)


def _assert_canonical(raw: bytes) -> None:
    """Refuse old/short MyCard layouts before they can reach the ledger."""
    if not raw:
        raise AdapterRefused("empty_frame", "empty packet")
    t = raw[0]
    if t == C.MSG_MOVE and len(raw) < 29:
        raise AdapterRefused(
            "not_canonical_layout", f"MOVE {len(raw)}B; MyCard old form needs legacy.translate (29B)"
        )
    if t == C.MSG_DRAW and len(raw) >= 6:
        count = int.from_bytes(raw[2:6], "little")
        if len(raw) < 6 + 8 * count:
            raise AdapterRefused("not_canonical_layout", "DRAW old/short row layout")
    if t in (C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP, C.MSG_CONFIRM_CARDS) and len(raw) >= 6:
        count = int.from_bytes(raw[2:6], "little")
        if len(raw) < 6 + 10 * count:
            raise AdapterRefused("not_canonical_layout", "CONFIRM old/short row layout")
    if t in (C.MSG_SHUFFLE_HAND, C.MSG_SHUFFLE_EXTRA) and len(raw) >= 6:
        count = int.from_bytes(raw[2:6], "little")
        if len(raw) < 6 + 4 * count:
            raise AdapterRefused("not_canonical_layout", "SHUFFLE old/short count layout")
    if t == C.MSG_DECK_TOP and len(raw) < 14:
        raise AdapterRefused("not_canonical_layout", "DECK_TOP old 7B form")
    if t == C.MSG_CHAINING and len(raw) < 33:
        raise AdapterRefused(
            "not_canonical_layout", f"CHAINING {len(raw)}B; MyCard old form needs legacy.translate (33B)"
        )
    if t in (C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING, C.MSG_SET) and len(raw) < 15:
        raise AdapterRefused("not_canonical_layout", "old code+packed-location form")
    if t == C.MSG_POS_CHANGE and len(raw) < 10:
        raise AdapterRefused("not_canonical_layout", "POS_CHANGE short form")
    if t == C.MSG_START and len(raw) < 18:
        raise AdapterRefused("not_canonical_layout", "START short form")


def _cost_return_move(raw: bytes) -> int | None:
    """Destination controller for a HAND->DECK/EXTRA cost/material MOVE, else None."""
    if not raw or raw[0] != C.MSG_MOVE or len(raw) < 29:
        return None
    from_loc = raw[6]
    to_con, to_loc = raw[15], raw[16]
    reason = int.from_bytes(raw[25:29], "little")
    if (
        from_loc == C.LOCATION_HAND
        and to_loc in (C.LOCATION_DECK, C.LOCATION_EXTRA)
        and reason & (C.REASON_COST | C.REASON_MATERIAL)
    ):
        return to_con
    return None


def _zero_code(raw: bytes) -> bytes:
    out = bytearray(raw)
    struct.pack_into("<I", out, 1, 0)
    return bytes(out)


def public_disclosure(raw: bytes, backend: str = "canonical") -> bool:
    """The native both-seat disclosure class for one canonical message.

    This is a class statement (e.g. a face-up summon is public), not a grant: the ledger still
    requires the code to be present in the seat's copy. For a refresh packet the caller must pass
    the host's public/private flag (`seat_deliveries(..., public=...)`) because one packet has
    many rows.
    """
    if not raw:
        return False
    t = raw[0]

    def loc(off: int) -> tuple[int, int, int, int]:
        return (
            raw[off],
            raw[off + 1],
            int.from_bytes(raw[off + 2 : off + 6], "little"),
            int.from_bytes(raw[off + 6 : off + 10], "little"),
        )

    def faceup(pos: int) -> bool:
        return bool(pos & C.POS_FACEUP) and not (pos & 0x80)

    try:
        if t == C.MSG_MOVE and len(raw) >= 29:
            _fc, _fl, _fs, _fp = loc(5)
            _tc, tl, _ts, tp = loc(15)
            if tl & C.LOCATION_OVERLAY or tl == C.LOCATION_GRAVE:
                return True
            if tl in (C.LOCATION_REMOVED, C.LOCATION_EXTRA, C.LOCATION_MZONE, C.LOCATION_SZONE):
                return faceup(tp)
            return False
        if t == C.MSG_DRAW and len(raw) >= 6:
            count = int.from_bytes(raw[2:6], "little")
            if count == 0 or len(raw) < 6 + 8 * count:
                return False
            return all(faceup(int.from_bytes(raw[10 + 8 * i : 14 + 8 * i], "little")) for i in range(count))
        if t == C.MSG_CONFIRM_CARDS and len(raw) >= 16:
            count = int.from_bytes(raw[2:6], "little")
            if count == 0 or len(raw) < 6 + 10 * count:
                return False
            locs = {raw[6 + 10 * i + 5] for i in range(count)}
            if len(locs) != 1:
                return False  # a mixed confirm list has no single native disclosure class
            loc_byte = locs.pop()
            if loc_byte == C.LOCATION_DECK:
                return False
            if loc_byte == C.LOCATION_EXTRA:
                return backend == MYCARD
            return True
        if t in (C.MSG_CONFIRM_DECKTOP, C.MSG_CONFIRM_EXTRATOP, C.MSG_DECK_TOP, C.MSG_CHAINING):
            return True
        if t == C.MSG_POS_CHANGE and len(raw) >= 10:
            return faceup(raw[9])
        if t in (C.MSG_SUMMONING, C.MSG_SPSUMMONING, C.MSG_FLIPSUMMONING) and len(raw) >= 15:
            return faceup(int.from_bytes(raw[11:15], "little"))
    except (IndexError, ValueError):
        return False
    return False


@dataclass(frozen=True)
class SeatStream:
    """A recorded seat stream: canonical messages already filtered for `seat`."""

    backend: str
    seat: int
    packets: Sequence[bytes]
    source: str = ""
    native_capture: bool = False


def seat_deliveries(
    stream: SeatStream,
    *,
    start_index: int = 0,
    public: bool | None = None,
    redact_over_grants: bool = True,
) -> Iterator[Delivery]:
    """Wrap a recorded per-seat stream. No filter is applied: the packets are already the seat's.

    `public` overrides the per-message class (use it for refresh packets, whose public/private
    split is a property of the host's packet, not the message type). Old MyCard layouts are
    refused; a HAND->DECK/EXTRA cost/material copy for a non-controller is redacted (A-B3).
    """
    if stream.seat not in (0, 1):
        raise ValueError(f"seat must be 0 or 1, got {stream.seat}")
    if stream.backend not in (MYCARD, EDOPRO):
        raise ValueError(f"unknown backend {stream.backend!r}")
    for i, raw in enumerate(stream.packets):
        raw = bytes(raw)
        _assert_canonical(raw)
        t = raw[0]
        if t in REFUSED_SEAT_REASONS:
            raise AdapterRefused(
                REFUSED_SEAT_REASONS[t],
                f"type {t:#x} has no complete per-seat row provenance in this adapter",
            )
        if t in UNSENT_FOR_BACKEND[stream.backend]:
            raise AdapterRefused("unsent_for_backend", f"type {t:#x} is never sent by {stream.backend}")
        if t not in FRAME_TYPES and t not in NEUTRAL_TYPES:
            raise AdapterRefused("unmapped_frame", f"type {t:#x} is neither mapped nor visibility-neutral")
        if t == C.MSG_CONFIRM_CARDS and _confirm_first_loc(raw) == C.LOCATION_DECK and stream.seat != raw[1]:
            raise AdapterRefused(
                "confirm_deck_non_viewer",
                "a recorded DECK confirm was delivered to a non-viewer; the native servers send "
                "the confirming seat only",
            )
        cost_to = _cost_return_move(raw)
        redactions: tuple[str, ...] = ()
        if cost_to is not None and stream.seat != cost_to:
            if not redact_over_grants:
                raise AdapterRefused(
                    "a-b3-cost-material-return",
                    f"seat {stream.seat} copy of a HAND->DECK/EXTRA cost return carries the "
                    "filter's over-granted code",
                )
            raw = _zero_code(raw)
            redactions = ("a-b3-cost-material-return",)
        yield Delivery(
            backend=stream.backend,
            seat=stream.seat,
            index=start_index + i,
            raw=raw,
            public=public_disclosure(raw, stream.backend) if public is None else bool(public),
            origin=stream.source,
            redactions=redactions,
        )


def _confirm_first_loc(raw: bytes) -> int | None:
    if raw[0] != C.MSG_CONFIRM_CARDS or len(raw) < 16:
        return None
    return raw[11]


def deliveries_from_frames(
    backend: str,
    frames: Iterable[tuple[int, bytes]],
    *,
    mycard_extra_confirm_both: bool = True,
    redact_over_grants: bool = True,
) -> Iterator[Delivery]:
    """Produce both seats' filtered copies of canonical core frames (diagnostic path).

    `frames` is `(core message index, canonical raw message)`. MyCard frames must already be
    through `legacy.translate` (the same point `mycard/stream_replay.py:145-153` uses); short old
    layouts are refused. Refresh packets are host-side packets, not core frames; add them with
    `seat_deliveries`.

    Restrictions (see `RAW_ADAPTER_RESTRICTIONS`): the A-B3 hand->Deck cost/material over-grant
    is redacted for every seat except the destination controller (or the frame is refused when
    `redact_over_grants=False`); swap/set-shuffle/refresh frames are refused before any delivery;
    MyCard's never-sent MSG_CARD_SELECTED is refused. This path is diagnostic, not v2-eligible.
    """
    if backend not in (MYCARD, EDOPRO):
        raise ValueError(f"unknown backend {backend!r}")
    for index, raw in frames:
        if not raw:
            continue
        raw = bytes(raw)
        _assert_canonical(raw)
        t = raw[0]
        if t in REFUSED_FRAME_REASONS:
            raise AdapterRefused(
                REFUSED_FRAME_REASONS[t],
                f"type {t:#x} has no complete per-seat row provenance in this adapter",
            )
        if t in UNSENT_FOR_BACKEND[backend]:
            raise AdapterRefused("unsent_for_backend", f"type {t:#x} is never sent by {backend}")
        if t not in FRAME_TYPES and t not in NEUTRAL_TYPES:
            raise AdapterRefused("unmapped_frame", f"type {t:#x} is neither mapped nor visibility-neutral")
        public = public_disclosure(raw, backend)
        cost_to = _cost_return_move(raw)
        delivered: set[int] = set()
        for seat in (0, 1):
            if (
                raw[0] == C.MSG_CONFIRM_CARDS
                and _confirm_first_loc(raw) == C.LOCATION_DECK
                and raw[1] != seat
            ):
                # the filter's owner clause over-grants a DECK confirm to the owner; native
                # servers send the confirming seat only (A-B3/m-3).
                if not redact_over_grants:
                    raise AdapterRefused(
                        "confirm-deck-owner-over-grant",
                        f"seat {seat} copy of a DECK confirm is not a native delivery",
                    )
                continue
            if backend == EDOPRO and raw[0] == C.MSG_CONFIRM_CARDS and public is False and raw[1] != seat:
                # EDOPro sends an EXTRA confirm to the confirming seat only.
                continue
            payload = F.filtered_message(raw, seat)
            if payload is None:
                continue
            redactions: tuple[str, ...] = ()
            if cost_to is not None and seat != cost_to:
                if not redact_over_grants:
                    raise AdapterRefused(
                        "a-b3-cost-material-return",
                        f"seat {seat} copy of a HAND->DECK/EXTRA cost return carries the "
                        "filter's over-granted code",
                    )
                payload = _zero_code(payload)
                redactions = ("a-b3-cost-material-return",)
            delivered.add(seat)
            yield Delivery(
                backend=backend,
                seat=seat,
                index=index,
                raw=payload,
                public=public,
                origin=f"edopro/filter.py:filtered_message({seat})",
                redactions=redactions,
            )
        if (
            backend == MYCARD
            and mycard_extra_confirm_both
            and raw[0] == C.MSG_CONFIRM_CARDS
            and _confirm_first_loc(raw) == C.LOCATION_EXTRA
        ):
            # MyCard's EXTRA confirm reaches both seats (sd-server.cpp:1024-1042); the filter
            # only gives it to the viewer or an all-own list. Synthesise the missing seat copy,
            # marked as such; this is the declared native divergence and stays diagnostic.
            for seat in (0, 1):
                if seat not in delivered:
                    yield Delivery(
                        backend=backend,
                        seat=seat,
                        index=index,
                        raw=raw,
                        public=True,
                        origin="sd-server.cpp:1024-1042 (EXTRA reaches both seats)",
                        redactions=("adapter-synthesised-extra-copy",),
                    )


def mapping_status(message: str, backend: str) -> str:
    return MAPPING[message][backend]["status"]
