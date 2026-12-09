"""Re-encode one MyCard `process()` buffer into our canonical EDOPro layout (ADR 0013 §10.1).

MyCard (Fluorohydride ygopro-core) concatenates messages with no length prefix and uses its own
field widths (`legacy.py`). The backend boundary converts each message to the byte layout of
`third_party/ygopro-core` *once*; every existing consumer (`engine/messages.py`, the C++ env and
the Rust core) then reads it unchanged.

The walker, the non-select encoders and the six recorded-wire selects (`SELECT_INDEPENDENT`) are
independent of the instrumentation patch: they use `legacy.split`/`legacy._length`,
`legacy.translate` and `to_record.pack_select`. The other select messages are also encoded through
that existing encoder, but a hidden-deck select additionally needs the `query_select_info` row
(`select_info`) from the patched core, so the final select gate stays pending until 1a.0 is
accepted.

Two messages cannot be encoded from the MyCard bytes alone (ADR 0013 §§2b.2, 7.5):
- `DECK_TOP`: the old high bit only says "face-up defence". The canonical record carries the
  writer-time position, which a caller must supply as explicit context (`position`).
- `SWAP_GRAVE_DECK`: MyCard writes only the player; the record-view layout needs the extra-deck
  count before insertions (`extra_count`) and a mask. The standalone encoder accepts explicit
  writer-derived context and emits the documented empty mask.
Missing context raises; neither value is guessed from a later state.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping

from decklight.engine import constants as C
from decklight.engine import messages as M

from . import legacy
from .to_record import pack_select

# --- inventory ---------------------------------------------------------------------------------

# Selects `to_record.pack_select` writes (the 25 of §2b.1 minus SORT_CHAIN, which MyCard never
# writes). Their fixtures are gated on the 1a.0 `query_select_info` extension.
SELECT_TYPES = frozenset(
    {
        C.MSG_SELECT_BATTLECMD,
        C.MSG_SELECT_IDLECMD,
        C.MSG_SELECT_EFFECTYN,
        C.MSG_SELECT_YESNO,
        C.MSG_SELECT_OPTION,
        C.MSG_SELECT_CARD,
        C.MSG_SELECT_CHAIN,
        C.MSG_SELECT_PLACE,
        C.MSG_SELECT_POSITION,
        C.MSG_SELECT_TRIBUTE,
        C.MSG_SELECT_COUNTER,
        C.MSG_SELECT_SUM,
        C.MSG_SELECT_DISFIELD,
        C.MSG_SORT_CARD,
        C.MSG_SELECT_UNSELECT_CARD,
        C.MSG_ROCK_PAPER_SCISSORS,
        C.MSG_ANNOUNCE_RACE,
        C.MSG_ANNOUNCE_ATTRIB,
        C.MSG_ANNOUNCE_CARD,
        C.MSG_ANNOUNCE_NUMBER,
    }
)

# The six select rows whose bytes are fully determined by the recorded message itself. SORT_CARD
# carries the sortable rows directly. None needs a `query_select_info` snapshot
# (ADR 0013 §10.1 "types independent of select introspection"; visibility review B §4). Everything
# else in `SELECT_TYPES` is outside this checkpoint: the nine manifest card-list rows still need
# `query_select_info`, and the remaining select types keep their existing behavior.
SELECT_INDEPENDENT = frozenset(
    {
        C.MSG_ANNOUNCE_CARD,
        C.MSG_ANNOUNCE_NUMBER,
        C.MSG_ANNOUNCE_RACE,
        C.MSG_SELECT_OPTION,
        C.MSG_SELECT_YESNO,
        C.MSG_SORT_CARD,
    }
)
SELECT_REMAINING = frozenset(SELECT_TYPES - SELECT_INDEPENDENT)

# Protocol drops: MyCard messages with no EDOPro counterpart. `recode_one` returns None and the
# caller counts each. (MSG_REFRESH_DECK is commented out in MyCard's common.h; kept for old cores.)
DROP_TYPES = frozenset({C.MSG_AI_NAME, C.MSG_SHOW_HINT, C.MSG_REFRESH_DECK})

# Types we can walk but must not pretend to encode. `recode_one` raises a contextual ValueError.
UNSUPPORTED_TYPES = {
    C.MSG_RELOAD_FIELD: "debug/query_field_info only; not a duel message",
    C.MSG_TAG_SWAP: "tag duels; no 1v1 consumer or fixture",
    C.MSG_CARD_SELECTED: "no MyCard writer (commented out in common.h)",
    C.MSG_UNEQUIP: "no MyCard writer (commented out in common.h)",
    C.MSG_SORT_CHAIN: "MyCard always writes SORT_CARD (playerop.cpp:765)",
    C.MSG_MATCH_KILL: "match-kill effect; no fixture and not used by the consumers",
    C.MSG_FIELD_DISABLED: "rare field-disable effect; no standalone fixture",
    C.MSG_ATTACK_DISABLED: "needs a negated attack; no standalone fixture",
    C.MSG_HAND_RES: "rock-paper-scissors result; not part of a core duel stream",
    C.MSG_CUSTOM_MSG: "client extension",
    C.MSG_REMOVE_CARDS: "client extension",
}

# Same-layout messages that are part of the standalone gate. The rare ones above are rejected
# explicitly rather than passed through without a fixture.
_SAME_SUPPORTED = frozenset(
    {
        C.MSG_RETRY,
        C.MSG_WIN,
        C.MSG_NEW_TURN,
        C.MSG_NEW_PHASE,
        C.MSG_SHUFFLE_DECK,
        C.MSG_REVERSE_DECK,
        C.MSG_POS_CHANGE,
        C.MSG_SUMMONED,
        C.MSG_SPSUMMONED,
        C.MSG_FLIPSUMMONED,
        C.MSG_CHAINED,
        C.MSG_CHAIN_SOLVING,
        C.MSG_CHAIN_SOLVED,
        C.MSG_CHAIN_END,
        C.MSG_CHAIN_NEGATED,
        C.MSG_CHAIN_DISABLED,
        C.MSG_DAMAGE,
        C.MSG_RECOVER,
        C.MSG_LPUPDATE,
        C.MSG_PAY_LPCOST,
        C.MSG_ADD_COUNTER,
        C.MSG_REMOVE_COUNTER,
        C.MSG_DAMAGE_STEP_START,
        C.MSG_DAMAGE_STEP_END,
        C.MSG_TOSS_COIN,
        C.MSG_TOSS_DICE,
    }
)

# Differently laid out non-select messages `legacy.translate` encodes, plus the two context types.
_TRANSLATED_SUPPORTED = frozenset(
    {
        C.MSG_HINT,
        C.MSG_PLAYER_HINT,
        C.MSG_CARD_HINT,
        C.MSG_MOVE,
        C.MSG_SET,
        C.MSG_SUMMONING,
        C.MSG_SPSUMMONING,
        C.MSG_FLIPSUMMONING,
        C.MSG_SWAP,
        C.MSG_CHAINING,
        C.MSG_DRAW,
        C.MSG_SHUFFLE_HAND,
        C.MSG_SHUFFLE_EXTRA,
        C.MSG_CONFIRM_DECKTOP,
        C.MSG_CONFIRM_EXTRATOP,
        C.MSG_CONFIRM_CARDS,
        C.MSG_SHUFFLE_SET_CARD,
        C.MSG_BECOME_TARGET,
        C.MSG_RANDOM_SELECTED,
        C.MSG_EQUIP,
        C.MSG_CARD_TARGET,
        C.MSG_CANCEL_TARGET,
        C.MSG_ATTACK,
        C.MSG_BATTLE,
        C.MSG_MISSED_EFFECT,
    }
)

CONTEXT_TYPES = frozenset({C.MSG_DECK_TOP, C.MSG_SWAP_GRAVE_DECK})

SUPPORTED_NONSELECT = frozenset(_SAME_SUPPORTED | _TRANSLATED_SUPPORTED | CONTEXT_TYPES)
SUPPORTED_TYPES = frozenset(SUPPORTED_NONSELECT | SELECT_TYPES)

# Kept explicit: the select rows outside this checkpoint and the two live-metadata rows are
# dependent work.
PENDING_SELECT = SELECT_REMAINING
PENDING_LIVE_CONTEXT = frozenset({C.MSG_DECK_TOP, C.MSG_SWAP_GRAVE_DECK})


# --- walker ------------------------------------------------------------------------------------


def _walk(buf: bytes):
    """Yield `(offset, raw_message)` for a MyCard process() buffer.

    `legacy._length` is the single length table; every failure (unknown type, truncated variable
    message) is normalised to a contextual `ValueError` (the public contract).
    """
    p = 0
    while p < len(buf):
        try:
            n = legacy._length(buf, p)
        except (IndexError, struct.error) as exc:
            t = buf[p] if p < len(buf) else None
            raise ValueError(f"truncated MyCard message at offset {p} (type {t!r}): {exc}") from exc
        except ValueError as exc:
            raise ValueError(f"cannot walk MyCard message at offset {p} (type {buf[p]:#x}): {exc}") from exc
        if n < 1:
            raise ValueError(f"walker returned {n} bytes for type {buf[p]:#x} at offset {p}")
        if p + n > len(buf):
            raise ValueError(f"message {buf[p]:#x} at {p} needs {n} bytes, buffer has {len(buf) - p}")
        yield p, buf[p : p + n]
        p += n


def split_mycard(buf: bytes) -> list[bytes]:
    """Split a raw MyCard `process()` buffer; raises `ValueError` on unknown/truncated messages."""
    return [raw for _, raw in _walk(buf)]


def message_length(raw: bytes) -> int:
    """Length of one raw MyCard message (type byte included), from `legacy._length`."""
    if not raw:
        raise ValueError("empty MyCard message")
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"message must be bytes, not {type(raw).__name__}")
    try:
        n = legacy._length(bytes(raw), 0)
    except (IndexError, struct.error) as exc:
        raise ValueError(f"truncated MyCard message type {raw[0]:#x}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"cannot read MyCard message type {raw[0]:#x}: {exc}") from exc
    return n


# --- select-info replacement -------------------------------------------------------------------


def _as_rows(rows) -> list[tuple[int, int, int]]:
    out: list[tuple[int, int, int]] = []
    for row in rows:
        if len(row) != 3:
            raise ValueError(f"select_info row must be (cardid, true_info_location, position), got {row!r}")
        cardid, info, pos = row
        cardid, info, pos = int(cardid), int(info), int(pos)
        if cardid >> 32:
            raise ValueError(f"cardid {cardid} does not fit the u32 CardRef.code (high word set)")
        if not 0 <= info <= 0xFFFFFFFF or not 0 <= pos <= 0xFFFFFFFF:
            raise ValueError(f"select_info row out of u32 range: {(cardid, info, pos)!r}")
        out.append((cardid, info, pos))
    return out


def _select_lists(select_info) -> tuple[list, list, list]:
    """Normalise the decoded `query_select_info` record to (selectable, unselectable, must) rows."""
    if isinstance(select_info, Mapping):
        missing = {"selectable", "unselectable", "must"} - set(select_info)
        if missing:
            raise ValueError(f"select_info is missing {sorted(missing)}")
        return tuple(_as_rows(select_info[k]) for k in ("selectable", "unselectable", "must"))
    lists = list(select_info)
    if len(lists) != 3:
        raise ValueError("select_info must be a mapping with selectable/unselectable/must or three row lists")
    return tuple(_as_rows(x) for x in lists)


def _apply_rows(refs, rows, *, where: str):
    if len(refs) != len(rows):
        raise ValueError(f"select_info {where} has {len(rows)} rows but the message lists {len(refs)} cards")
    out = []
    for ref, (cardid, info, pos) in zip(refs, rows, strict=True):
        if ref.code and cardid and ref.code != cardid:
            raise ValueError(f"select_info {where} cardid {cardid} != message code {ref.code}")
        con = info & 0xFF
        loc = (info >> 8) & 0xFF
        seq = (info >> 16) & 0xFFFF
        out.append(M.CardRef(ref.code or cardid, con, loc, seq, pos))
    return out


def _apply_select_info(msg: M.Select, select_info):
    if select_info is None:
        return msg
    selectable, unselectable, must = _select_lists(select_info)
    if isinstance(msg, M.SelectCard):
        msg.cards = _apply_rows(msg.cards, selectable, where="selectable")
    elif isinstance(msg, M.SelectTribute):
        rows = _apply_rows([c for c, _ in msg.cards], selectable, where="selectable")
        msg.cards = [(ref, param) for ref, (_, param) in zip(rows, msg.cards, strict=True)]
    elif isinstance(msg, M.SelectSum):
        msg.must = [
            (ref, param)
            for ref, (_, param) in zip(_apply_rows([c for c, _ in msg.must], must, where="must"), msg.must,
                                       strict=True)
        ]
        msg.cards = [
            (ref, param)
            for ref, (_, param) in zip(_apply_rows([c for c, _ in msg.cards], selectable, where="selectable"),
                                       msg.cards, strict=True)
        ]
    elif isinstance(msg, M.SelectUnselectCard):
        msg.selectable = _apply_rows(msg.selectable, selectable, where="selectable")
        msg.unselectable = _apply_rows(msg.unselectable, unselectable, where="unselectable")
    else:
        # Other selects carry no card list (place/position/announce/...) or only the pending card.
        pass
    return msg


# --- context types -----------------------------------------------------------------------------


def _ctx(message_context, *, needed: str) -> Mapping:
    if message_context is None:
        raise ValueError(f"this message needs explicit writer-time context ({needed}); none was supplied")
    if not isinstance(message_context, Mapping):
        raise ValueError(f"message_context must be a mapping with {needed!r}, got {type(message_context).__name__}")
    return message_context


def _recode_deck_top(raw: bytes, message_context) -> bytes:
    t = raw[0]
    player, count = raw[1], raw[2]
    code = legacy._u32(raw, 3)
    face_up = bool(code & 0x80000000)
    code &= 0x7FFFFFFF
    ctx = message_context if message_context is not None else {}
    if not isinstance(ctx, Mapping):
        raise ValueError("DECK_TOP context must be a mapping")
    supplied = ctx.get("position")
    if supplied is not None:
        position = int(supplied)
        if face_up and position != C.POS_FACEUP_DEFENSE:
            raise ValueError(
                f"DECK_TOP high bit says POS_FACEUP_DEFENSE (0x{C.POS_FACEUP_DEFENSE:x}) "
                f"but context position is 0x{position:x}"
            )
        if not face_up and position == C.POS_FACEUP_DEFENSE:
            raise ValueError(
                "DECK_TOP context says POS_FACEUP_DEFENSE but the high bit is clear; "
                "the MyCard writer sets it for exactly that position"
            )
    elif face_up:
        position = C.POS_FACEUP_DEFENSE
    else:
        raise ValueError(
            "DECK_TOP needs the writer-time top-card position (the old high bit only encodes "
            "face-up defence); pass message_context={'position': POS_*}"
        )
    return bytes([t, player]) + struct.pack("<III", count, code, position)


def _recode_swap_grave_deck(raw: bytes, message_context) -> bytes:
    t = raw[0]
    player = raw[1]
    ctx = _ctx(message_context, needed="extra_count")
    if "extra_count" not in ctx:
        raise ValueError("SWAP_GRAVE_DECK needs the extra-deck count before insertions (extra_count)")
    extra_count = int(ctx["extra_count"])
    if not 0 <= extra_count <= 0xFFFFFFFF:
        raise ValueError(f"SWAP_GRAVE_DECK extra_count out of u32 range: {extra_count}")
    mask = ctx.get("mask", b"")
    if isinstance(mask, (list, tuple)):
        mask = bytes(mask)
    if not isinstance(mask, (bytes, bytearray)):
        raise ValueError("SWAP_GRAVE_DECK mask must be bytes")
    mask = bytes(mask)
    if len(mask) > 0xFFFFFFFF:
        raise ValueError("SWAP_GRAVE_DECK mask too long")
    return bytes([t, player]) + struct.pack("<II", extra_count, len(mask)) + mask


# --- public encoder ----------------------------------------------------------------------------


def recode_one(raw: bytes, *, select_info=None, message_context=None) -> bytes | None:
    """One MyCard message -> our type+fields (no length prefix).

    None only for the three protocol drops (`MSG_AI_NAME`, `MSG_SHOW_HINT`, `MSG_REFRESH_DECK`).
    Unsupported types and a length/re-encode mismatch raise `ValueError`.
    """
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"raw must be bytes, not {type(raw).__name__}")
    raw = bytes(raw)
    if not raw:
        raise ValueError("empty MyCard message")
    t = raw[0]
    if t in UNSUPPORTED_TYPES:
        raise ValueError(f"unsupported MyCard message {t:#x} ({UNSUPPORTED_TYPES[t]})")
    try:
        n = message_length(raw)
    except ValueError as exc:
        if t not in SUPPORTED_TYPES and t not in DROP_TYPES:
            raise ValueError(f"unsupported MyCard message {t:#x} (not in the supported inventory)") from exc
        raise
    if n != len(raw):
        raise ValueError(f"message type {t:#x} has {len(raw)} bytes but the walker reads {n}")
    if t in DROP_TYPES:
        return None
    if t in SELECT_INDEPENDENT:
        # The recorded bytes contain the complete select, so no select_info is consulted.
        out = pack_select(legacy.parse_select(raw))
    elif t in SELECT_REMAINING:
        msg = legacy.parse_select(raw)
        msg = _apply_select_info(msg, select_info)
        out = pack_select(msg)
    elif t == C.MSG_DECK_TOP:
        out = _recode_deck_top(raw, message_context)
    elif t == C.MSG_SWAP_GRAVE_DECK:
        out = _recode_swap_grave_deck(raw, message_context)
    elif t in SUPPORTED_NONSELECT:
        out = legacy.translate(raw)
        if out is None:  # only DROP_TYPES return None, and they are handled above
            raise ValueError(f"translate dropped supported message {t:#x}")
    else:
        raise ValueError(f"unsupported MyCard message {t:#x} (not in the supported inventory)")
    if not out:
        raise ValueError(f"message {t:#x} re-encoded to zero bytes")
    if out[0] != t:
        raise ValueError(f"re-encode changed type {t:#x} to {out[0]:#x}")
    return out


def _for_message(container, offset: int, raw_type: int):
    """Resolve a per-message context from a callable / offset-keyed mapping / single mapping."""
    if container is None:
        return None
    if callable(container):
        return container(offset, raw_type)
    if isinstance(container, Mapping):
        if all(isinstance(k, int) for k in container):
            return container.get(offset)
        return container
    raise TypeError("select_info/message_context must be a mapping, a callable or None")


def recode_buffer(buf: bytes, *, select_info=None, message_context=None) -> bytes:
    """Re-frame every recoded message: `u32 length + recode_one(...)`, drops omitted.

    `select_info` / `message_context` may be a callable(offset, type), a mapping keyed by the raw
    offset, or a single per-message mapping (useful for one-message buffers). Every frame is >= 1
    byte and no zero-length frame is ever emitted (`messages.split_buffer` skips one).
    """
    frames: list[bytes] = []
    dropped = 0
    for offset, raw in _walk(buf):
        out = recode_one(
            raw,
            select_info=_for_message(select_info, offset, raw[0]),
            message_context=_for_message(message_context, offset, raw[0]),
        )
        if out is None:
            dropped += 1
            continue
        if not out:
            raise ValueError(f"zero-length frame for message {raw[0]:#x} at offset {offset}")
        frames.append(struct.pack("<I", len(out)) + out)
    result = b"".join(frames)
    if sum(struct.unpack_from("<I", result, p)[0] for p in _frame_offsets(result)) != len(result) - 4 * len(frames):
        raise ValueError("recode_buffer frame lengths do not sum to the output")
    if len(frames) + dropped != len(split_mycard(buf)):
        raise ValueError("recode_buffer lost or invented a message")
    return result


def _frame_offsets(framed: bytes):
    p = 0
    while p < len(framed):
        yield p
        (n,) = struct.unpack_from("<I", framed, p)
        p += 4 + n


def recode_report(buf: bytes, *, select_info=None, message_context=None) -> tuple[bytes, dict[int, int]]:
    """`recode_buffer` plus a count of dropped messages by type (the caller counts each)."""
    drops: dict[int, int] = {}
    frames: list[bytes] = []
    for offset, raw in _walk(buf):
        out = recode_one(
            raw,
            select_info=_for_message(select_info, offset, raw[0]),
            message_context=_for_message(message_context, offset, raw[0]),
        )
        if out is None:
            drops[raw[0]] = drops.get(raw[0], 0) + 1
            continue
        if not out:
            raise ValueError(f"zero-length frame for message {raw[0]:#x} at offset {offset}")
        frames.append(struct.pack("<I", len(out)) + out)
    return b"".join(frames), drops
