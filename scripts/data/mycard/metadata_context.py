"""Writer rows -> per-message recode context, for the bounded `live-writer` checkpoint.

This is the missing consumer from review W-B4/A1: the only accepted source of a DECK_TOP position
or a SWAP_GRAVE_DECK pre-insert extra count is the ordered `(offset, kind, value)` row stream that
the metadata sibling wrote in the same operation.  A JSON `context` field is never consulted.

`split_writer_batch` is an intentionally independent framing for the three writer frames of the
named witness batches (`REVERSE_DECK`, `DECK_TOP`, `SWAP_GRAVE_DECK`): it reads hand-derived writer
lengths only, not `legacy._length` / `reencode._walk`.  A caller compares its offsets with the
production walker's, so a row cannot be made to fit by the walker under test.

Contract:
- rows are strictly ordered by offset, unique, and every offset is the start of a frame whose type
  equals the row kind;
- a clear-bit DECK_TOP row carries a writer position `0 < value <= 0xF` and never `0x4`;
- a high-bit DECK_TOP row, when present, is exactly `POS_FACEUP_DEFENSE` (0x4); it is optional
  because the native high bit already determines that position;
- every clear-bit DECK_TOP frame and every SWAP_GRAVE_DECK frame has exactly one row (fail closed
  before encoding when one is missing);
- SWAP_GRAVE_DECK values are u32 pre-insert extra counts and every SWAP row has a 2-byte frame.

Only the writer-time context is produced; the mask stays whatever the caller's documented projection
is (the live path keeps it empty and does not claim native EDOPro mask parity).
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Sequence

from decklight.engine import constants as C

from scripts.data.mycard import metadata_adapter as A
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

MSG_DECK_TOP = A.MSG_DECK_TOP
MSG_SWAP_GRAVE_DECK = A.MSG_SWAP_GRAVE_DECK
POS_FACEUP_DEFENSE = A.POS_FACEUP_DEFENSE

# MyCard writer lengths (type byte included) for the only frames a witness batch may contain.
WRITER_LENGTHS = {
    C.MSG_REVERSE_DECK: 1,
    MSG_DECK_TOP: 7,
    MSG_SWAP_GRAVE_DECK: 2,
}
WRITER_KINDS = frozenset((MSG_DECK_TOP, MSG_SWAP_GRAVE_DECK))
MAX_POSITION = 0xF


def split_writer_batch(raw: bytes) -> list[tuple[int, bytes]]:
    """Frame a witness batch with hand-derived writer lengths, independently of the walker."""
    if not isinstance(raw, (bytes, bytearray)):
        raise TypeError(f"raw must be bytes, not {type(raw).__name__}")
    raw = bytes(raw)
    if not raw:
        raise A.MetadataError("empty writer batch")
    out: list[tuple[int, bytes]] = []
    p = 0
    while p < len(raw):
        t = raw[p]
        n = WRITER_LENGTHS.get(t)
        if n is None:
            raise A.MetadataError(f"writer batch has an unknown frame type {t:#x} at offset {p}")
        if p + n > len(raw):
            raise A.MetadataError(
                f"writer frame {t:#x} at offset {p} needs {n} bytes, batch has {len(raw) - p}")
        out.append((p, raw[p : p + n]))
        p += n
    return out


def _u32(raw: bytes, at: int) -> int:
    return struct.unpack_from("<I", raw, at)[0]


def _normalise(rows: Iterable[A.Row | tuple[int, int, int]]) -> list[A.Row]:
    out: list[A.Row] = []
    for row in rows:
        out.append(row if isinstance(row, A.Row) else A.Row(*row))
    return out


def metadata_context(
    rows: Iterable[A.Row | tuple[int, int, int]],
    walked: Sequence[tuple[int, bytes]],
    *,
    require_rows: bool = True,
) -> dict[int, dict]:
    """The offset-keyed writer context accepted by `reencode.recode_buffer`.

    Raises `metadata_adapter.MetadataError` for any row that is unordered, repeated, at an interior
    offset, of the wrong kind, out of range, or inconsistent with the native DECK_TOP high bit, and
    for a missing clear-bit DECK_TOP or SWAP row when `require_rows` is true.
    """
    frames = list(walked)
    by_offset: dict[int, bytes] = {}
    for offset, frame in frames:
        if offset in by_offset:
            raise A.MetadataError(f"walked frame offset {offset} is repeated")
        if not frame:
            raise A.MetadataError(f"walked frame at {offset} is empty")
        by_offset[offset] = frame

    context: dict[int, dict] = {}
    seen: set[int] = set()
    previous = -1
    for row in _normalise(rows):
        if row.kind not in WRITER_KINDS:
            raise A.MetadataError(f"row at {row.offset}: kind {row.kind} is not a metadata writer")
        if row.offset <= previous:
            raise A.MetadataError(f"row offset {row.offset} is repeated or unordered")
        previous = row.offset
        frame = by_offset.get(row.offset)
        if frame is None:
            raise A.MetadataError(f"row offset {row.offset} is not a walked frame start")
        if frame[0] != row.kind:
            raise A.MetadataError(f"row at {row.offset} kind {row.kind} != frame type {frame[0]}")
        seen.add(row.offset)

        if row.kind == MSG_DECK_TOP:
            if len(frame) != WRITER_LENGTHS[MSG_DECK_TOP]:
                raise A.MetadataError(
                    f"DECK_TOP frame at {row.offset} is {len(frame)} bytes, not 7: {frame.hex()}")
            if not 0 < row.value <= MAX_POSITION:
                raise A.MetadataError(
                    f"DECK_TOP row at {row.offset} position {row.value} is outside 1..{MAX_POSITION}")
            high = bool(_u32(frame, 3) & 0x80000000)
            if high and row.value != POS_FACEUP_DEFENSE:
                raise A.MetadataError(
                    f"DECK_TOP row at {row.offset} has the high bit but value {row.value:#x} != 0x4")
            if not high and row.value == POS_FACEUP_DEFENSE:
                raise A.MetadataError(
                    f"DECK_TOP row at {row.offset} has a clear bit but value 0x4")
            context[row.offset] = {"position": row.value}
        else:
            if len(frame) != WRITER_LENGTHS[MSG_SWAP_GRAVE_DECK]:
                raise A.MetadataError(
                    f"SWAP frame at {row.offset} is {len(frame)} bytes, not 2: {frame.hex()}")
            if not 0 <= row.value <= 0xFFFFFFFF:
                raise A.MetadataError(
                    f"SWAP row at {row.offset} extra_count {row.value} is not a u32")
            context[row.offset] = {"extra_count": row.value}

    if require_rows:
        for offset, frame in frames:
            if frame[0] == MSG_SWAP_GRAVE_DECK and offset not in seen:
                raise A.MetadataError(f"SWAP frame at {offset} has no metadata row")
            if frame[0] == MSG_DECK_TOP and len(frame) == WRITER_LENGTHS[MSG_DECK_TOP]:
                if not _u32(frame, 3) & 0x80000000 and offset not in seen:
                    raise A.MetadataError(f"clear-bit DECK_TOP frame at {offset} has no metadata row")
    return context


def context_for_batch(
    raw: bytes,
    rows: Iterable[A.Row | tuple[int, int, int]],
    *,
    require_rows: bool = True,
) -> dict[int, dict]:
    """`metadata_context` over the independent writer framing of one whole batch."""
    return metadata_context(rows, split_writer_batch(raw), require_rows=require_rows)
