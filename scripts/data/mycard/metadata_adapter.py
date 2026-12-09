"""Paired raw+metadata drain adapter for the ADR 0013 metadata checkpoint.

This is the only client of `get_message_with_meta_v1`. The legacy `get_message` path and the
process/response/query paths stay untouched. A caller uses `drain()` to receive the exact raw
process() bytes and the 9-byte writer rows, then `validate()` to compare every row with the
walker's frame start/kind and with hand-authored expected values.

Contract (docs/briefs/adr13-writer-metadata-contract.md):
- rows are fixed 9-byte little-endian records (u32 raw offset, u8 kind, u32 value), ordered by
  raw offset, for MSG_DECK_TOP (38) and MSG_SWAP_GRAVE_DECK (35) only;
- SWAP and a clear-bit DECK_TOP require a row; a high-bit DECK_TOP row, when present, must say
  POS_FACEUP_DEFENSE (0x4);
- repeated offsets, malformed rows, rows at non-writer frames, missing required rows and any
  excess/trailing bytes are hard errors;
- only -2 (insufficient capacity) is retryable; -1 and -3 are terminal for the batch.

TAG_SWAP (161) is framed for length only, in this adapter and nowhere else. A tag frame is
`10 + 4*(extra + hand)` bytes: type, u8 player, u8 main, u8 extra, u8 extra_p, u8 hand, u32 top
code, then the hand and Extra codes. It can never be a metadata row, and neither `reencode` nor
`legacy` learns it: the canonical walker, the re-encoder and the training walkers keep rejecting
it. Every other unknown or truncated message still fails through the existing length table.
"""

from __future__ import annotations

import ctypes as ct
import struct
from dataclasses import dataclass
from typing import Iterable

from decklight.engine import constants as C
from decklight.mycard import legacy, reencode

MSG_DECK_TOP = 38
MSG_SWAP_GRAVE_DECK = 35
MSG_TAG_SWAP = C.MSG_TAG_SWAP
TAG_HEADER_BYTES = 10
POS_FACEUP_DEFENSE = 0x4
ROW_BYTES = 9
ROW_LIMIT = 4096
PROCESSOR_BUFFER_LEN = 0x0FFFFFFF
OK, INVALID, SHORT, OVERFLOW = 0, -1, -2, -3


class MetadataError(ValueError):
    """A paired drain or row was not the exact batch the contract allows."""


@dataclass(frozen=True)
class Row:
    offset: int
    kind: int
    value: int


@dataclass(frozen=True)
class Drain:
    raw: bytes
    meta: bytes
    rows: list[Row]
    raw_len: int
    meta_len: int
    retries: int

    def tuples(self) -> list[tuple[int, int, int]]:
        return [(row.offset, row.kind, row.value) for row in self.rows]


def bind(lib) -> None:
    """Bind the exact contract signature; never rely on ctypes defaults."""
    lib.get_message_with_meta_v1.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_uint32,
        ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32),
    ]
    lib.get_message_with_meta_v1.restype = ct.c_int32


def parse_rows(meta: bytes) -> list[Row]:
    """Decode all rows; a non-multiple length or trailing partial row is an error."""
    if len(meta) % ROW_BYTES:
        raise MetadataError(f"metadata length {len(meta)} is not a multiple of {ROW_BYTES}")
    rows: list[Row] = []
    for off in range(0, len(meta), ROW_BYTES):
        offset, kind, value = struct.unpack_from("<IBI", meta, off)
        if kind not in (MSG_DECK_TOP, MSG_SWAP_GRAVE_DECK):
            raise MetadataError(f"row at {off}: unknown kind {kind}")
        if rows and offset <= rows[-1].offset:
            raise MetadataError(f"row at {off}: offset {offset} is repeated or unordered")
        rows.append(Row(offset, kind, value))
    return rows


def drain(lib, pd, *, raw_cap: int = 0x40000, meta_cap: int = ROW_LIMIT * ROW_BYTES) -> Drain:
    """Drain one batch, doubling only on -2 (capacity). Every other return is terminal."""
    if lib.get_message_with_meta_v1.argtypes is None:  # pragma: no cover - defensive
        bind(lib)
    retries = 0
    while True:
        raws = ct.create_string_buffer(max(raw_cap, 1))
        metas = ct.create_string_buffer(max(meta_cap, 1))
        raw_len = ct.c_uint32(0xDEADBEEF)
        meta_len = ct.c_uint32(0xBADC0DE)
        ret = int(lib.get_message_with_meta_v1(
            pd, raws, raw_cap, metas, meta_cap, ct.byref(raw_len), ct.byref(meta_len)))
        if ret == SHORT:
            retries += 1
            if retries > 8:
                raise MetadataError("paired drain kept returning -2 after capacity growth")
            if raw_cap <= PROCESSOR_BUFFER_LEN:
                raw_cap = min(raw_cap * 2 or 0x40000, PROCESSOR_BUFFER_LEN)
            if meta_cap < ROW_LIMIT * ROW_BYTES:
                meta_cap = min(meta_cap * 2 or ROW_BYTES, ROW_LIMIT * ROW_BYTES)
            continue
        if ret == INVALID:
            raise MetadataError("paired drain returned -1 (invalid argument or stored offset)")
        if ret == OVERFLOW:
            raise MetadataError("paired drain returned -3 (native length or sticky metadata overflow)")
        if ret != OK:
            raise MetadataError(f"paired drain returned unexpected {ret}")
        if raw_len.value > raw_cap or meta_len.value > meta_cap:
            raise MetadataError(f"paired drain lengths exceed capacity: {raw_len.value}/{meta_len.value}")
        raw = raws.raw[: raw_len.value]
        meta = metas.raw[: meta_len.value]
        return Drain(raw, meta, parse_rows(meta), raw_len.value, meta_len.value, retries)


def _tag_frame_length(buf: bytes, p: int) -> int:
    """Framing-only length of one TAG_SWAP at `p`, type byte included.

    `field.cpp:1165-1178` writes a ten-byte header (type, player, main, extra, extra_p, hand,
    u32 top code) followed by the hand and Extra codes. Only the extra count (`p+3`) and the
    hand count (`p+5`) enter the length; main and extra_p are writer fields the length does not
    use. The whole header is checked before either count is read, and the payload is checked
    before the caller advances.
    """
    avail = len(buf) - p
    if avail < TAG_HEADER_BYTES:
        raise ValueError(
            f"truncated TAG_SWAP header at offset {p}: needs {TAG_HEADER_BYTES} bytes, buffer has {avail}")
    n = TAG_HEADER_BYTES + 4 * (buf[p + 3] + buf[p + 5])
    if n > avail:
        raise ValueError(f"TAG_SWAP at {p} needs {n} bytes, buffer has {avail}")
    return n


def _walk_with_tag(buf: bytes):
    """A second framing implementation: `reencode._walk` plus the framing-only TAG_SWAP rule.

    Every non-tag type still goes through `legacy._length`, so the existing contextual errors
    for unknown and truncated messages are unchanged. Only called after the canonical walker
    has failed, so a buffer it can already split is never re-framed here.
    """
    p = 0
    while p < len(buf):
        t = buf[p]
        if t == MSG_TAG_SWAP:
            n = _tag_frame_length(buf, p)
        else:
            try:
                n = legacy._length(buf, p)
            except (IndexError, struct.error) as exc:
                raise ValueError(f"truncated MyCard message at offset {p} (type {t!r}): {exc}") from exc
            except ValueError as exc:
                raise ValueError(f"cannot walk MyCard message at offset {p} (type {t:#x}): {exc}") from exc
            if n < 1:
                raise ValueError(f"walker returned {n} bytes for type {t:#x} at offset {p}")
            if p + n > len(buf):
                raise ValueError(f"message {t:#x} at {p} needs {n} bytes, buffer has {len(buf) - p}")
        yield p, buf[p : p + n]
        p += n


def frames(raw: bytes) -> list[tuple[int, bytes]]:
    """Frame boundaries used by row comparison.

    The strict canonical walker (`reencode._walk`) runs first; only when it raises do we retry
    with the adapter-local TAG_SWAP framing. A buffer the canonical walker can split is
    therefore framed by exactly those offsets and bytes. Independence of the row checks comes
    from the hand-authored tables, not from this walker.
    """
    try:
        return list(reencode._walk(raw))
    except ValueError:
        return list(_walk_with_tag(raw))


def validate(raw: bytes, rows: Iterable[Row | tuple[int, int, int]], *,
             expected: Iterable[tuple[int, int, int]] | None = None,
             require_rows: bool = True) -> dict:
    """Reject anything but the exact writer rows for this raw batch.

    `expected`, when supplied, is the hand-authored (offset, kind, value) table and must match
    exactly. A parser or comparator that only checks kind/offset cannot pass with a wrong value.
    """
    rows = [row if isinstance(row, Row) else Row(*row) for row in rows]
    walked = frames(raw)
    by_offset = {off: frame for off, frame in walked}
    seen: set[int] = set()
    deck_top = clear = high = swap = tag = 0
    for _, frame in walked:
        if frame and frame[0] == MSG_TAG_SWAP:
            tag += 1
    for row in rows:
        if row.kind not in (MSG_DECK_TOP, MSG_SWAP_GRAVE_DECK):
            raise MetadataError(f"row at {row.offset}: kind {row.kind} is not a metadata writer")
        if row.offset in seen:
            raise MetadataError(f"repeated row offset {row.offset}")
        seen.add(row.offset)
        frame = by_offset.get(row.offset)
        if frame is None:
            raise MetadataError(f"row offset {row.offset} is not a walked frame start")
        if frame[0] != row.kind:
            raise MetadataError(f"row at {row.offset} kind {row.kind} != frame type {frame[0]}")
        if row.kind == MSG_DECK_TOP:
            if len(frame) < 7:
                raise MetadataError(f"DECK_TOP frame at {row.offset} is too short: {frame.hex()}")
            code = struct.unpack_from("<I", frame, 3)[0]
            has_high = bool(code & 0x80000000)
            if has_high:
                high += 1
                if row.value != POS_FACEUP_DEFENSE:
                    raise MetadataError(
                        f"DECK_TOP row at {row.offset} has high bit but value {row.value:#x} != 0x4")
            else:
                clear += 1
                if row.value == POS_FACEUP_DEFENSE:
                    raise MetadataError(
                        f"DECK_TOP row at {row.offset} has clear bit but value 0x4")
            deck_top += 1
        else:
            if len(frame) != 2:
                raise MetadataError(f"SWAP frame at {row.offset} is not 2 bytes: {frame.hex()}")
            swap += 1
    if require_rows:
        for off, frame in walked:
            if frame[0] == MSG_SWAP_GRAVE_DECK and off not in seen:
                raise MetadataError(f"SWAP frame at {off} has no metadata row")
            if frame[0] == MSG_DECK_TOP and len(frame) >= 7:
                code = struct.unpack_from("<I", frame, 3)[0]
                if not code & 0x80000000 and off not in seen:
                    raise MetadataError(f"clear-bit DECK_TOP frame at {off} has no metadata row")
    if expected is not None:
        want = [tuple(x) for x in expected]
        got = [(row.offset, row.kind, row.value) for row in rows]
        if got != want:
            raise MetadataError(f"metadata rows {got} != hand-authored expected {want}")
    return {"frames": len(walked), "rows": len(rows), "deck_top": deck_top, "clear": clear,
            "high": high, "swap": swap, "tag": tag}


def expected_rows(raw: bytes, wanted: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Convenience for tests: assert `wanted` names real frame offsets of this raw batch."""
    offsets = {off for off, _ in frames(raw)}
    bad = [w for w in wanted if w[0] not in offsets]
    if bad:
        raise MetadataError(f"expected rows name no frame start: {bad}")
    return wanted
