"""Bounded A/B/C arms for the `live-writer` mechanism checkpoint.

The three named duels are the ones the frozen synthetic metadata receipt was produced from:

- A: the untouched oracle (`1b949fe5…`) drained with the legacy `get_message`;
- B: the metadata sibling (`f91f0fca…`) drained with the legacy `get_message`;
- C: the metadata sibling drained with the paired `get_message_with_meta_v1` adapter.

A and B prove the visible raw bytes did not change; C is the only arm that also returns the writer
rows.  Each arm gets a fresh `Duel` (and therefore a fresh `ct.CDLL` handle) and the same deck,
scripts and deterministic policy as `scripts/data/mycard/tests/metadata.py`.  This module writes nothing:
An internal capture tool owns the fixture files (`--capture --phase live-writer`).

No core is loaded at import time, so the module is importable in a git-only checkout.
"""

from __future__ import annotations

import ctypes as ct

import metadata_adapter as A
from decklight.mycard import legacy

from . import harness as H
from . import metadata as META

ORACLE = H.MC / "build" / "libocgcore.so"
METADATA = H.MC / "build-metadata-a6bf0e8f" / "libocgcore.so"

# Hand-authored stop conditions and rows (the `.json` tables in tests/fixtures/backend/mycard are
# the committed copy; a mismatch fails the arm rather than being copied into them).
CASES = {
    "deck_top_clear": {
        "hand": [META.SETUP_DECK_POSITIONS, 62966332],
        "wanted": [META.SETUP_DECK_POSITIONS, 62966332],
        "frame_types": [37, 38, 38],
        "rows": [(1, A.MSG_DECK_TOP, 1), (8, A.MSG_DECK_TOP, 8)],
    },
    "deck_top_high": {
        "hand": [53129443],
        "wanted": [53129443],
        "frame_types": [38],
        "rows": [(0, A.MSG_DECK_TOP, 4)],
    },
    "swap": {
        "hand": [55144522],
        "wanted": [55144522],
        "frame_types": [35],
        "rows": [(0, A.MSG_SWAP_GRAVE_DECK, 1)],
    },
}


class _Duel(META.Duel):
    """`metadata.Duel` with the legacy/paired drain and the metadata bind made explicit."""

    def __init__(self, lib, *, paired: bool):
        cls = META._core_class()
        self.core = cls(H.MC, lib=lib)
        H.bind_core(self.core.lib)
        if paired:
            A.bind(self.core.lib)
        self.core.cards.update(META.CARD_DATA)
        self.L = self.core.lib
        self.pd = None
        self.buf = ct.create_string_buffer(0x40000)
        self._native()


def _is_target(case: dict, frames: list[tuple[int, bytes]]) -> bool:
    return [frame[0] for _, frame in frames] == case["frame_types"]


def _field(duel, player: int, location: int) -> list[dict]:
    """One direct-query field snapshot (never the walker / message stream)."""
    raw = duel.core.query_field(duel.pd, player, location, legacy.QUERY_FLAGS)
    return [
        {"code": card.code, "position": card.position, "sequence": card.sequence}
        for card in legacy.parse_field(raw, player, location)
        if card is not None
    ]


def _checkpoint(duel, name: str) -> dict:
    """Board facts that make the expected row value meaningful (review W-M4)."""
    deck_0 = _field(duel, 0, H.LOCATION_DECK)
    deck_1 = _field(duel, 1, H.LOCATION_DECK)
    extra_0 = _field(duel, 0, H.LOCATION_EXTRA)
    out = {"deck_0_top": deck_0[-1:] if deck_0 else [], "deck_1_top": deck_1[-1:] if deck_1 else [],
           "extra_0": extra_0}
    # MyCard's deck top is `list_main.back()` (processor.cpp:5075/5085), the last query row.
    if name == "deck_top_clear":
        if not out["deck_0_top"] or out["deck_0_top"][0]["position"] != 0x1:
            raise AssertionError(f"clear: player 0 writer-time top is {out['deck_0_top']}, not 0x1")
        if not out["deck_1_top"] or out["deck_1_top"][0]["position"] != 0x8:
            raise AssertionError(f"clear: player 1 writer-time top is {out['deck_1_top']}, not 0x8")
    elif name == "deck_top_high":
        if not out["deck_0_top"] or out["deck_0_top"][0]["position"] != 0x4:
            raise AssertionError(f"high: player 0 writer-time top is {out['deck_0_top']}, not 0x4")
    else:
        face_down = [c for c in extra_0 if c["code"] == 84013237 and c["position"] & 0x8]
        pendulum = [c for c in extra_0 if c["code"] == 16178681 and not c["position"] & 0x8]
        if len(face_down) != 2 or len(pendulum) != 1:
            raise AssertionError(f"swap: post-swap Extra is {extra_0}, expected 2 face-down 84013237 + Pendulum 16178681")
        # The row is pre-insert: it must be the face-down count before adding the incoming card.
        if CASES[name]["rows"][0][2] != 1 or len(face_down) == 1:
            raise AssertionError("swap: the row is not the pre-insert count")
    return out


def run_arm(name: str, lib, *, paired: bool, max_steps: int = 600) -> dict:
    """Run one arm of one named duel and return its whole writer batch."""
    case = CASES[name]
    duel = _Duel(lib, paired=paired)
    used: set[int] = set()
    try:
        duel.start(case["hand"])
        for _ in range(max_steps):
            res = int(duel.L.process(duel.pd))
            n = res & H.P_LEN
            if n:
                drain = None
                if paired:
                    drain = A.drain(duel.L, duel.pd)
                    data = drain.raw
                    if drain.raw_len != n or len(data) != n:
                        raise AssertionError(f"{name}: paired drain {drain.raw_len}/{len(data)} != process size {n}")
                else:
                    got = int(duel.L.get_message(duel.pd, duel.buf))
                    if got != n:
                        raise AssertionError(f"{name}: legacy get_message {got} != process size {n}")
                    data = duel.buf.raw[:n]
                frames = META._frames(data)
                if _is_target(case, frames):
                    checkpoint = _checkpoint(duel, name)
                    rows: list[tuple[int, int, int]] = []
                    if paired:
                        assert drain is not None
                        A.validate(data, drain.rows, expected=case["rows"])
                        rows = drain.tuples()
                        second = A.drain(duel.L, duel.pd)
                        if second.raw or second.rows:
                            raise AssertionError(f"{name}: the second paired drain was not 0/0")
                    return {
                        "case": name,
                        "checkpoint": checkpoint,
                        "core_sha256": H.sha256_file(lib),
                        "raw": data,
                        "raw_sha256": H.sha256_bytes(data),
                        "meta_hex": drain.meta.hex() if drain is not None else None,
                        "process_size": n,
                        "rows": rows,
                    }
                sel = META._last_select(data)
                if sel is not None:
                    answer = META._answer(sel, case["wanted"], used)
                    if answer is None:
                        raise AssertionError(f"{name}: no policy answer for select {sel[0]:#x}")
                    duel.respond(answer)
                continue
            if res & H.P_END:
                break
        raise AssertionError(f"{name}: the duel never produced {case['frame_types']}")
    finally:
        duel.close()


def run_case(name: str) -> dict:
    """The A/B/C arms of one named duel, with the raw-equality and row checks."""
    case = CASES[name]
    a = run_arm(name, ORACLE, paired=False)
    b = run_arm(name, METADATA, paired=False)
    c = run_arm(name, METADATA, paired=True)
    if not (a["raw"] == b["raw"] == c["raw"]):
        raise AssertionError(
            f"{name}: raw bytes differ between arms: A={a['raw'].hex()} B={b['raw'].hex()} C={c['raw'].hex()}")
    if a["process_size"] != len(a["raw"]) or c["process_size"] != len(c["raw"]):
        raise AssertionError(f"{name}: an arm's raw length differs from its process size")
    if c["rows"] != case["rows"]:
        raise AssertionError(f"{name}: paired rows {c['rows']} != hand table {case['rows']}")
    return {"A": a, "B": b, "C": c, "raw_hex": c["raw"].hex(), "rows": c["rows"]}


def run_cases() -> dict[str, dict]:
    """Every named arm; a zero-row or differing arm is an error, never a skip."""
    out = {}
    for name in CASES:
        out[name] = run_case(name)
    return out
