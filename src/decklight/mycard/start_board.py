"""Shared snapshot for MyCard S2 start reconstruction and paired replay checks."""

import hashlib
import json
from collections import Counter

import numpy as np

from decklight.engine import constants as C
from decklight.engine.obs import LOC_ID


def position_class(loc: int, pos: int) -> int | str:
    """Battle position in both engines' terms (a face-down S/T is `down` in ours and in MyCard's)."""
    pos = int(pos)
    if loc == C.LOCATION_SZONE:
        return "up" if pos & C.POS_FACEUP else "down"
    for bit in (C.POS_FACEUP_ATTACK, C.POS_FACEDOWN_DEFENSE, C.POS_FACEUP_DEFENSE, C.POS_FACEDOWN_ATTACK):
        if pos & bit:
            return int(bit)
    return pos


def field_arrays(env) -> dict:
    return {k: np.asarray(v) for k, v in env.cards().items()}


def board_snapshot(env) -> dict:
    """Our engine's board in `_board_core`'s shape (all cards but the decks' contents)."""
    c = field_arrays(env)
    out = {}
    for p in (0, 1):
        sel = (c["player"] == p)
        def rows(loc, sel=sel):
            return [(int(s), int(code), int(pos)) for l, s, code, pos in
                    zip(c["location"][sel], c["sequence"][sel], c["code"][sel], c["position"][sel]) if l == loc]
        out[p] = {
            "mzone": {s: (code, position_class(C.LOCATION_MZONE, pos)) for s, code, pos in rows(C.LOCATION_MZONE)},
            "szone": {s: (code, position_class(C.LOCATION_SZONE, pos)) for s, code, pos in rows(C.LOCATION_SZONE)},
            "gy": Counter(code for _, code, _ in rows(C.LOCATION_GRAVE)),
            "rem": Counter(code for _, code, _ in rows(C.LOCATION_REMOVED)),
            "hand": Counter(code for _, code, _ in rows(C.LOCATION_HAND)),
            "deck": len(rows(C.LOCATION_DECK)),
        }  # fmt: skip
    return out


def cut_details(env):
    """Read each seat's own rows so its face-down monsters have stats too."""
    cut = {}
    for seat in (0, 1):
        obs = env.observe_as(seat)
        rows = [row for row in obs["cards"][obs["card_mask"].astype(bool)] if row[3] == 0]
        materials = {}
        for row in rows:
            if row[1] == LOC_ID[C.LOCATION_OVERLAY]:
                materials.setdefault(int(row[2]) - 1, []).append(int(row[0]))
        grave = sorted((int(row[2]), int(row[0])) for row in rows if row[1] == LOC_ID[C.LOCATION_GRAVE])
        cut[seat] = {
            "lp": int(obs["global"][0]),
            "monster_stats": {int(row[2]) - 1: (int(row[14]), int(row[15]))
                              for row in rows if row[1] == LOC_ID[C.LOCATION_MZONE]},
            "materials": {seq: tuple(codes) for seq, codes in materials.items()},
            "grave_order": tuple(code for _, code in grave),
        }
    return cut


def board_fingerprint(board, cut):
    data = json.dumps({"board": board, "cut": cut}, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()
