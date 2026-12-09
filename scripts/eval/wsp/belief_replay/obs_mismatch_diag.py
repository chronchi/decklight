"""Which observation keys differ when an adopted belief world fails the public root check (obs_mismatch).

Runs belief_rate.py's main with `root_obs_equal_public` wrapped: on a mismatch it prints the differing keys and, per
array key, the first differing positions with both values. Same arguments as belief_rate.py.

    YGO_CORE=rust PYTHONPATH=src python -u scripts/eval/wsp/belief_replay/obs_mismatch_diag.py --games <arm> \
        --n-games 40 --n-decisions 120 --per-game 3 --tries 1 --adopt --rehydrate on --timeout 2 --out <json>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.eval.wsp.belief_replay import belief_rate  # noqa: E402

from decklight.search import belief_world, determinize  # noqa: E402
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

_orig = determinize.root_obs_equal_public


def _diff(a: dict, b: dict) -> list[str]:
    out = []
    for k in sorted(set(a) | set(b)):
        if k in determinize._PRIVATE_OBS_KEYS:  # noqa: SLF001
            continue
        va, vb = a.get(k), b.get(k)
        if isinstance(va, np.ndarray) and isinstance(vb, np.ndarray):
            if k == "actions" and va.shape == vb.shape:
                va, vb = va[:, determinize._CMP_COLS], vb[:, determinize._CMP_COLS]  # noqa: SLF001
            if va.shape != vb.shape:
                out.append(f"{k}: shape {va.shape} vs true {vb.shape}")
            elif not np.array_equal(va, vb):
                idx = np.argwhere(va != vb)[:4]
                cells = "; ".join(f"{tuple(int(x) for x in i)} {va[tuple(i)]} vs {vb[tuple(i)]}" for i in idx)
                rows = sorted({int(i[0]) for i in np.argwhere(va != vb)})
                out.append(f"{k}: rows {rows[:12]} | {cells}")
        elif va != vb:
            out.append(f"{k}: {va!r:.80} vs true {vb!r:.80}")
    return out


def _kind(a: dict, b: dict) -> str:
    """'order' when the visible cards are the same multiset once the sequence column (2) is ignored, else 'content'."""
    def rows(o):
        m = o["card_mask"].astype(bool)
        c = np.delete(o["cards"][m], [2, 20], axis=1)
        return sorted(map(tuple, c.tolist()))
    g = [k for k in ("global",) if not np.array_equal(a[k], b[k])]
    same = rows(a) == rows(b)
    return ("order" if same else "content") + (" +global" if g else "")


def _what(a: dict, b: dict) -> str:
    """The visible cards only the world has (+) and only the true game has (-), as (zone, side, code)."""
    from collections import Counter

    def cnt(o):
        m = o["card_mask"].astype(bool)
        return Counter((int(r[1]), int(r[3]), int(r[0])) for r in o["cards"][m] if r[0])
    wa, wb = cnt(a), cnt(b)
    return f"world+ {sorted((wa - wb).elements())} true+ {sorted((wb - wa).elements())} (zone id, side 0=me, code)"


def _wrapped(a, b):
    ok = _orig(a, b)
    if not ok and a is not None and b is not None:
        print(f"  MISMATCH [{_kind(a, b)}] " + " || ".join(_diff(a, b)), flush=True)
        print("    " + _what(a, b), flush=True)
    return ok


belief_world.root_obs_equal_public = _wrapped
_items = belief_world.BeliefAdopt.items


def _items_logged(self, req):
    out = _items(self, req)
    for m in out.get("misses") or ():
        print(f"  RESP_MISS viewer {req['viewer']} prompt {m['prompt']} player {m['player']} {m['msg']}: {m['error']} "
              f"raw {m['raw']} back {m.get('back', '')}", flush=True)
    return out


belief_world.BeliefAdopt.items = _items_logged

if __name__ == "__main__":
    sys.exit(belief_rate.main())
