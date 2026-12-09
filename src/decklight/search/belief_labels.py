"""Belief labels from the actor's view (shared by scripts/train/build_belief_shards.py and scripts/eval/wsp/belief/train_heads.py):
which of the opponent's list cards are among its hidden cards, and the hypergeometric baseline a uniform determinizer
implies."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

MAX_CAND = 64
LOC_HAND, LOC_MZONE, LOC_SZONE, LOC_EXTRA = 2, 3, 4, 7


def hidden_rows(obs: dict) -> np.ndarray:
    """Opponent rows whose identity the actor does not know: hand / monster / spell-trap zones, no visible code, not
    remembered (card_known != 1)."""
    c = obs["cards"]
    known = obs.get("card_known")
    hid = obs["card_mask"] & (c[:, 3] == 1) & (c[:, 0] == 0) & np.isin(c[:, 1], (LOC_HAND, LOC_MZONE, LOC_SZONE))
    if known is not None:
        hid &= known != 1
    return hid


def seen_opponent_codes(obs: dict) -> Counter:
    """Opponent-owned cards the actor can identify now: visible rows owned by the opponent (outside the extra deck)
    plus remembered hidden cards (known_code where card_known == 1)."""
    c = obs["cards"]
    vis = obs["card_mask"] & (c[:, 0] > 0) & (c[:, 4] == 1) & (c[:, 1] != LOC_EXTRA)
    out = Counter(int(x) for x in c[vis, 0])
    known = obs.get("card_known")
    if known is not None:
        out.update(int(x) for x in obs["known_code"][known == 1] if x > 0)
    return out


def hypergeom_in(N: int, n_c: int, h: int) -> float:
    """P(at least one of n_c copies among h draws without replacement from N)."""
    if n_c <= 0 or h <= 0:
        return 0.0
    if h > N - n_c:
        return 1.0
    # 1 - C(N - n_c, h) / C(N, h), in logs
    lg = math.lgamma
    log_none = (lg(N - n_c + 1) - lg(N - n_c - h + 1)) - (lg(N + 1) - lg(N - h + 1))
    return 1.0 - math.exp(log_none)


def belief_target(obs: dict, opp_main: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """(cand, cand_n, y, base_p, n_hidden, n_unlabelled) for one state; cand padded to MAX_CAND."""
    lst = Counter(int(x) for x in opp_main if x)
    codes = sorted(lst)[:MAX_CAND]
    hid = hidden_rows(obs)
    h = int(hid.sum())
    truth = Counter(int(x) for x in obs["priv_code"][hid] if x > 0)
    seen = seen_opponent_codes(obs)
    pool = {c: max(0, lst[c] - seen.get(c, 0)) for c in codes}
    N = sum(pool.values())
    cand = np.zeros(MAX_CAND, np.int32)
    cand_n = np.zeros(MAX_CAND, np.int8)
    y = np.zeros(MAX_CAND, np.uint8)
    base = np.zeros(MAX_CAND, np.float32)
    for i, c in enumerate(codes):
        cand[i], cand_n[i] = c, min(lst[c], 127)
        y[i] = 1 if truth.get(c, 0) > 0 else 0
        base[i] = hypergeom_in(N, pool[c], h)
    unlabelled = sum(v for c, v in truth.items() if c not in pool)  # extra-deck / token / non-list hidden cards
    return cand, cand_n, y, base, h, unlabelled


ZONES = ("hand", "facedown")  # zone_target's output columns


def zone_target(obs: dict, opp_main: list[int], floating: list[int], maybe: list[int], kind_of) -> tuple:
    """Per-zone belief labels (B2 v2, NOTEBOOK 2026-11-21): for each code of the opponent's list, y[:, 0] = a copy is
    among its hidden hand cards, y[:, 1] = among its face-down field cards, and the uniform-determinizer baseline per
    zone. Client-faithful: `floating` codes (env.hand_floating: known to be in the hand, slot unknown) count as seen and
    fill hidden hand slots, so base[:, 0] = 1 for them (determined, not scored); face-down monster zones draw from the
    monster codes, spell/trap zones from the spell/trap codes (as the determinizer's kind constraint). `maybe` codes
    (env.hand_maybe) are an input (maybe_n), not a baseline change. kind_of(code) -> "monster" | "spell" | "other".
    The hand base ignores the monster-kind competition of face-down MZONE slots, so with h_mz > 0 it over-states a
    monster code's hand probability (the determinizer fills monster slots first; review F5, a known nit).
    Returns (cand, cand_n, maybe_n, y [K, 2], base [K, 2], n_unlabelled)."""
    c = obs["cards"]
    lst = Counter(int(x) for x in opp_main if x)
    codes = sorted(lst)[:MAX_CAND]
    hid = hidden_rows(obs)
    hand = hid & (c[:, 1] == LOC_HAND)
    mz = hid & (c[:, 1] == LOC_MZONE)
    sz = hid & (c[:, 1] == LOC_SZONE)
    pc = obs["priv_code"]
    t_hand = Counter(int(x) for x in pc[hand] if x > 0)
    t_fd = Counter(int(x) for x in pc[mz | sz] if x > 0)
    fl = Counter(int(x) for x in floating)
    seen = seen_opponent_codes(obs) + fl
    pool = {k: max(0, lst[k] - seen.get(k, 0)) for k in codes}
    kinds = {k: kind_of(k) for k in codes}
    n_all = sum(pool.values())
    n_mon = sum(v for k, v in pool.items() if kinds[k] == "monster")
    n_sp = sum(v for k, v in pool.items() if kinds[k] == "spell")
    h_hand = max(0, int(hand.sum()) - sum(fl.values()))
    h_mz, h_sz = int(mz.sum()), int(sz.sum())
    mb = Counter(int(x) for x in maybe)
    cand = np.zeros(MAX_CAND, np.int32)
    cand_n = np.zeros(MAX_CAND, np.int8)
    maybe_n = np.zeros(MAX_CAND, np.int8)
    y = np.zeros((MAX_CAND, 2), np.uint8)
    base = np.zeros((MAX_CAND, 2), np.float32)
    for i, k in enumerate(codes):
        cand[i], cand_n[i], maybe_n[i] = k, min(lst[k], 127), min(mb[k], 3)
        y[i, 0] = t_hand.get(k, 0) > 0
        y[i, 1] = t_fd.get(k, 0) > 0
        base[i, 0] = 1.0 if fl[k] > 0 else hypergeom_in(n_all, pool[k], h_hand)
        if kinds[k] == "monster":
            base[i, 1] = hypergeom_in(n_mon, pool[k], h_mz)
        elif kinds[k] == "spell":
            base[i, 1] = hypergeom_in(n_sp, pool[k], h_sz)
    unlabelled = sum(v for k, v in (t_hand + t_fd).items() if k not in pool)
    return cand, cand_n, maybe_n, y, base, unlabelled
