"""The h1 search's hold-out confirm rule (search/honest.decide), replayed on logged per-world rollout scores: used by
scripts/eval/wsp/search_budget.py (cheaper settings, offline) and scripts/eval/wsp/belief/train_heads.py (B4 labels)."""

from __future__ import annotations

import math


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    n = min(len(a), len(b))
    d = [x - y for x, y in zip(a[:n], b[:n], strict=False)]
    if n == 0:
        return 0.0, math.inf
    m = sum(d) / n
    if n < 2:
        return m, math.inf
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    return m, sd / math.sqrt(n)


def run_rule(samples: list[list[float]], pick: int, s0: int, step: int, s_max: int, z: float = 2.0,
             min_gap: float = 0.05, cands: list[int] | None = None, halve: bool = False,
             min_n_override: int = 0) -> tuple[int, int, str, float]:
    """(chosen index, rollouts consumed, status, z of the final gap). `cands`: candidate indices allowed (default all).
    `min_n_override`: an override needs at least this many paired worlds (early stopping only ends in "keep" before)."""
    live = list(range(len(samples))) if cands is None else list(cands)
    if pick not in live:
        live = [pick] + live
    s0 = min(s0, min(len(samples[j]) for j in live))
    used = s0 * len(live)
    if halve and len(live) > 2:  # (equal to the rule itself: escalation already keeps only pick and challenger)  # keep the pick and the best other by the pilot mean
        means = {j: sum(samples[j][:s0]) / s0 for j in live}
        best = max((j for j in live if j != pick), key=lambda j: (means[j], -j))
        live = [pick, best]
    n = s0
    while True:
        means = {j: sum(samples[j][:n]) / n for j in live}
        others = [j for j in live if j != pick]
        if not others:
            return pick, used, "keep", 0.0
        c = max(others, key=lambda j: (means[j], -j))
        m, se = paired(samples[c][:n], samples[pick][:n])
        zz = m / se if se > 0 and math.isfinite(se) else (math.inf if m > 0 else 0.0)
        if m <= 0:
            return pick, used, "keep", zz
        if m >= max(z * se, min_gap) and n >= min_n_override:
            return c, used, "override", zz
        nxt = min(n + step, s_max, len(samples[c]), len(samples[pick]))
        if nxt <= n:
            return pick, used, "undecided", zz
        used += 2 * (nxt - n)
        n = nxt
        live = [pick, c]
