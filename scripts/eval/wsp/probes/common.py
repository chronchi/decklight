"""Shared definitions for the tw40 opponent-information probes (Track C, agent `probes`)."""

from __future__ import annotations

import math

# Public/count features: everything a client knows without the opponent's hidden identities. The two `prior_*`
# columns are the hypergeometric P(at least one copy in the hidden hand) from the opponent's list count.
BASE_NAMES = [
    "turn", "own_turn", "phase_idx", "chain", "msg",
    "my_lp", "opp_lp",
    "my_deck", "my_hand", "my_mzone", "my_szone", "my_grave", "my_removed", "my_extra",
    "opp_deck", "opp_hand", "opp_mzone", "opp_szone", "opp_grave", "opp_removed", "opp_extra",
    "opp_hidden_hand", "opp_known_hand", "opp_known_handtraps", "my_mzone_obs", "opp_mzone_obs", "opp_facedown_st",
    "my_atk", "opp_monsters",
    "list_handtraps", "list_quickplay", "list_traps", "prior_handtrap", "prior_quickplay",
]  # fmt: skip

LABELS = ["L1", "L1h", "L2", "L2s", "L3", "L3h", "L4a", "L4b"]


def combo(n: int, k: int) -> float:
    if k < 0 or n < 0 or k > n:
        return 0.0
    return math.comb(n, k)


def hyper_at_least_one(n_pool: int, n_hits: int, k: int) -> float:
    """P(>= 1 hit in k draws without replacement from n_pool containing n_hits)."""
    if k <= 0 or n_hits <= 0 or n_pool <= 0:
        return 0.0
    return 1.0 - combo(n_pool - n_hits, k) / combo(n_pool, k)
