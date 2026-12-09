"""The MyCard held-out games (user, 2026-11-17: "20% of the data should be held out and never used for training,
that's very important").

A game is held out when the md5 of its replay file name falls in the lowest 20% (stable across runs, machines and
selections; no list to lose). Every training path (BC, PPO opponents, value, decklists used for training) must drop
these games; only final evaluation reads them. `assert_trainable` is the loud check for builders.
"""

from __future__ import annotations

import hashlib

HELDOUT_FRAC = 0.2
S2_EVAL_SALT = b"mycard-s2-v4"


def is_heldout(name: str) -> bool:
    """`name` is the replay file name as in the archive (e.g. "000123.yrp")."""
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 1000 < int(HELDOUT_FRAC * 1000)


def assert_trainable(names) -> None:
    bad = [n for n in names if is_heldout(n)]
    if bad:
        raise SystemExit(f"ALERT mycard split: {len(bad)} held-out games in training input (e.g. {bad[:3]}); "
                         "they are reserved for final evaluation: rebuild the selection")


def is_s2_eval(name: str) -> bool:
    """The v4 internal 25% S2 split, applied after excluding the BC holdout."""
    digest = hashlib.blake2b(name.encode(), digest_size=8, person=S2_EVAL_SALT).digest()
    return int.from_bytes(digest, "big") < 2**62
