"""Exploiter-run helpers (docs/plans/2026-11-19-concession-league.md): fixed learner seat, medoid deck pick, turn-2 records."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from decklight.rl.rollout import Collector

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_draw_lseat_fixed_and_default():
    fixed = SimpleNamespace(learner_seat=1)
    assert Collector._draw_lseat(fixed, np.random.default_rng(0)) == 1
    assert Collector._draw_lseat(fixed, np.random.default_rng(0), 5).tolist() == [1] * 5
    # default: the same draws as before (rng.integers(0, 2[, n])), so old runs stay bit-identical
    free = SimpleNamespace(learner_seat=None)
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    assert Collector._draw_lseat(free, a, 6).tolist() == b.integers(0, 2, 6).tolist()
    assert Collector._draw_lseat(free, a) == b.integers(0, 2)


def test_deck_opps_stay_bound_after_focus_copies():
    from decklight.decks import Deck

    train_rl = _load("train_rl_bind", "scripts/train/train_rl.py")
    pool = [Deck((i,), (), (), "") for i in range(10)]
    foci = [Deck((5,), (), (), ""), Deck((7, 8), (), (), "")]
    pool.append(foci[1])  # the second focus list joined the pool through --deck-opps
    key = {((5,), ()): "x0040", ((7, 8), ()): "x0040"}
    assert train_rl.bind_deck_opps(pool, key) == {5: "x0040", 10: "x0040"}
    _train, idx, new_pool, _g = train_rl.apply_focus_deck(pool, [], foci, 0.4, 0)
    bound = train_rl.bind_deck_opps(new_pool, key)
    assert (
        set(bound) == idx and len(idx) == 6
    )  # 9 others, share 0.4 -> k = 6 copies, all bound; deck 5 left the pool region
