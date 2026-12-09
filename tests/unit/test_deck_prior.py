"""Opponent-deck prior and hidden-code masking in the honest Determinizer (wsp plan E0)."""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from decklight.search.deck_prior import DeckPrior, PriorDeck, fill_codes

ROOT = Path(__file__).resolve().parents[2]
GAUNTLET = ROOT / "decks" / "gauntlet"


def _deck(name, main, extra=(), w=1.0):
    return PriorDeck(name, tuple(main), tuple(extra), w, Counter(tuple(main) + tuple(extra)))


def test_pick_conditions_on_seen_codes():
    a = _deck("a", [1] * 3 + [2] * 37)
    b = _deck("b", [3] * 3 + [4] * 37)
    p = DeckPrior([a, b])
    rng = random.Random(0)
    picks = Counter(p.pick(rng, seen_codes=[3, 3]).name for _ in range(400))
    assert picks["b"] > 390  # two unexplained copies cost eps^2 for "a"


def test_blind_ignores_seen_codes_and_exclusion_holds():
    a = _deck("a", [1] * 40)
    b = _deck("b", [3] * 40)
    p = DeckPrior([a, b], cond=False)
    rng = random.Random(0)
    picks = Counter(p.pick(rng, seen_codes=[3, 3, 3]).name for _ in range(400))
    assert 150 < picks["a"] < 250
    assert all(p.pick(rng, [], exclude={"b"}).name == "a" for _ in range(50))
    assert all(p.pick(rng, [], exclude_lists=[b.main]).name == "a" for _ in range(50))
    with pytest.raises(ValueError):
        p.pick(rng, [], exclude={"a", "b"})


def test_fill_codes_pads_from_fallback():
    rng = random.Random(0)
    assert sorted(fill_codes(rng, [1, 2], 2, [9])) == [1, 2]
    got = fill_codes(rng, [1], 3, [9])
    assert got[0] == 1 and got[1:] == [9, 9]
    assert fill_codes(rng, [], 1, []) is None


@pytest.mark.skipif(not GAUNTLET.exists(), reason="needs decks/gauntlet")
def test_prior_worlds_replay_and_never_use_the_true_list():
    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice

    eng = Engine()
    names = ("Labrynth", "Pachycephalo")
    cfg = DuelConfig(load_ydk(GAUNTLET / f"{names[0]}.ydk"), load_ydk(GAUNTLET / f"{names[1]}.ydk"), seed=9000)
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(0)
    tr.update(env)
    prefix, keys = [], []
    # play option 0 until seat 0 decides on turn 2 or later
    while obs is not None and not (int(env.player) == 0 and int(obs["global"][2]) >= 2) and len(prefix) < 400:
        keys.append(key_rank_of_choice(obs, 0))
        prefix.append(0)
        obs = env.step(0)
        tr.update(env)
    assert obs is not None and int(env.player) == 0
    prior = DeckPrior.from_dirs([GAUNTLET], known=eng.cards)
    true_opp = sorted(list(cfg.main_of(1)) + list(cfg.deck1.extra))
    for mask in (False, True):
        det = Determinizer(eng, cfg, True, 0, prefix, tr.seen, obs, random.Random(1), prefix_keys=keys, tries=64,
                           opp_prior=prior, prior_exclude=frozenset({names[1]}), mask_hidden_opp=mask)
        got = [det.sample() for _ in range(4)]
        worlds = [g for g in got if g is not None]
        # without the mask, exact keys of the opponent's hidden plays rarely replay in another list (real games:
        # ~1/3 of decisions get a world); with it, prior worlds must replay
        if mask:
            assert worlds, f"mask={mask}: no world accepted ({det.reasons})"
        for w, _ in worlds:
            assert sorted(list(w.deck1.main) + list(w.deck1.extra)) != true_opp
            assert list(w.deck0.main) != [] and len(w.deck1.main) == len(cfg.main_of(1))
        assert names[1] not in det.opp_prior.picks


@pytest.mark.skipif(not GAUNTLET.exists(), reason="needs decks/gauntlet")
def test_public_replay_accepts_and_compares_only_observable_history():
    """Public replay (wsp 2026-11-21): worlds align on `me`'s view; the full-history windows (which record the
    opponent's private prompts) are not compared, `obs_history` is."""
    import numpy as np

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import CppEnv
    from decklight.engine.duel import DuelConfig, Engine
    from decklight.search.determinize import Determinizer, SeenTracker, key_rank_of_choice, root_obs_equal_public

    eng = Engine()
    cfg = DuelConfig(load_ydk(GAUNTLET / "Labrynth.ydk"), load_ydk(GAUNTLET / "Pachycephalo.ydk"), seed=9000)
    env = CppEnv(eng, cfg, True)
    obs = env.reset()
    tr = SeenTracker(0)
    tr.update(env)
    prefix, keys = [], []
    while obs is not None and not (int(env.player) == 0 and int(obs["global"][2]) >= 2) and len(prefix) < 400:
        keys.append(key_rank_of_choice(obs, 0))
        prefix.append(0)
        obs = env.step(0)
        tr.update(env)
    assert obs is not None and int(env.player) == 0
    other = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in obs.items()}
    other["history"] = other["history"] + 1
    assert root_obs_equal_public(obs, other)
    other["obs_history"] = other["obs_history"] + 1
    assert not root_obs_equal_public(obs, other)
    det = Determinizer(eng, cfg, True, 0, prefix, tr.seen, obs, random.Random(1), prefix_keys=keys, tries=32,
                       public_replay=True)
    worlds = [w for w in (det.sample() for _ in range(4)) if w is not None]
    assert worlds, det.reasons
    for w, resolved in worlds:  # the resolved world prefix reaches `me`'s root decision with the same view
        e2 = CppEnv(eng, w, True)
        o2 = e2.reset()
        for c in resolved:
            o2 = e2.step(c)
        assert int(e2.player) == 0 and root_obs_equal_public(o2, obs)
