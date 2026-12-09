"""Root reshuffle + core-RNG reseed of honest-search worlds (`Determinizer(root_reshuffle=True)`).

The leak (docs/briefs/wsp-reshuffle-report.md): a world keeps the true deck order (`shuffle=False` + the
slot permutation only changes which hidden code sits on a slot), so a card `me` once saw draws at the true
time in every world, and the core RNG at the root is the true state, so the first coin flip / dice /
effect shuffle is the true outcome in every world. With `root_reshuffle` a world gets its own deck order
and RNG state, carried in the world tuple so every branch rebuilds it.
"""

import random

import numpy as np

from decklight.engine import constants as C
from decklight.engine.cpp_env import CppEnv
from decklight.engine.duel import DuelConfig
from decklight.search.determinize import (
    Determinizer,
    SeenTracker,
    apply_root_seed,
    key_rank_of_choice,
    obs_equal,
)


def _cfg(decks, seed):
    names = sorted(decks)
    return DuelConfig(decks[names[0]], decks[names[1]], seed=seed)


def _deck_order(env):
    """{(player, cardid): sequence} of the cards now in each DECK: the world's draw order."""
    t = env.cards()
    return {(int(t["player"][i]), int(t["cardid"][i])): int(t["sequence"][i])
            for i in range(len(t["code"])) if int(t["location"][i]) == C.LOCATION_DECK}


def _deck_codes(env):
    """Multiset {(player, code): n} of the cards now in each DECK (must not change under a permutation)."""
    out: dict[tuple[int, int], int] = {}
    t = env.cards()
    for i in range(len(t["code"])):
        if int(t["location"][i]) == C.LOCATION_DECK:
            k = (int(t["player"][i]), int(t["code"][i]))
            out[k] = out.get(k, 0) + 1
    return out


def _replay(engine, cfg, prefix):
    env = CppEnv(engine, cfg, True)
    obs = env.reset()
    for c in prefix:
        obs = env.step(c)
    return env, obs


def _decision_points(engine, cfg, seed, n=10):
    """(prefix, prefix_keys, me, root_obs, seen[me]) at turn>=2 decisions of a random game."""
    rng = random.Random(seed)
    env = CppEnv(engine, cfg, True)
    obs = env.reset()
    trackers = {0: SeenTracker(0), 1: SeenTracker(1)}
    for t in trackers.values():
        t.update(env)
    keys: list = []
    pts = []
    while obs is not None and len(env.choices) < 400 and len(pts) < n:
        if int(obs["global"][2]) >= 2:
            me = int(env.player)
            pts.append((list(env.choices), list(keys), me, obs, set(trackers[me].seen)))
        legal = np.flatnonzero(obs["action_mask"]).tolist()
        c = rng.choice(legal)
        keys.append(key_rank_of_choice(obs, int(c)))
        obs = env.step(c)
        for t in trackers.values():
            t.update(env)
    return pts


def test_shuffle_decks_permutes_the_deck_order(engine, decks):
    """shuffle_decks keeps the deck's cards, changes their order, and is deterministic in the seed."""
    cfg = _cfg(decks, 77)
    env, obs = _replay(engine, cfg, [])
    assert obs is not None
    before, codes = _deck_order(env), _deck_codes(env)
    shuffled, _ = _replay(engine, cfg, [])
    shuffled.shuffle_decks(1234)
    after, codes2 = _deck_order(shuffled), _deck_codes(shuffled)
    assert after.keys() == before.keys(), "shuffle_decks changed which cards are in the decks"
    assert codes2 == codes, "shuffle_decks changed the deck's card multiset"
    assert after != before, "shuffle_decks did not change the deck order"

    again, _ = _replay(engine, cfg, [])
    again.shuffle_decks(1234)
    assert _deck_order(again) == after, "shuffle_decks is not deterministic in the seed"
    other, _ = _replay(engine, cfg, [])
    other.shuffle_decks(1235)
    assert _deck_order(other) != after, "two seeds gave the same deck order"

    with np.testing.assert_raises(RuntimeError):  # a silent no-op would give the world the true order
        CppEnv(engine, cfg, True).shuffle_decks(1)


def test_root_reshuffle_off_is_previous_behaviour(engine, decks):
    """Default and `root_reshuffle=False` are bit-identical (same draws, worlds, rng state) and leave the
    world's deck order equal to the true game's."""
    cfg = _cfg(decks, 21)
    pts = _decision_points(engine, cfg, seed=100, n=6)
    assert pts, "no decision point"
    prefix, pkeys, me, root_obs, seen = pts[0]

    def run(**kw):
        return Determinizer(engine, cfg, True, me, prefix, seen, root_obs, random.Random("off"),
                            prefix_keys=pkeys, tries=8, keep_env=True, **kw)

    d_def, d_off = run(), run(root_reshuffle=False)
    got_def = [d_def.sample() for _ in range(2)]
    got_off = [d_off.sample() for _ in range(2)]
    assert d_def.rng.getstate() == d_off.rng.getstate()
    assert (d_def.proposals, d_def.accepted, d_def.reasons) == (d_off.proposals, d_off.accepted, d_off.reasons)
    true_env, _ = _replay(engine, cfg, prefix)
    true_order = _deck_order(true_env)
    for a, b in zip(got_def, got_off, strict=True):
        assert (a is None) == (b is None)
        if a is None:
            continue
        assert len(a) == 3 and len(b) == 3, "flag off keeps the old (world, resolved, env) shape"
        world_a, resolved_a, env_a = a
        world_b, resolved_b, env_b = b
        assert list(world_a.deck0.main) == list(world_b.deck0.main)
        assert list(world_a.deck1.main) == list(world_b.deck1.main)
        assert resolved_a == resolved_b
        # no reshuffle: the accepted world's deck order is the true game's
        assert _deck_order(env_a) == true_order
        assert _deck_order(env_b) == true_order


def test_root_reshuffle_randomises_accepted_worlds_deck_order(engine, decks):
    """With the flag on, an accepted world's deck cardid->sequence map differs from the true game's at the same
    point in most worlds, while the decks hold the same physical cards (a permutation: nothing added or lost)."""
    n_acc = n_diff = 0
    for gi, s in enumerate((21, 22)):
        cfg = _cfg(decks, s)
        for prefix, pkeys, me, root_obs, seen in _decision_points(engine, cfg, seed=200 + gi, n=8):
            if n_acc >= 6:
                break
            det = Determinizer(engine, cfg, True, me, prefix, seen, root_obs,
                               random.Random(f"on:{gi}:{n_acc}"), prefix_keys=pkeys, tries=8,
                               keep_env=True, root_reshuffle=True)
            for _ in range(2):
                got = det.sample()
                if got is None:
                    continue
                world, env = got[0], got[2]
                assert len(got) == 4 and isinstance(got[3], int), "the root seed travels in the world tuple"
                # the world is a permutation of the true decks: the same physical cards, a new order
                true_order = _deck_order(_replay(engine, cfg, prefix)[0])
                assert _deck_order(env).keys() == true_order.keys()
                assert sorted(world.deck0.main) == sorted(cfg.main_of(0))
                assert sorted(world.deck1.main) == sorted(cfg.main_of(1))
                n_acc += 1
                n_diff += _deck_order(env) != true_order
        if n_acc >= 6:
            break
    assert n_acc >= 6, f"only {n_acc} accepted worlds"
    assert n_diff / n_acc > 0.5, f"only {n_diff}/{n_acc} worlds changed the deck order"


def test_root_reshuffle_does_not_change_which_proposals_are_accepted(engine, decks):
    """For the same proposal, acceptance and resolution are identical with and without the root seed: the
    reshuffle runs after the root check, so only the proposal stream (shifted by the extra draw) can move
    the skip/accept rate, never the check itself."""
    cfg = _cfg(decks, 44)
    checked = 0
    for prefix, pkeys, me, root_obs, seen in _decision_points(engine, cfg, seed=400, n=3):
        det = Determinizer(engine, cfg, True, me, prefix, seen, root_obs, random.Random("check"),
                           prefix_keys=pkeys, tries=8, root_reshuffle=True)
        for _ in range(6):
            mains = det._propose_mains()  # the proposal is what this test holds fixed
            if mains is None:
                continue
            ok_off, r_off, _, res_off, _, _, sh_off = det._check_proposal(dict(mains))
            with_seed = dict(mains)
            with_seed["sh"] = det.rng.getrandbits(64)
            ok_on, r_on, _, res_on, _, _, sh_on = det._check_proposal(with_seed)
            assert (ok_off, r_off, res_off) == (ok_on, r_on, res_on), "the root reshuffle moved the root check"
            assert sh_off is None  # no seed without the flag
            assert isinstance(sh_on, int) == ok_on  # the seed rides with an accepted world
            checked += 1
    assert checked >= 3, "no proposal checked"


def test_sample_many_matches_sample_with_root_reshuffle(engine, decks):
    """`sample_many` (parallel proposal checks) stays bit-identical to `[sample(), ...]` with the flag on:
    the per-proposal seed is drawn in the proposal loop and the rng is rewound to after it."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = _cfg(decks, 55)
    for prefix, pkeys, me, root_obs, seen in _decision_points(engine, cfg, seed=500, n=3)[:2]:
        def make(prefix=prefix, pkeys=pkeys, me=me, root_obs=root_obs, seen=seen):
            return Determinizer(engine, cfg, True, me, prefix, seen, root_obs, random.Random("many"),
                                prefix_keys=pkeys, tries=6, keep_env=True, root_reshuffle=True)

        seq, par = make(), make()
        one = [seq.sample() for _ in range(3)]
        with ThreadPoolExecutor(2) as pool:
            many = par.sample_many(3, pool)
        assert seq.rng.getstate() == par.rng.getstate()
        assert (seq.proposals, seq.accepted, seq.reasons) == (par.proposals, par.accepted, par.reasons)
        assert len(one) == len(many)
        for a, b in zip(one, many, strict=True):
            assert (a is None) == (b is None)
            if a is None:
                continue
            assert a[3] == b[3] and a[1] == b[1]
            assert list(a[0].deck0.main) == list(b[0].deck0.main)
            assert list(a[0].deck1.main) == list(b[0].deck1.main)


def test_root_reshuffle_branches_rebuild_identically(engine, decks):
    """A branch rebuilt from (world config, resolved prefix) + the same root seed is identical to the world
    env, and two branches of one world roll out identically (determinism of the rollouts)."""
    cfg = _cfg(decks, 33)
    world = None
    for prefix, pkeys, me, root_obs, seen in _decision_points(engine, cfg, seed=300, n=6):
        det = Determinizer(engine, cfg, True, me, prefix, seen, root_obs, random.Random("clone"),
                           prefix_keys=pkeys, tries=8, keep_env=True, root_reshuffle=True)
        got = det.sample()
        if got is not None:
            world = got
            break
    assert world is not None, "no accepted world"
    wcfg, resolved, wenv, sh = world
    branches = []
    for _ in range(2):  # window.py `_branch_envs` on a world carrying a root seed
        e, _ = _replay(engine, wcfg, resolved)
        apply_root_seed(e, sh)
        branches.append(e)
    for b in branches:
        assert _deck_order(b) == _deck_order(wenv), "a rebuilt branch lost the world's deck order"
    root_obs = _replay(engine, wcfg, resolved)[1]
    rng = random.Random(5)
    obs_cur = root_obs
    for i in range(12):
        if obs_cur is None:
            break
        legal = np.flatnonzero(obs_cur["action_mask"]).tolist()
        c = legal[rng.randrange(len(legal))]
        obs_cur = branches[0].step(c)
        assert obs_equal(obs_cur, branches[1].step(c)), f"branches differ at step {i}"
        assert obs_equal(obs_cur, wenv.step(c)), f"world and its branches differ at step {i}"
        assert _deck_order(branches[0]) == _deck_order(branches[1]) == _deck_order(wenv)
