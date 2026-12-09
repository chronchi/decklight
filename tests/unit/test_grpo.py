"""GRPO: grouped advantages over turn windows and the C++ grouped start plan.

The batch tests are pure numpy (no engine); the VecEnv test pins two slots to one planned start
and checks they stay identical decision for decision (it skips when the core/extension is missing,
like the other engine tests).
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from decklight.decks import load_ydk
from decklight.rl.ppo import SlotStore
from decklight.rl.rollout import _groups_ready

# The C++ extension (and its core) may not be built: skip this module like the other engine tests.
_cpp_env = pytest.importorskip("decklight.engine.cpp_env")
VecEnv = _cpp_env.VecEnv
fresh_start = _cpp_env.fresh_start

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "decks"

_MOD = None


def _train_rl_mod():
    global _MOD
    if _MOD is None:
        p = Path(__file__).resolve().parents[2] / "scripts/train/train_rl.py"
        spec = importlib.util.spec_from_file_location("train_rl_grpo_mod", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MOD = mod
    return _MOD


def _synthetic_batch():
    """One complete group of 4 per seat plus a partial group and a flat turn.

    Layout: capacity 200; trajectory j owns slots [2j, 2j+1] (turn 1, turn 2). Boundary slots
    live at 1000+ so they are never trajectories.
    """
    finished, fin_bound, fin_group, step_rewards = [], [], [], []
    vb = {}
    turns = np.zeros(200, np.int64)

    def add(j, gid, r1, r2, rew, sr1=0.0):
        slots = [2 * j, 2 * j + 1]
        turns[slots] = [1, 2]
        b1, b2 = 1000 + 2 * j, 1001 + 2 * j
        vb[b1], vb[b2] = r1, r2
        finished.append((slots, rew))
        fin_bound.append([(b1, 1), (b2, 1)])
        fin_group.append(gid)
        step_rewards.append(np.array([sr1, 0.0], np.float32))

    # group 0, seat 0: turn 1 has signal, turn 2 is flat; one repeat penalty on the first
    for j, (r1, rew) in enumerate(zip([0.0, 1.0, 2.0, 3.0], [1.0, -1.0, 1.0, -1.0])):
        add(j, 2 * 0 + 0, r1, 0.5, rew, sr1=-0.05 if j == 0 else 0.0)
    # group 0, seat 1: far-away R values; a shared group key would swamp seat 0
    for j, r1 in enumerate([100.0, 101.0, 102.0, 103.0], start=4):
        add(j, 2 * 0 + 1, r1, 0.5, 1.0 if j % 2 else -1.0)
    # group 1, seat 0: only 3 of 4 members finished -> partial, dropped
    for j, r1 in enumerate([7.0, 8.0, 9.0], start=8):
        add(j, 2 * 1 + 0, r1, 0.2, 1.0)
    # group 2, seat 0: complete, a different scale (no global re-normalisation)
    for j, r1 in enumerate([10.0, 20.0, 30.0, 40.0], start=11):
        add(j, 2 * 2 + 0, r1, r1, 1.0 if j % 2 else -1.0)

    store = SlotStore(200, {"global": np.zeros((1, 24), np.float32)})
    store.obs["global"][:, 2] = turns
    return store, finished, fin_bound, fin_group, vb, step_rewards


def _expected_z(values):
    v = np.asarray(values, np.float64)
    return (v - v.mean()) / v.std()


def test_grpo_separates_seat_turn_and_drops_partial_groups():
    tr = _train_rl_mod()
    store, finished, fin_bound, fin_group, vb, sr = _synthetic_batch()
    stats = {}
    slots, _adv, ret, adv_n = tr.grpo_batch(
        store, finished, fin_bound, fin_group, vb, 1, 2, stats,
        step_rewards=sr, min_std=0.02, group_size=4)

    by_slot = {int(s): float(a) for s, a in zip(slots, adv_n)}
    # group 0 seat 0 turn 1: R = values with the first trajectory's repeat penalty subtracted
    r0 = np.array([0.0 - 0.05, 1.0, 2.0, 3.0])
    z0 = _expected_z(r0)
    for k, j in enumerate(range(4)):
        assert by_slot[2 * j] == pytest.approx(float(z0[k]), abs=1e-5)
        assert ret[np.flatnonzero(slots == 2 * j)[0]] == pytest.approx(float(r0[k]), abs=1e-5)
    # seat 1 is its own group: its z is not pulled by seat 0's values
    z1 = _expected_z([100.0, 101.0, 102.0, 103.0])
    for k, j in enumerate(range(4, 8)):
        assert by_slot[2 * j] == pytest.approx(float(z1[k]), abs=1e-5)
    # turn 2 of group 0 is flat (all 0.5): no samples
    assert all(2 * j + 1 not in by_slot for j in range(8))
    # partial group 1 (3 of 4) is dropped entirely
    assert all(2 * j not in by_slot and 2 * j + 1 not in by_slot for j in range(8, 11))
    assert stats["grpo_groups"] == 6  # g0s0 t1, g0s1 t1, g2s0 t1, plus their flat t2s
    assert stats["grpo_flat_groups"] == 2  # g0 seat 0 and seat 1 turn 2
    assert stats["grpo_partial_groups"] == 1
    assert stats["grpo_ungrouped"] == 0
    assert stats["grpo_distinct_starts"] == 2  # groups 0 and 2 (group 1 stayed partial)


def test_grpo_no_global_renormalisation_and_z_bounded():
    tr = _train_rl_mod()
    store, finished, fin_bound, fin_group, vb, sr = _synthetic_batch()
    _slots, adv, _ret, adv_n = tr.grpo_batch(
        store, finished, fin_bound, fin_group, vb, 1, 2, {}, step_rewards=sr, group_size=4)
    # per-group z-scores are exactly what a global re-normaliser would destroy
    assert np.array_equal(adv, adv_n)
    # group 0 and group 2 have different raw spreads; each key's own z still has unit std, so a
    # global re-normalisation (which would rescale each group by the between-group spread) did not run.
    assert np.isclose(float(adv_n[0:4].std()), 1.0, atol=1e-5)    # group 0 seat 0, raw spread 1
    assert np.isclose(float(adv_n[8:12].std()), 1.0, atol=1e-5)   # group 2 seat 0, raw spread 10
    assert float(np.max(np.abs(adv_n))) <= np.sqrt(4 - 1) + 1e-5


def test_grpo_ungrouped_trajectories_raise():
    tr = _train_rl_mod()
    store, finished, fin_bound, fin_group, vb, sr = _synthetic_batch()
    fin_group = list(fin_group)
    fin_group[0] = -1
    with pytest.raises(RuntimeError, match="no group id"):
        tr.grpo_batch(store, finished, fin_bound, fin_group, vb, 1, 2, {},
                      step_rewards=sr, group_size=4)


def test_build_start_plan_repeats_groups_and_mixes_categories():
    tr = _train_rl_mod()
    rng = np.random.default_rng(0)
    plan = tr.build_start_plan(4, 6, n_episodes=40, group_size=4, dags_p=0.5, rng=rng)
    assert len(plan) == (40 // 4) * 4
    # each block of G is one start repeated G times
    for k in range(0, len(plan), 4):
        assert len(set(plan[k:k + 4])) == 1
    ids = [plan[k] for k in range(0, len(plan), 4)]
    assert all(0 <= i < 10 for i in ids)
    # both categories present over this many groups
    assert any(i < 4 for i in ids) and any(i >= 4 for i in ids)


def _decks():
    return [load_ydk(p) for p in sorted(FIXTURES.glob("*.ydk"))]


def _rec(gid, slots, rew=0.0, bound=None, sr=None, vb=None):
    return {"slots": list(slots), "rew": float(rew),
            "bound": [(-1, 0), (-1, 0)] if bound is None else list(bound),
            "gid": int(gid), "sr": sr, "vb": {} if vb is None else dict(vb)}


class _Slots:
    """Tiny slot allocator that fails on a double release and counts leaks."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.free = list(range(capacity))
        self.held = set()
        self.released = set()

    def take(self, n):
        out = [self.free.pop() for _ in range(n)]
        self.held.update(out)
        return out

    def release(self, slots):
        for s in slots:
            assert s in self.held, f"released slot {s} twice or never allocated"
            assert s not in self.released, f"slot {s} released twice"
            self.held.remove(s)
            self.released.add(s)
            self.free.append(s)


def test_collect_group_ready_counts_current_and_pending():
    # min_complete=0 is the ordinary stop rule
    assert _groups_ready([], {}, 3, 0)
    # two of three members this collect: not ready
    assert not _groups_ready([0, 0], {}, 3, 1)
    # a pending member fills the group
    assert _groups_ready([0], {0: 2}, 3, 1)
    # two different keys incomplete together do not make one complete key
    assert not _groups_ready([0, 0, 2, 2], {}, 4, 1)
    assert _groups_ready([0, 0, 2, 2], {0: 2}, 4, 1)


def test_grpo_pending_holds_until_complete_then_uses_once():
    tr = _train_rl_mod()
    pend = tr.GrpoPendingGroups(max_age=4, group_size=3)

    used1, exp1, s1 = pend.add([_rec(0, [0, 1])], 1)
    assert used1 == [] and exp1 == []
    assert s1["grpo_pending_traj"] == 1 and s1["grpo_pending_groups"] == 1
    used2, exp2, s2 = pend.add([_rec(0, [2, 3])], 2)
    assert used2 == [] and exp2 == [] and s2["grpo_pending_traj"] == 2
    used3, exp3, s3 = pend.add([_rec(0, [4, 5])], 3)
    assert exp3 == []
    assert len(used3) == 3 and {rec["slots"][0] for rec in used3} == {0, 2, 4}
    assert s3["grpo_pending_traj"] == 0 and s3["grpo_pending_groups"] == 0
    assert s3["grpo_mean_age"] == pytest.approx((2 + 1 + 0) / 3, abs=1e-4)
    # a later collect cannot use the same trajectories again
    used4, exp4, _s4 = pend.add([], 4)
    assert used4 == [] and exp4 == []
    # the two seats are independent keys: seat 1 does not complete seat 0's group
    assert pend.counts() == {}
    pend.add([_rec(1, [6, 7])], 5)
    assert pend.counts() == {1: 1}


def test_grpo_pending_expires_past_max_age():
    tr = _train_rl_mod()
    pend = tr.GrpoPendingGroups(max_age=2, group_size=3)
    pend.add([_rec(0, [0, 1])], 1)
    _u, exp, _s = pend.add([_rec(0, [2, 3])], 2)
    assert exp == []                     # oldest member age 1
    _u, exp, s = pend.add([], 3)         # oldest member age 2: not older than max_age
    assert exp == [] and s["grpo_pending_traj"] == 2
    used, exp, s = pend.add([], 4)       # oldest member age 3 > 2
    assert used == [] and len(exp) == 2
    assert s["grpo_expired_groups"] == 1
    assert s["grpo_partial_groups"] == 1
    assert s["grpo_pending_traj"] == 0 and s["grpo_pending_groups"] == 0
    # expired once; nothing left to release or reuse
    used, exp, _s = pend.add([], 5)
    assert used == [] and exp == []
    # a key that will expire this collect is not offered to the collector's wait rule
    pend2 = tr.GrpoPendingGroups(max_age=1, group_size=3)
    pend2.add([_rec(0, [0, 1])], 1)
    assert pend2.counts(2) == {0: 1}
    assert pend2.counts(3) == {}


def test_grpo_pending_releases_each_slot_once():
    tr = _train_rl_mod()
    slots = _Slots(12)
    pend = tr.GrpoPendingGroups(max_age=2, group_size=3)
    # gid 0 (plan group 0, seat 0): one member per collect, complete at collect 3 (oldest age 2).
    # gid 2 (plan group 1, seat 0): two members, then never a third: expires at collect 4.
    used_all, expired_all = [], []
    for it, gids in ((1, (0, 2)), (2, (0, 2)), (3, (0,)), (4, ())):
        recs = [_rec(gid, slots.take(2)) for gid in gids]
        used, expired, _s = pend.add(recs, it)
        for rec in used + expired:
            slots.release(rec["slots"])  # the train loop's single release point
        used_all += used
        expired_all += expired
        if it < 3:
            assert slots.released == set()  # held trajectories keep their slots
    assert len(used_all) == 3 and all(rec["gid"] == 0 for rec in used_all)
    assert len(expired_all) == 2 and all(rec["gid"] == 2 for rec in expired_all)
    assert len({tuple(rec["slots"]) for rec in used_all + expired_all}) == 5
    assert slots.held == set()
    assert len(slots.free) == slots.capacity  # nothing leaked and nothing double-freed


def test_start_plan_two_slots_one_start_stay_identical(engine):
    decks = _decks()
    start = fresh_start(decks[0], decks[1], seed=12345)
    vec = VecEnv(engine, decks, 2, 2, seed=7)
    vec.set_starts([start], 0.0, 99)
    vec.set_start_plan([0, 0], 2)
    vec.reset()
    assert np.asarray(vec.buf["group"][:2]).tolist() == [0, 0]
    keys = ("cards", "card_mask", "global", "chain", "chain_mask", "actions", "action_mask",
            "history", "history_mask", "hist_long", "hist_long_mask", "obs_history",
            "obs_history_mask", "card_known", "known_code", "priv_code", "player")
    steps = 0
    for _ in range(100):
        for k in keys:
            assert np.array_equal(vec.buf[k][0], vec.buf[k][1]), k
        if bool(vec.buf["done"][0]) or bool(vec.buf["done"][1]):
            assert bool(vec.buf["done"][0]) == bool(vec.buf["done"][1])
            assert int(vec.buf["winner"][0]) == int(vec.buf["winner"][1])
            break
        a = int(np.flatnonzero(vec.buf["action_mask"][0])[0])
        vec.step(np.array([a, a], np.int32))
        steps += 1
    assert steps > 0
