"""Turn-window PPO: GAE over one turn window with the human value at its boundary."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from decklight.rl.ppo import SlotStore, window_gae


def _train_rl_mod():
    p = Path(__file__).resolve().parents[2] / "scripts/train/train_rl.py"
    spec = importlib.util.spec_from_file_location("train_rl_turnwin_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _store(n: int) -> SlotStore:
    store = SlotStore(n, {"global": np.zeros((1, 24), np.float32)})
    return store


def test_window_gae_turn1_is_terminal_value_minus_value():
    values = np.array([0.1, 0.2, 0.3, 9.0, 9.0], np.float32)
    turns = np.array([1, 1, 1, 2, 3], np.int64)
    idx, adv, ret = window_gae(values, turns, 1, 1, 0.4, lam=1.0)
    assert idx.tolist() == [0, 1, 2]
    assert np.allclose(ret, 0.4)
    assert np.allclose(adv, 0.4 - values[:3])
    assert ret.dtype == np.float32 and adv.dtype == np.float32


def test_window_gae_turn2_single_sample():
    values = np.array([0.1, 0.2, 0.3, 9.0, 9.0], np.float32)
    turns = np.array([1, 1, 1, 2, 3], np.int64)
    idx, adv, ret = window_gae(values, turns, 2, 2, 0.4, lam=1.0)
    assert idx.tolist() == [3]
    assert np.allclose(ret, 0.4) and np.allclose(adv, 0.4 - 9.0)


def test_window_gae_no_sample_inside_is_empty():
    idx, adv, ret = window_gae(np.zeros(3, np.float32), np.array([1, 1, 1]), 3, 4, 0.0, 0.95)
    assert len(idx) == len(adv) == len(ret) == 0


def test_window_gae_non_monotone_turns_raise():
    with pytest.raises(ValueError):
        window_gae(np.zeros(3, np.float32), np.array([1, 2, 1]), 1, 1, 0.0, 0.95)


def test_per_turn_targets_stacks_one_segment_per_turn():
    tr = _train_rl_mod()
    values = np.array([0.1, 0.2, 0.3, 0.5, 9.0], np.float32)
    turns = np.array([1, 1, 2, 2, 3], np.int64)
    idx, adv, ret = tr.per_turn_targets(values, turns, 1, 2, [0.4, -0.2], lam=1.0)
    assert idx.tolist() == [0, 1, 2, 3]
    assert np.allclose(ret, [0.4, 0.4, -0.2, -0.2])
    assert np.allclose(adv, ret - values[idx])


def test_per_turn_targets_single_turn_is_window_gae():
    tr = _train_rl_mod()
    values = np.array([0.1, 0.2, 0.3, 9.0, 9.0], np.float32)
    turns = np.array([1, 1, 1, 2, 3], np.int64)
    idx, adv, ret = tr.per_turn_targets(values, turns, 1, 1, [0.4], lam=0.95)
    idx_w, adv_w, ret_w = window_gae(values, turns, 1, 1, 0.4, 0.95)
    assert idx.tolist() == idx_w.tolist()
    assert np.array_equal(adv, adv_w) and np.array_equal(ret, ret_w)


def test_per_turn_targets_skips_turns_without_samples():
    tr = _train_rl_mod()
    values = np.array([0.1, 0.2, 0.3], np.float32)
    turns = np.array([1, 1, 3], np.int64)  # no decision on turn 2
    idx, adv, ret = tr.per_turn_targets(values, turns, 1, 3, [0.4, 0.7, -0.2], lam=1.0)
    assert idx.tolist() == [0, 1, 2]
    assert np.allclose(ret, [0.4, 0.4, -0.2])
    assert np.allclose(adv, ret - values[idx])


def test_turn_window_batch_per_turn_metrics():
    tr = _train_rl_mod()
    store = _store(5)
    store.obs["global"][:, 2] = [1, 1, 2, 2, 3]
    store.value[:] = [0.1, 0.2, 0.3, 0.5, 9.0]
    stats: dict = {}
    # both turns read the same boundary slot (the first decision of turn 3)
    slots, _adv, ret, _ = tr.turn_window_batch(
        store, [([0, 1, 2, 3, 4], 1.0)], [[(4, 1), (4, 1)]], {4: 0.5},
        lam=1.0, lo=1, hi=2, stats=stats)
    assert slots.tolist() == [0, 1, 2, 3]
    assert np.allclose(ret, 0.5)
    assert stats["tw_traj"] == 1 and stats["tw_samples"] == 4
    assert stats["tw_boundary_share"] == 1.0 and stats["tw_terminal_mean"] == 0.5
    assert stats["tw_samples_t1"] == 2 and stats["tw_samples_t2"] == 2
    assert stats["tw_terminal_mean_t1"] == 0.5 and stats["tw_terminal_mean_t2"] == 0.5


def test_turn_window_batch_wrong_boundary_count_raises():
    tr = _train_rl_mod()
    store = _store(3)
    store.obs["global"][:, 2] = [1, 1, 2]
    with pytest.raises(RuntimeError):
        tr.turn_window_batch(store, [([0, 1, 2], 1.0)], [[(-1, 0)]], {}, lam=1.0, lo=1, hi=2)


def test_turn_boundaries_scan():
    import decklight.rl.rollout as ro

    assert ro.turn_boundaries([1, 1, 2, 3], [0, 2, 1, 3], 1, 2) == [2, 3]
    assert ro.turn_boundaries([1, 1, 2, 3], [0, 2, 1, 3], 1, 3) == [2, 3, -1]
    assert ro.turn_boundaries([], [], 1, 1) == [-1]
    # earliest in episode order wins, not the first stored sample
    assert ro.turn_boundaries([2, 2], [1, 0], 1, 1) == [1]


def test_turn_window_batch_uses_human_value_at_boundary():
    tr = _train_rl_mod()
    store = _store(4)
    store.obs["global"][:, 2] = [1, 1, 2, 3]
    store.value[:] = [0.1, 0.2, 0.3, 0.4]
    finished = [([0, 1, 2, 3], -1.0)]
    stats: dict = {}
    # boundary slot 2 is the other seat's (sign -1): terminal = -(+0.5) = -0.5
    slots, adv, ret, _adv_n = tr.turn_window_batch(
        store, finished, [[(2, -1)]], {2: 0.5}, lam=1.0, lo=1, hi=1, stats=stats)
    assert slots.tolist() == [0, 1]
    assert np.allclose(ret, -0.5)
    assert np.allclose(adv, -0.5 - np.array([0.1, 0.2], np.float32))
    assert stats["tw_traj"] == 1 and stats["tw_samples"] == 2
    assert stats["tw_boundary_share"] == 1.0 and stats["tw_vb_mean"] == 0.5
    assert stats["tw_terminal_mean"] == -0.5


def test_turn_window_batch_falls_back_to_reward_without_boundary():
    tr = _train_rl_mod()
    store = _store(3)
    store.obs["global"][:, 2] = [1, 1, 2]
    store.value[:] = [0.2, 0.2, 0.2]
    finished = [([0, 1, 2], 1.0), ([0, 1, 2], 1.0)]
    stats: dict = {}
    slots, _adv, ret, _ = tr.turn_window_batch(
        store, finished, [[(-1, 0)], [(-1, 0)]], {}, lam=1.0, lo=1, hi=1, stats=stats)
    assert slots.tolist() == [0, 1, 0, 1]
    assert np.allclose(ret, 1.0)
    assert stats["tw_traj"] == 2 and stats["tw_boundary_share"] == 0.0
    # a window past every decision trains nothing (the caller fails loud on this)
    slots2, adv2, _, _ = tr.turn_window_batch(
        store, finished[:1], [[(-1, 0)]], {}, lam=1.0, lo=3, hi=3)
    assert len(slots2) == len(adv2) == 0


def test_turn_window_collector_boundary_and_batch(engine):
    """End to end: Collector records the boundary, and the window keeps only in-window samples."""
    import torch

    from decklight.decks import load_ydk
    from decklight.engine.cpp_env import VecEnv
    from decklight.model.policy import PolicyNet
    from decklight.rl.ppo import OBS_KEYS, SlotStore, gather
    from decklight.rl.rollout import Collector

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "decks"
    decks = [load_ydk(p) for p in sorted(fixtures.glob("*.ydk"))]
    codes = sorted({c for d in decks for c in list(d.main) + list(d.extra)} - {0})
    rng = np.random.default_rng(0)
    n = len(codes)
    emb = {"codes": np.array(codes), "card": rng.normal(size=(n, 8)).astype(np.float32),
           "effects": rng.normal(size=(n, 2, 8)).astype(np.float32), "n_effects": np.ones(n, np.int64)}  # fmt: skip
    net = PolicyNet(emb, d=16, layers=1, heads=2, dropout=0.0, value=True).eval()
    dev = torch.device("cpu")
    tr = _train_rl_mod()
    for lo, hi in ((1, 1), (2, 2), (1, 2)):
        vec = VecEnv(engine, decks, 8, 2, seed=3)
        vec.set_max_decisions(60)
        store = SlotStore(8000, gather(vec.buf, np.arange(1), 0, False))
        col = Collector(vec, net, net, store, 0, False, dev, 0.0, -0.5, 2,
                        np.random.default_rng(0), "fp32", turn_window=(lo, hi))
        finished, st = col.collect(400)
        assert len(st["fin_bound"]) == len(finished) > 0
        turns = store.obs["global"][:, 2].astype(np.int64)
        for (s, _), entry in zip(finished, st["fin_bound"], strict=True):
            t = turns[np.asarray(s)]
            assert np.all(t[1:] >= t[:-1])  # the window is contiguous by construction
            assert len(entry) == hi - lo + 1  # one boundary per turn
            for k, (bslot, sign) in enumerate(entry):
                turn = lo + k
                if bslot >= 0:
                    assert turns[bslot] > turn
                    assert (sign == 1) == (bslot in s)  # same seat -> the value is seen from this side
                else:
                    assert sign == 0 and t.max() <= turn  # the game ended before any decision past it
        keys = [k for k in OBS_KEYS if k in store.obs]
        stats: dict = {}
        vb = tr.turn_boundary_values(store, st["fin_bound"], net, keys, dev)
        slots, adv, ret, adv_n = tr.turn_window_batch(
            store, finished, st["fin_bound"], vb, 0.95, lo, hi, stats)
        assert len(slots) == len(adv) == len(ret) == len(adv_n) == stats["tw_samples"] > 0
        assert ((turns[slots] >= lo) & (turns[slots] <= hi)).all()  # nothing outside is trained
        if lo == hi:  # the boundary decisions are never trained
            assert len(slots) < sum(len(s) for s, _ in finished)
        assert stats["tw_traj"] >= 1 and 0.0 <= stats["tw_boundary_share"] <= 1.0
        assert np.isfinite(adv).all() and np.isfinite(ret).all()
        if hi > lo:  # per-turn detail
            assert sum(stats[f"tw_samples_t{t}"] for t in range(lo, hi + 1)) == stats["tw_samples"]
        else:
            assert not any(k.startswith("tw_samples_t") for k in stats)
    # same flags off: no boundary key, unchanged behaviour
    vec2 = VecEnv(engine, decks, 8, 2, seed=4)
    vec2.set_max_decisions(60)
    store2 = SlotStore(8000, gather(vec2.buf, np.arange(1), 0, False))
    col2 = Collector(vec2, net, net, store2, 0, False, dev, 0.0, -0.5, 2, np.random.default_rng(1), "fp32")
    _finished2, st2 = col2.collect(100)
    assert "fin_bound" not in st2


def _tw_ns(**kw):
    d = {"turn_window": None, "turn_value": None, "p_bc": 0.0, "league": 0, "adv": "gae",
         "shape_opp": 0.0, "dags_starts": None, "line_starts": None, "hint_coef": 0.0,
         "win_explore": 0.0, "ext_dir": None}
    d.update(kw)
    return argparse.Namespace(**d)


def test_turn_window_validation():
    tr = _train_rl_mod()
    ap = argparse.ArgumentParser()
    tr.validate_turn_window(_tw_ns(), ap)  # off: always fine
    tr.validate_turn_window(_tw_ns(turn_window=(1, 1), turn_value=Path("v.pt")), ap)  # on: fine
    tr.validate_turn_window(_tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), league=1), ap)  # league: fine
    for bad in (_tw_ns(turn_value=Path("v.pt")),  # --turn-value without the window
                _tw_ns(turn_window=(1, 1)),  # no value checkpoint
                _tw_ns(turn_window=(0, 1), turn_value=Path("v.pt")),
                _tw_ns(turn_window=(2, 1), turn_value=Path("v.pt")),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), p_bc=0.3),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), league=1, ga_episode_share=0.2),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), adv="vrpo"),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), shape_opp=0.1),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), dags_starts=Path("s.json")),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), line_starts=Path("l.json")),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), hint_coef=0.5),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), win_explore=0.1),
                _tw_ns(turn_window=(1, 1), turn_value=Path("v.pt"), ext_dir=Path("x"))):
        with pytest.raises(SystemExit) as e:
            tr.validate_turn_window(bad, ap)
        assert e.value.code == 2
