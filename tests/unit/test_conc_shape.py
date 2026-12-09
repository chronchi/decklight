"""--conc-shape: potential shaping from the concession model (NOTEBOOK 2026-11-20 concession-shaping run). No model."""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from decklight.model.concession import HEADS
from decklight.rl.ppo import SlotStore, potential_step_rewards, window_gae


def _train_rl_mod():
    p = Path(__file__).resolve().parents[2] / "scripts/train/train_rl.py"
    spec = importlib.util.spec_from_file_location("train_rl_conc_mod", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_potential_rewards_telescope_and_scale():
    phi = np.array([0.1, 0.4, -0.2, 0.3], np.float32)
    r = potential_step_rewards(phi, 0.5)
    assert np.allclose(r, 0.5 * np.array([0.3, -0.6, 0.5, -0.3]))
    assert np.isclose(r.sum(), -0.5 * phi[0])  # no action changes the sum
    assert len(potential_step_rewards(np.zeros(0), 0.5)) == 0


def test_window_segment_gets_phi_of_the_boundary_state():
    # turn 1 = decisions 0-1, boundary = decision 2 (turn 2): the segment's return is V_boundary + c * (Phi(b) - Phi(0))
    phi = np.array([0.0, 0.2, 0.7], np.float32)
    values = np.zeros(3, np.float32)
    turns = np.array([1, 1, 2], np.int64)
    _, adv, _ = window_gae(values, turns, 1, 1, 0.4, lam=1.0, step_rewards=potential_step_rewards(phi, 0.5))
    assert np.isclose(adv[0], 0.4 + 0.5 * 0.7)
    assert np.isclose(adv[1], 0.4 + 0.5 * (0.7 - 0.2))


class _FakeConc(nn.Module):
    """encode() -> global token = obs global[:, 0]; conc_head puts it on other_turn and 0 on self_turn."""

    def encode(self, b):
        g = b["global"].float()[:, :1]
        return None, g.unsqueeze(1).expand(-1, 2, -1), None, None

    def conc_head(self, x):
        out = torch.full((x.shape[0], len(HEADS)), -50.0)
        out[:, HEADS.index("other_turn")] = x[:, 0]
        return out


def test_conc_rewards_batch_uses_other_minus_self_per_trajectory():
    tr = _train_rl_mod()
    proto = {"cards": np.zeros((1, 2, 3), np.int32), "card_mask": np.ones((1, 2), bool),
             "global": np.zeros((1, 24), np.float32), "chain": np.zeros((1, 1, 3), np.int32),
             "chain_mask": np.zeros((1, 1), bool), "history": np.zeros((1, 1, 3), np.int32),
             "history_mask": np.zeros((1, 1), bool)}  # fmt: skip
    store = SlotStore(8, proto)
    logits = np.array([0.0, 50.0, -50.0, 0.0, 50.0], np.float32)  # sigmoid -> 0.5, 1, 0, 0.5, 1
    store.obs["global"][:5, 0] = logits
    store.obs["global"][:5, 2] = [1, 1, 2, 1, 2]
    finished = [([0, 1, 2], 1.0), ([3, 4], -1.0)]
    stats: dict = {}
    sr = tr.conc_rewards_batch(store, finished, _FakeConc(), 0.5, torch.device("cpu"), stats)
    assert np.allclose(sr[0], 0.5 * np.array([0.5, -1.0, 0.0]), atol=1e-5)
    assert np.allclose(sr[1], 0.5 * np.array([0.5, -1.0]), atol=1e-5)
    assert stats["conc_phi_first"] == pytest.approx(0.5, abs=1e-4)
    assert {"conc_phi_mean", "conc_sr_abs", "conc_phi_t1", "conc_phi_t2"} <= stats.keys()
    assert tr.add_step_rewards(None, sr) is sr
    both = tr.add_step_rewards(sr, sr)
    assert np.allclose(both[0], 2 * sr[0])


def test_conc_shape_validation():
    tr = _train_rl_mod()
    ap = argparse.ArgumentParser()

    def ns(**kw):
        base = dict(win_explore=0.0, isw_floor=0.0, shape_opp=0.0, repeat_cost=0.0, adv="gae", kl_win_mult=1.0,
                    priv_critic=0, win_explore_lines_only=0, line_starts=None, conc_shape=Path("c"), conc_coef=0.5,
                    ext_dir=None)  # fmt: skip
        return argparse.Namespace(**(base | kw))

    tr.validate_opp_shaping(ns(), ap)
    for bad in (ns(conc_coef=0.0), ns(conc_coef=float("nan")), ns(adv="vrpo"), ns(shape_opp=0.1), ns(ext_dir=Path("x"))):
        with pytest.raises(SystemExit) as e:
            tr.validate_opp_shaping(bad, ap)
        assert e.value.code == 2
