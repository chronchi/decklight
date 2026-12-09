"""Repeated positions: the RL repeat penalty (live play uses eval.loopguard, tested in test_loopguard.py)."""

import numpy as np

from decklight.eval.loopguard import state_key
from decklight.rl.ppo import gae, repeat_step_rewards, window_gae


def test_repeat_step_rewards_penalizes_the_decision_that_leads_back():
    keys = [b"a", b"b", b"a", b"b", b"c"]
    out = repeat_step_rewards(keys, np.array([1, 1, 1, 1, 1], np.int64), 0.1)
    assert out.dtype == np.float32
    assert np.allclose(out, [0.0, -0.1, -0.1, 0.0, 0.0])


def test_repeat_step_rewards_only_counts_inside_one_turn():
    keys = [b"a", b"b", b"a", b"b", b"c"]
    out = repeat_step_rewards(keys, np.array([1, 1, 2, 2, 2], np.int64), 0.1)
    assert np.allclose(out, 0.0)


def test_repeat_step_rewards_cost_zero_is_off():
    keys = [b"a", b"a", b"a"]
    out = repeat_step_rewards(keys, np.array([1, 1, 1], np.int64), 0.0)
    assert not out.any()


def _obs(hist_value: int = 0, card_value: int = 7) -> dict:
    cards = np.zeros((4, 21), np.int32)
    cards[0, 0] = card_value
    hist = np.zeros((32, 13), np.int32)
    hist[0, 2] = hist_value
    mask = np.zeros(32, bool)
    mask[0] = True
    return {
        "cards": cards,
        "card_mask": np.array([1, 1, 0, 0], bool),
        "global": np.array([8000, 8000, 3, 2, 1, 1], np.int32),
        "chain": np.zeros((16, 5), np.int32),
        "actions": np.zeros((64, 10), np.int32),
        "action_mask": np.zeros(64, bool),
        "history": hist,
        "history_mask": mask,
        "obs_history": hist.copy(),
        "obs_history_mask": mask.copy(),
    }


def test_window_gae_without_step_rewards_is_todays_path():
    values = np.array([0.1, 0.2, 0.3, 9.0, 9.0], np.float32)
    turns = np.array([1, 1, 1, 2, 3], np.int64)
    idx, adv, ret = window_gae(values, turns, 1, 1, 0.4, lam=0.95)
    assert idx.tolist() == [0, 1, 2]
    adv0, ret0 = gae(values[idx], 0.4, 0.95)
    assert np.array_equal(adv, adv0) and np.array_equal(ret, ret0)


def test_window_gae_slices_step_rewards():
    values = np.array([0.1, 0.2, 0.3, 9.0, 9.0], np.float32)
    turns = np.array([1, 1, 1, 2, 3], np.int64)
    sr = np.array([-0.1, -0.2, -0.3, -0.4, -0.5], np.float32)
    idx, adv, ret = window_gae(values, turns, 1, 1, 0.4, lam=0.9, step_rewards=sr)
    adv0, ret0 = gae(values[idx], 0.4, 0.9, step_rewards=sr[idx])
    assert np.allclose(adv, adv0) and np.allclose(ret, ret0)


def test_state_key_ignores_history():
    """--repeat-cost keys positions with the loop guard's key: history differs, position equal -> same key."""
    assert state_key(_obs(hist_value=1)) == state_key(_obs(hist_value=2))
    assert state_key(_obs(card_value=7)) != state_key(_obs(card_value=8))


def test_repeat_step_rewards_exempts_chain_pass():
    """PASS at a chain prompt is re-offered in the same position in normal play: never penalized."""
    keys = [b"a", b"b", b"a", b"b", b"c"]
    out = repeat_step_rewards(keys, np.ones(5, np.int64), 0.1, exempt=np.array([0, 1, 0, 0, 0], bool))
    np.testing.assert_allclose(out, [0, 0, -0.1, 0, 0])
