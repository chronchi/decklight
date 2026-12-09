"""scripts/eval/eval_starts.py: the paired G1 harness's math, seat rule, refusals and the identical-weights guard.

Tiny random-init nets only (no tw40/x0040 loads on the laptop). The games over recorded held-out start lines need the
private starts store, so they live in the private test suite.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _mod(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def es():
    return _mod("scripts/eval/eval_starts.py", "eval_starts_mod")


@pytest.fixture(scope="module")
def tr():
    return _mod("scripts/train/train_rl.py", "train_rl_eval_starts_mod")


# --- paired statistics ------------------------------------------------------------------------------------------


def test_paired_stats_hand_computed(es):
    """wins A [1,0,1,0], B [0,0,1,0]: d = [1,0,0,0], mean 0.25, sd 0.5, SE 0.25, z 1.0."""
    st = es.paired_stats([1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0, 0, 1, 1])
    assert st["n_pairs"] == 4 and st["n_starts"] == 2
    assert st["wr_a"] == pytest.approx(0.5) and st["wr_b"] == pytest.approx(0.25)
    assert st["diff"] == pytest.approx(0.25)
    assert st["se"] == pytest.approx(0.25) and st["z"] == pytest.approx(1.0)
    # cluster sums: start 0 -> +0.5, start 1 -> -0.5 -> CR0 variance 2/1 * 0.5/16 = 0.0625
    assert st["se_cluster"] == pytest.approx(0.25) and st["z_cluster"] == pytest.approx(1.0)


def test_paired_stats_identical_arms_is_zero(es):
    st = es.paired_stats([1.0, 0.0, 0.5], [1.0, 0.0, 0.5], [0, 1, 2])
    assert st["diff"] == 0.0 and st["se"] == 0.0 and st["z"] is None


def test_paired_stats_single_pair_has_no_se(es):
    st = es.paired_stats([1.0], [0.0], [0])
    assert st["diff"] == 1.0 and st["se"] is None and st["se_cluster"] is None


def test_paired_stats_cluster_wider_than_naive(es):
    """Correlated pairs inside a start must widen the SE (the reason the cluster SE is reported)."""
    a = [1.0] * 10 + [0.0] * 10
    b = [1.0] * 10 + [1.0] * 10
    st = es.paired_stats(a, b, [0] * 10 + [1] * 10)
    assert st["diff"] == pytest.approx(-0.5)
    assert st["se_cluster"] > st["se"]


def test_summarize_pairing_and_t2_rates(es):
    lines = [{"kind": "s2", "prefix": [1]}, {"kind": "s2", "prefix": [2]}]

    def game(start, k, arm, win, reason="pilot", turns=5):
        return {"start": start, "k": k, "arm": arm, "kind": "s2", "learner_win": win, "end_reason": reason,
                "turns": turns, "won_by_t2": reason == "learner" and turns <= 2,
                "lost_by_t2": reason == "pilot" and turns <= 2}  # fmt: skip

    recs = [game(0, 0, "a", 1.0, "learner", 2), game(0, 0, "b", 0.0),
            game(0, 1, "a", 0.0, turns=2), game(0, 1, "b", 0.0),
            game(1, 0, "a", 1.0), game(1, 0, "b", 0.0)]  # fmt: skip
    s = es.summarize(recs, lines)
    assert s["pairs"] == 3
    st = s["kinds"]["all"]
    assert st["n_pairs"] == 3 and st["n_starts"] == 2
    assert st["wr_a"] == pytest.approx(2 / 3) and st["wr_b"] == pytest.approx(0.0)
    assert st["won_by_t2_a"] == pytest.approx(1 / 3) and st["won_by_t2_b"] == 0.0
    assert st["lost_by_t2_a"] == pytest.approx(1 / 3)
    assert s["kinds"]["s2"]["n_pairs"] == 3


# --- the seat rule (one implementation, shared with train_rl) ---------------------------------------------------


def test_start_team_shared_with_train_rl(es, tr):
    from decklight.rl import dags

    assert es.start_team is dags.start_team and tr.start_team is dags.start_team
    assert es.start_kind is dags.start_kind and tr.start_kind is dags.start_kind
    assert dags.start_team({"kind": "s1"}) == 0 and dags.start_team({"kind": "s2"}) == 1
    assert dags.start_team({"kind": "s2", "learner_team": 0}) == 0
    assert dags.start_team({"prefix": [1, 2]}) == 1 and dags.start_kind({"prefix": []}) == "s1"


def test_seeds_keep_the_recorded_seed_at_zero(es):
    line = {"seed": 123456789}
    assert es.seed_for(line, 0) == 123456789
    seeds = [es.seed_for(line, k) for k in range(4)]
    assert len(set(seeds)) == 4  # every seed is its own draw sequence
    assert all(0 <= s < (1 << 64) for s in seeds)


# --- the identical-weights refusal ------------------------------------------------------------------------------


def _tiny_net(codes, seed: int = 0):
    from decklight.model.policy import PolicyNet

    rng = np.random.default_rng(seed)
    n = len(codes)
    emb = {"codes": np.array(sorted(codes)), "card": rng.normal(size=(n, 8)).astype(np.float32),
           "effects": rng.normal(size=(n, 2, 8)).astype(np.float32), "n_effects": np.ones(n, np.int64)}  # fmt: skip
    return PolicyNet(emb, d=16, layers=1, heads=2, dropout=0.0, value=True).eval()


def test_identical_weights_are_detected(es, tmp_path):
    a = _tiny_net({1, 2, 3}, seed=0)
    b = _tiny_net({1, 2, 3}, seed=1)
    torch.save(a.state_dict(), tmp_path / "a.pt")
    torch.save(a.state_dict(), tmp_path / "a2.pt")
    torch.save(b.state_dict(), tmp_path / "b.pt")
    sa, sa2, sb = (es.load_state(tmp_path / f) for f in ("a.pt", "a2.pt", "b.pt"))
    assert es.weights_identical(sa, sa2)  # same numbers under different files
    assert not es.weights_identical(sa, sb)


def test_identical_weights_exit_2(es, tmp_path, monkeypatch, capsys):
    """main() refuses an A/A run before loading the engine (exit 2), with the action in the message."""
    net = _tiny_net({1, 2, 3}, seed=0)
    for name in ("a.pt", "b.pt"):
        torch.save(net.state_dict(), tmp_path / name)
        (tmp_path / "metrics.jsonl").write_text(json.dumps({"args": {"d": 16, "layers": 1, "heads": 2}}) + "\n")
    line = {"kind": "s2", "prefix": []}
    starts = tmp_path / "starts.jsonl"
    starts.write_text(json.dumps(line) + "\n")
    monkeypatch.setattr(es, "BCPolicy", lambda *a, **k: None)  # the weights check runs before any policy use
    rc = es.main(["--starts", str(starts), "--a", f"x={tmp_path / 'a.pt'}", "--b", f"y={tmp_path / 'b.pt'}",
                  "--pilot", f"x={tmp_path / 'a.pt'}", "--seeds", "1", "--out", str(tmp_path / "o.jsonl")])  # fmt: skip
    assert rc == 2
    out = capsys.readouterr().out
    assert "identical weights" in out


# --- refusals ---------------------------------------------------------------------------------------------------


def test_start_failure_is_loud(es, engine):
    """An illegal prefix is a `StartFailure`, never a silent fresh deal (VecEnv's try_dags falls back)."""
    line = {"kind": "s1", "prefix": [0, 0, 10000], "seed": 5, "hand": 5, "draw": 1, "lp": 8000,
            "setup": [], "main0": [89631139] * 40, "extra0": [], "main1": [89631139] * 40, "extra1": []}  # fmt: skip
    with pytest.raises(es.StartFailure):
        es.replay_start(engine, line, 5, 0)
