"""scripts/eval/wsp/belief/train_heads.py: B3 labels, held-out families, AUC and the B4 recall curve."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parents[2] / "scripts/eval/wsp/belief/train_heads.py"
_spec = importlib.util.spec_from_file_location("train_heads", _P)
th = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(th)


def test_b3_labels_look_ahead_within_the_turn_only():
    # turn 1: p0 acts (my turn), p1 activates later in turn 1; turn 2: p1's turn, p0 never activates
    players = [0, 0, 1, 0, 1, 1, 0]
    turns = [1, 1, 1, 1, 2, 2, 2]
    my_turn = [True, True, False, True, True, True, False]
    act = [False, False, True, False, False, False, False]
    # rows 0, 1: p1 activates at row 2 later this turn -> 1; row 3: nothing after it in turn 1 -> 0
    # rows 4, 5: p1's own turn, p0 acts at row 6 without activating -> 0; rows 2, 6: not the turn player -> -1
    assert th.b3_labels(players, turns, my_turn, act) == [1, 1, -1, 0, 0, 0, -1]
    # the actor's own activations never count
    assert th.b3_labels([0, 0], [1, 1], [True, True], [False, True]) == [0, 0]


def test_family_merges_variants():
    assert {th.family(d) for d in ("SnakeEyeFire", "SnakeEyeFire2", "SnakeEyeTear", "SnakeEyeAlter")} == {"SnakeEye"}
    assert th.family("BestowedDragonF") == th.family("BestowedDragon2") == "BestowedDragon"
    assert th.family("SinfulSnakeKash") == "SinfulSnake" and th.family("Branded60") == "Branded"
    assert th.family("Hero") == "Hero"


def test_auc_and_recall_curve():
    y = np.array([0, 0, 1, 1])
    assert th.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert th.auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5  # ties count half
    assert np.isnan(th.auc(np.array([0.1, 0.2]), np.array([1, 1])))
    dec = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    rec, cum = th.recall_at(np.arange(10, 0, -1).astype(float), dec)  # rank = index order
    assert rec["rec@0.3"] == 0.5 and rec["rec@0.5"] == 1.0
    assert th.share_for(cum, 1.0) == 0.4 and th.share_for(cum, 0.5) == 0.1
    assert abs(th.ece(np.array([0.2, 0.2, 0.8, 0.8]), np.array([0, 0, 1, 1])) - 0.2) < 1e-9
