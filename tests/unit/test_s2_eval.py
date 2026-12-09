"""Population-standardized weights and strict recorded-seed pairing for S2 v4."""

import pytest

from decklight.mycard.s2_eval import population_weights, score_games


def test_weights_pool_missing_cells_within_their_bucket():
    cells = {("combo", "70+"): 10, ("other", "70+"): 20, ("unknown", "70+"): 40,
             ("missing", "<20"): 10, ("control", "<20"): 15, ("mixed", "<20"): 5}
    supported = {("combo", "70+"): [{"game": "a"}], ("other", "70+"): [{"game": "b"}, {"game": "c"}],
                 ("control", "<20"): [{"game": "d"}], ("mixed", "<20"): [{"game": "e"}]}
    weights, report = population_weights(cells, supported)
    assert weights == pytest.approx({"a": 0.1, "b": 0.3, "c": 0.3, "d": 0.15, "e": 0.15})
    assert report["effective_pairs"] == pytest.approx(1 / 0.235)
    assert report["directly_covered"] == 50
    assert [(item["bucket"], item["represented_by"]) for item in report["pooled"]] == [("70+", "other"), ("<20", "mixed")]
    with pytest.raises(ValueError, match="has no verified eval starts"):
        population_weights(cells, {("combo", "70+"): [{"game": "a"}]})


def test_population_score_keeps_pairs_and_clusters_real_archetypes():
    starts = [
        {"game": name, "seed": 12, "learner_team": 1, "archetype": arch, "bucket": bucket,
         "t1_decisions": length, "eval_weight": weight}
        for name, arch, bucket, length, weight in (
            ("a", "combo", "70+", 72, 0.2), ("b", "combo", "45-69", 50, 0.3),
            ("c", "control", "<20", 19, 0.5),
        )
    ]
    records = [
        {"start": i, "game": start["game"], "seed": 12, "k": 0, "arm": arm, "kind": "s2", "learner_team": 1,
         "learner_win": win, "board": "signature", "end_reason": "learner" if win else "pilot"}
        for i, start in enumerate(starts)
        for arm, win in zip(("a", "b"), ((1, 0), (1, 0), (0, 1))[i], strict=True)
    ]
    report = score_games(starts, reversed(records))
    assert report["population"]["diff"] == pytest.approx(0)
    assert report["population"]["se_cluster"] == pytest.approx(1)
    assert report["unweighted"]["diff"] == pytest.approx(1 / 3)
    assert report["long"]["diff"] == 1
    assert not report["g1_pop_pass"] and report["g1_long_noharm_pass"]
    with pytest.raises(ValueError, match="two eval results"):
        score_games(starts, records[:-1])
    with pytest.raises(ValueError, match="different initial boards"):
        score_games(starts, [*records[:-1], {**records[-1], "board": "wrong"}])
