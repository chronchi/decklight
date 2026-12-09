import gzip
import importlib.util
import json
from pathlib import Path

import pytest

from decklight.mycard.stream_replay import read_scoring_rows, replay_scoring_rows

TESTS = Path(__file__).resolve().parents[1]
VECTORS = TESTS / "scoring/v1"


def load_script(relative_path):
    for group in ("", "train", "eval", "data", "app", "dev", "release"):
        path = TESTS.parent / "scripts" / group / relative_path
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"scripts/*/{relative_path}: no such script")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


play_metrics = load_script("wsp/metrics/play_metrics.py")


def bot_replay():
    with gzip.open(TESTS / "fixtures/records2/engine-Branded-BlueEyes-9003.json.gz", "rt") as f:
        return json.load(f)


def test_bot_substep_reference():
    record = bot_replay()
    replay = replay_scoring_rows(record)
    assert replay == json.loads((VECTORS / "bot-substeps.json").read_text())
    rows = read_scoring_rows(replay)
    assert [(r["substep"], r["chosen_code"]) for r in rows if r["k"] == 73] == [(0, 89631139), (1, 38517737)]
    assert not any(r["k"] == 74 for r in rows)

    # An invalid forced decision breaks the adjacency spanning it, even though it emits no row.
    record["table"][74]["valid"]["board"] = False
    broken = replay_scoring_rows(record)
    before = next(i for i, r in enumerate(rows) if r["k"] == 73 and r["substep"] == 1)
    assert [before, before + 1] in replay["adjacency"]
    assert [before, before + 1] not in broken["adjacency"]


def test_missing_replay_evidence():
    with pytest.raises(ValueError, match="missing replay evidence"):
        read_scoring_rows({"dec": [[0, 1, 11, 0]]})
    with pytest.raises(ValueError, match="missing replay evidence"):
        replay_scoring_rows({"kind": "seat"})
    repeated = [{"k": 0, "substep": 0}] * 2
    with pytest.raises(ValueError, match="decision identity"):
        read_scoring_rows({"row_basis": "replayed_substeps", "rows": repeated})


def test_clustered_difference_with_unequal_arms():
    expected = json.loads((VECTORS / "supplied-values.json").read_text())["unequal_arms"]
    arm_a = [(game, 0) for game in (0, 1) for _ in range(20)]
    arm_b = [(0, 0), (1, 1)]
    assert play_metrics.difference_estimate(arm_a, arm_b) == pytest.approx(expected)
    assert play_metrics.diff_stats(arm_a, arm_b) == pytest.approx((expected["difference"], expected["se_legacy"]))
    assert play_metrics.difference_estimate([(0, 0), (0, 0)], [(0, 1), (0, 1)])["se"] is None
