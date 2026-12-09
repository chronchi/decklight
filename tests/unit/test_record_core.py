"""Game records say which core played them; a cross-core replay fails with an action.

search_match.py writes ``"core": "cpp" | "rust"`` on every game record (and the teacher record).
The two cores can offer different option lists at the same response, so replaying a Rust game on
the C++ core used to fail deep with ``IndexError: option 4 of 2``; :func:`events` now names the
cause and the action. Records from before the field (existing ``data/``) replay as before.
"""

import json
from pathlib import Path

import pytest

from decklight.analysis.events import events

FIXTURE = Path("tests/fixtures/puzzle_game.jsonl")


def _record():
    return json.loads(FIXTURE.read_text(encoding="utf-8").strip().splitlines()[0])


def test_record_core_mismatch_names_the_core_and_the_action(engine):
    rec = dict(_record(), core="rust")  # the fixture was played on the C++ core
    with pytest.raises(ValueError, match=(
        r"game 1 was played on the rust core and this replay runs the cpp core: "
        r"replay it with YGO_CORE=rust, or re-record it"
    )):
        events(rec, engine)


@pytest.mark.parametrize("core", ["cpp", None])  # None: a record from before the field
def test_record_core_matching_replays(engine, core):
    rec = _record()
    if core is not None:
        rec["core"] = core
    out = events(rec, engine)
    assert out["game_idx"] == rec["game_idx"]
    assert out["winner"] == rec["winner"]


def test_training_replay_stops_on_a_record_from_the_other_core(engine, tmp_path):
    # iter_samples skips a record that fails to replay; a wrong-core record must stop it instead (never skipped).
    from decklight.demos.dataset import iter_samples
    from decklight.engine.cpp_env import default_core

    other = "rust" if default_core() == "cpp" else "cpp"
    f = tmp_path / "games-0.jsonl"
    f.write_text(json.dumps(dict(_record(), core=other)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"played on the {other} core"):
        list(iter_samples(engine, f))
