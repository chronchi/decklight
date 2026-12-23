"""P0-6: the mock fixtures are in the new wire shape and the rewriter is idempotent."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MOCK = ROOT / "web" / "mock"
SCRIPT = ROOT / "scripts" / "app" / "mock_msgs.py"

FRAMES = [p for p in sorted(MOCK.glob("*.json"))
          if p.name not in {"card-text.json", "deckbuilder.json", "deck-index.json"}]


def load(name: str) -> dict:
    return json.loads((MOCK / name).read_text(encoding="utf-8"))


def walk(value):
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from walk(item)


def test_every_frame_file_exists():
    assert len(FRAMES) == 45


def test_rewriter_adds_no_duplicate_keys():
    # 12-cues-chain.json already carried a duplicate `def` in one card object; the rewriter
    # must not add another one anywhere else.
    preexisting = ['uid', 'code', 'name', 'faceup', 'pos', 'atk', 'def', 'level', 'rank',
                   'link', 'counters', 'overlays', 'def']
    for path in sorted(MOCK.glob('*.json')):
        seen = []

        def hook(pairs, seen=seen):
            keys = [k for k, _ in pairs]
            if len(keys) != len(set(keys)) and keys != preexisting:
                seen.append(keys)
            return dict(pairs)

        json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=hook)
        assert not seen, f"{path.name}: duplicate keys {seen}"


def test_rewriter_is_idempotent():
    if not shutil.which("node"):
        pytest.skip("node is not installed: mock_msgs.py renders the catalog with node")
    proc = subprocess.run([sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_prompt_options_carry_the_typed_fields():
    main = load("02-your-main-phase.json")
    prompt = main["prompt"]
    assert prompt["msg"] == "view.prompt.idle"
    assert prompt["args"] == {"phase": "main1"}
    assert prompt["options"][2]["msg"] == "view.label.to_battle"
    assert prompt["options"][2]["label"] == "Go to Battle Phase"
    card = prompt["options"][0]
    assert card["msg"] == "view.label.normal_summon"
    assert card["args"] == {"card": 40543231}

    place = load("76-place-cancel.json")
    for option in place["prompt"]["options"][:-1]:
        assert option["msg"].startswith("view.zone.")
        args = option["args"]
        assert args["side"] == "you"
        assert args["zone"] in ("mzone", "szone")
        assert args["col"] == args["seq"] + 1


def test_position_pick_and_chain_are_typed():
    position = load("07-position.json")
    assert [o["position"] for o in position["prompt"]["options"][:2]] == ["atk", "def"]
    assert [o["label"] for o in position["prompt"]["options"][:2]] == ["Attack Position", "Defense Position"]
    assert position["prompt"]["msg"] == "view.prompt.position_card"
    assert position["prompt"]["args"] == {"card": 19899073}

    select = load("04-select-cards.json")
    assert select["prompt"]["pick"] == {"min": 1, "max": 2}
    assert select["prompt"]["msg"] == "view.prompt.card_pick_range"
    assert select["prompt"]["args"]["prompt"]["msg"] == "view.prompt.card_hint"

    chain = load("03-chain-prompt.json")
    assert chain["prompt"]["msg"] == "view.prompt.chain"
    said = chain["prompt"]["args"]["said"]
    assert said == {"msg": "view.say.activate", "args": {"card": 72270339}}
    assert chain["prompt"]["text"] == "Opponent: Activates Diabellstar the Black Witch. Chain?"
    decline = chain["prompt"]["options"][1]
    assert (decline["msg"], decline["label"]) == ("view.label.dont_chain", "Don't chain")


def test_log_neg_is_structured():
    stats = load("17-duel-stats.json")
    negated = [e for e in stats["log"] if e.get("neg")]
    assert len(negated) == 1
    assert negated[0]["neg"] == {
        "kind": "by",
        "card": {"code": 24224830, "name": "Called by the Grave"},
    }


def test_review_marks_notes_and_counts_are_structural():
    review = load("review.json")
    assert review["format"] == 4
    assert set(review["counts"]) == {"good", "inaccuracy", "mistake", "blunder", "missed"}
    marks = {d["mark"] for d in review["decisions"]}
    assert marks <= {"good", "inaccuracy", "mistake", "blunder", "missed"}
    missed = next(d for d in review["decisions"] if d["missed_response"])
    assert missed["note_msg"] == "server.review.missed_note"
    assert missed["note_args"]["agent"] == {"msg": "view.label.activate", "args": {"card": 14558128}}
    assert missed["note_args"]["pp"] == -9.4
    for decision in review["decisions"]:
        for slot in ("your", "agent"):
            assert isinstance(decision[slot]["msg"], str)
            assert isinstance(decision[slot]["args"], dict)

    frame = load("review-frame.json")
    assert frame["entry"]["mark"] == "missed"
    assert frame["entry"]["note_msg"] == "server.review.missed_note"
    assert frame["options"][0]["msg"] == "view.label.pass"


def test_every_nested_card_arg_has_a_name_in_card_text():
    # A message arg without an enclosing card object (a stats moment, a chain prompt's `said`)
    # resolves through the mock card-text map (§5.4 source 3).
    card_text = load("card-text.json")
    missing = []
    for path in FRAMES:
        for obj in walk(json.loads(path.read_text(encoding="utf-8"))):
            if not isinstance(obj.get("msg"), str):
                continue
            args = obj.get("args") or {}
            code = args.get("card")
            card = obj.get("card") or {}
            named = isinstance(card.get("name"), str) and bool(card["name"])
            if isinstance(code, int) and code and not named and str(code) not in card_text:
                missing.append((path.name, code))
    assert not missing, f"card codes without a mock name: {missing}"


def test_stats_moments_carry_text_and_sub_messages():
    stats = load("20-winchance-stats.json")
    bot = stats["stats"]["moments"][0]
    assert bot["msg"] == "view.stats.bot_attack"
    assert bot["args"] == {"card": 48452496}
    assert bot["sub_msg"] == "view.stats.join"
    assert bot["sub_args"]["a"] == {"msg": "view.stats.damage_sub", "args": {"n": 1800}}
    assert bot["sub_args"]["b"] == {"msg": "view.stats.winchance_span", "args": {"a": 70, "b": 72}}


def test_every_review_slot_renders_to_its_label():
    # The JS parity test is authoritative; this catches an accidental slot left text-only.
    review = load("review.json")
    for decision in review["decisions"]:
        for slot in ("your", "agent"):
            assert decision[slot]["label"]
            assert decision[slot]["msg"]


def test_rewriter_turns_old_wording_into_the_catalog(tmp_path):
    if not shutil.which("node"):
        pytest.skip("node is not installed: mock_msgs.py renders the catalog with node")
    frame = {
        "t": "state",
        "view": {"phase": "main1", "you": {}, "bot": {}},
        "prompt": {
            "kind": "idle", "text": "Your move — Main Phase 1", "card": None, "min": 0, "max": 0,
            "options": [
                {"index": 0, "verb": "to_battle", "label": "Battle", "card": None,
                 "where": None, "effect": None},
                {"index": 1, "verb": "end_turn", "label": "End turn", "card": None,
                 "where": None, "effect": None},
            ],
        },
        "log": [],
        "thinking": None,
        "result": None,
    }
    path = tmp_path / "frame.json"
    path.write_text(json.dumps(frame, indent=2), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(path.read_text(encoding="utf-8"))
    assert out["prompt"]["text"] == "Your move — Main Phase 1"
    assert out["prompt"]["msg"] == "view.prompt.idle"
    assert out["prompt"]["options"][0]["label"] == "Go to Battle Phase"
    assert out["prompt"]["options"][0]["msg"] == "view.label.to_battle"
    assert out["prompt"]["options"][1]["label"] == "End the turn"
    # A second run changes nothing.
    before = path.read_text(encoding="utf-8")
    assert subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, check=False).returncode == 0
    assert path.read_text(encoding="utf-8") == before
