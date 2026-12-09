"""The analysis fixture set (`scripts/data/build_fixtures.py`): v2 records that every corpus tool reads.

The public set is engine self-play (`engine-*`) and seeded bot-vs-bot games over the EDOPro protocol (`bot-*`: one
`.yrpX` full record and two client-capture seat records per game). Each fixture is validated by `records2.validate`
(schema + the analysis-v1.md §5 invariants), the game keys are distinct, every source has records, and seat records
carry only their viewer's rows. A game that failed to play or import is listed in `FAILED.tsv` (never a silent skip).
The MyCard and people-game records are private (the private test suite).
"""

import gzip
import json
from collections import Counter
from pathlib import Path

import pytest

from decklight.analysis import records2

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records2"


def _files() -> list[Path]:
    return sorted(FIXTURES.glob("*.json.gz"))


def _load(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def records() -> dict[Path, dict]:
    files = _files()
    assert files, f"no fixtures under {FIXTURES}: run scripts/data/build_fixtures.py"
    return {p: _load(p) for p in files}


def test_fixtures_exist_and_validate(records):
    for path, rec in records.items():
        try:
            records2.validate(rec)
        except records2.RecordError as e:
            pytest.fail(f"{path.name}: {e}")
        assert rec["format"] == "decklight.match/2"


def test_game_keys_are_distinct(records):
    keys = Counter(rec["game"] for rec in records.values())
    dupes = {k: n for k, n in keys.items() if n > 1}
    assert not dupes, f"a game key names more than one record: {dupes}"


def test_every_source_has_a_record(records):
    by_source = Counter(rec["source"] for rec in records.values())
    assert {"yrpx", "engine"} <= set(by_source), by_source
    assert by_source["stream"] > 0, by_source
    by_kind = Counter(rec["kind"] for rec in records.values())
    assert by_kind["full"] > 0 and by_kind["seat"] > 0, by_kind


def test_seat_records_hold_only_their_viewers_rows(records):
    """A client capture is a seat record: its viewer's decisions only, past turn 1 in some games, seats tagged bots."""
    seat = [rec for rec in records.values() if rec["kind"] == "seat"]
    assert seat, "no seat record"
    for rec in seat:
        assert rec["source"] == "stream" and rec["viewer"] in (0, 1) and rec["messages"], rec["game"]
        assert all(r["seat"] == rec["viewer"] for r in rec["table"]), rec["game"]
        assert {s["type"] for s in rec["seats"]} == {"bot"} and rec["provenance"]["origin"] == "bot", rec[
            "game"
        ]
    assert sum(any(r["turn"] >= 2 for r in rec["table"]) for rec in seat) > len(seat) // 2


def test_invalid_rows_are_flagged_or_none_were_found(records):
    """A row with `valid` false is shown, never judged (§5); if the fixture set has none, say so."""
    bad = [
        (path.name, r["k"], r["valid"])
        for path, rec in records.items()
        for r in rec["table"]
        if not all(r["valid"].values())
    ]
    if not bad:
        print(
            "records2 fixtures: no row with valid false was found (all decisions passed the importer's checks)"
        )
        return
    assert any(not v["codes"] or not v["board"] or not v["opts"] for _, _, v in bad)


# The four bot games the client cannot finish: MSG_RETRY on a "select 6 of 15 Extra Deck cards" answer after Pot of
# Extravagance (NOTEBOOK 2026-12-07). When the client is fixed, rebuild with --only botgames and empty this set.
KNOWN_FAILED = {"botgames/002", "botgames/025", "botgames/038", "botgames/059"}


def test_no_fixture_failed_and_every_source_is_complete(records):
    """A fixture build that drops games must fail here, not pass on the games that remain (12 yrpX surrenders
    once failed validation and the other tests still passed)."""
    failed = (FIXTURES / "FAILED.tsv").read_text().strip().splitlines()
    ids = {x.split("\t")[0] for x in failed if x and not x.startswith("#") and not x.startswith("origin")}
    assert ids == KNOWN_FAILED, sorted(ids ^ KNOWN_FAILED)
    by = {}
    for r in records.values():
        by[(r["source"], r["kind"])] = by.get((r["source"], r["kind"]), 0) + 1
    assert by == {("yrpx", "full"): 56, ("stream", "seat"): 112, ("engine", "full"): 5}, by
    assert {
        r["end"]["kind"] for r in records.values() if r["source"] == "yrpx" and r["result"].get("surrendered")
    } == {"surrender"}
