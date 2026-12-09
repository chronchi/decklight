"""Unit tests for the MyCard S2 start records and the backend-aware floor count (ADR 0013 v2 step 5).

Smoke-sized and engine-free: the recording, its cut document and the population row are synthetic.
"""

from __future__ import annotations

import hashlib
import struct

import pytest

from decklight.mycard import v2_starts as VS


def prefix_sha(responses: list[bytes], k: int) -> str:
    h = hashlib.sha256()
    for frame in responses[:k]:
        h.update(struct.pack("<I", len(frame)))
        h.update(frame)
    return h.hexdigest()


def responses(n: int = 6) -> list[bytes]:
    return [bytes([i, 0x10, i + 1]) for i in range(n)]


def cut(game: str = "031015.yrp", k: int = 3, fp: str = "a" * 64, **over) -> dict:
    doc = {
        "game": game, "as_of": "2026-08-15", "k": k, "seat": 1, "turn": 2, "first_player": 0,
        "msg_type": 16, "duel_flag": 327680, "hand": 5, "draw": 1, "lp": 8000,
        "seeds": [1, 2, 3, 4, 5, 6, 7, 8], "team_board_fp": fp,
        "cut_buffer_sha256": "b" * 64, "oracle_sha256": "c" * 64,
        "bundle_manifest_sha256": "d" * 64, "core": "mycard-oracle/1f7769cd40db+1b949fe5",
        "core_source_head": "1f7769cd40dbb13fc6ec33de7ac99757425e1f22",
        "code_map_sha256": "e" * 64,
        "our_pins": {"scripts": "f" * 40, "cdb": "0" * 40},
        "mycard_pins": {"scripts": "1" * 40, "db": "2" * 40, "pre": "3" * 40},
    }
    doc.update(over)
    return doc


def replay(game: str = "031015.yrp", n: int = 6) -> dict:
    return {"responses": responses(n), "decks": [([100, 101], [200]), ([102, 103], [201])]}


def population(game: str = "031015.yrp", **over) -> dict:
    row = {"game": game, "date": "2026-08-15", "t1": 70, "t1_first": 65, "split": "train",
           "outcome": "out_of_responses", "cell": list(VS.CELL), "archetype": VS.CELL[0]}
    row.update(over)
    return row


def board() -> tuple[dict, dict]:
    b = {0: {"mzone": {0: (100, 1)}, "szone": {}, "gy": {}, "rem": {}, "hand": {100: 3}, "deck": 30},
         1: {"mzone": {}, "szone": {}, "gy": {}, "rem": {}, "hand": {102: 5}, "deck": 31}}
    c = {0: {"lp": 8000, "monster_stats": {0: (1000, 1000)}, "materials": {}, "grave_order": ()},
         1: {"lp": 8000, "monster_stats": {}, "materials": {}, "grave_order": ()}}
    return b, c


def record(game: str = "031015.yrp", *, cut_doc: dict | None = None, pop: dict | None = None,
           board_fp: str | None = None):
    b, c = board()
    cut_doc = cut_doc or cut(game)
    return VS.build_start_record(
        game=game, cut=cut_doc, replay=replay(game), population=pop or population(game),
        board_fp=board_fp or cut_doc["team_board_fp"], board=b, cut_view=c,
        stream_sha256=["1" * 64, "2" * 64],
        server={"commit": "0bce48f4", "binary_sha256": "e2" * 32},
    )


# --- the start record ------------------------------------------------------------------------------


def test_record_fields_and_tags():
    line = record()
    assert line["backend"] == "mycard" and line["obs_semantics"] == "player_view.v2"
    assert line["kind"] == "s2" and line["turn"] == 2 and line["learner_seat"] == 1
    assert line["learner_team"] == 1 and line["eval_slice"] is False
    assert line["seed_state_mc"] == [1, 2, 3, 4, 5, 6, 7, 8] and line["duel_flag"] == 327680
    assert line["main0"] == [100, 101] and line["extra1"] == [201]
    assert line["prefix"] == [] and line["prefix_len"] == 3
    assert line["prefix_bytes"] == [f.hex() for f in responses()[:3]]
    assert line["prefix_sha256"] == prefix_sha(responses(), 3)
    assert line["board_fp"] == "a" * 64
    assert line["cut_lp"] == [8000, 8000]
    assert line["cut_size"] == [{"mzone": 1, "szone": 0, "hand": 3},
                                {"mzone": 0, "szone": 0, "hand": 5}]
    assert line["source_versions"] == {"scripts": "f" * 40, "cdb": "0" * 40}
    assert line["mycard_versions"]["db"] == "2" * 40
    assert line["server"]["commit"] == "0bce48f4"
    assert line["seed"] == int(hashlib.md5(line["game"].encode()).hexdigest()[:15], 16)


def test_record_refuses_a_wrong_board_or_prefix():
    with pytest.raises(VS.Refused, match="board_fp"):
        record(board_fp="9" * 64)
    with pytest.raises(VS.Refused, match="prefix_sha256"):
        record(cut_doc=cut(prefix_sha256="9" * 64))


def test_record_refuses_a_bad_cut_or_seed():
    with pytest.raises(VS.Refused, match="seed_state_mc"):
        record(cut_doc=cut(seeds=[1, 2, 3]))
    with pytest.raises(VS.Refused, match="turn-2"):
        record(cut_doc=cut(seat=0))
    with pytest.raises(VS.Refused, match="cover cut"):
        record(cut_doc=cut(k=9))
    with pytest.raises(VS.Refused, match="pins"):
        record(cut_doc=cut(our_pins={"scripts": "f" * 40}))
    with pytest.raises(VS.Refused, match="population"):
        record(pop=population(cell=["Other", "20-44"]))


def test_start_row_tag_check():
    line = record()
    assert VS.assert_mycard_row(line) is line
    for field, value, word in (("backend", "edopro", "backend"), ("obs_semantics", "v1", "v1"),
                               ("board_fp", "x", "board_fp"), ("as_of", "2026-08-01", "as_of")):
        bad = dict(line)
        bad[field] = value
        with pytest.raises(VS.Refused, match=word):
            VS.assert_mycard_row(bad)
    bad = dict(line, prefix_len=4)
    with pytest.raises(VS.Refused, match="prefix_len"):
        VS.assert_mycard_row(bad)


# --- candidate picker ------------------------------------------------------------------------------


def screen_row(game: str, *, skip: str = "s2_no_match", split: str = "train", cell=None,
               rank: int = 0) -> dict:
    return {"game": game, "cell_archetype": (cell or VS.CELL)[0], "bucket": (cell or VS.CELL)[1],
            "split": split, "date": "2026-08-15", "audit_skip": skip, "selected_rank": str(rank)}


def test_picker_filters_and_orders():
    rows = [screen_row("a.yrp"), screen_row("b.yrp"), screen_row("c.yrp"),
            screen_row("d.yrp", skip="pass"), screen_row("e.yrp", split="eval"),
            screen_row("f.yrp", cell=("Other", "70+")), screen_row("g.yrp", rank=1)]
    picked = VS.pick_candidates(rows, counted=set(), captured={"g.yrp"})
    games = [p["game"] for p in picked]
    assert games[0] == "g.yrp" and picked[0]["captured"] is True
    assert sorted(games) == ["a.yrp", "b.yrp", "c.yrp", "g.yrp"]
    assert [p["game"] for p in VS.pick_candidates(rows, counted=set(), captured={"g.yrp"})] == games


def test_picker_is_seeded_and_refuses_a_counted_clash():
    rows = [screen_row(f"{i}.yrp") for i in range(8)]
    one = [p["game"] for p in VS.pick_candidates(rows, counted=set(), captured=set(), seed=1)]
    two = [p["game"] for p in VS.pick_candidates(rows, counted=set(), captured=set(), seed=2)]
    assert one == [p["game"] for p in VS.pick_candidates(rows, counted=set(), captured=set(), seed=1)]
    assert one != two
    with pytest.raises(VS.Refused, match="already a counted start"):
        VS.pick_candidates(rows, counted={"3.yrp"}, captured=set())
    with pytest.raises(VS.Refused, match="no s2_no_match"):
        VS.pick_candidates([screen_row("x.yrp", skip="pass")], counted=set(), captured=set())


# --- floor count ------------------------------------------------------------------------------------


def edopro_summary(games: list[str], bad: set[str] = frozenset()) -> dict:
    return {"starts_cell": len(games), "results": [
        {"game": g, "witness_ok": True, "quarantine": None, "g1": {"ok": True}, "g2": [], "g3": [],
         "tag_bad": [], **({"g2": [{"column": "cards[0]"}]} if g in bad else {})} for g in games]}


def test_floor_is_the_selector_rule():
    assert VS.floor_for(76) == 69
    assert VS.floor_for(88) == 80
    assert VS.floor_for(1) == 1
    with pytest.raises(VS.Refused):
        VS.floor_for(0)


def test_backend_aware_count():
    rows = [record(), record("114482.yrp")]
    count = VS.count_floor(edopro=[f"e{i}" for i in range(45)], mycard=rows, quota=76)
    assert count["pooled"] == 47 and count["floor"] == 69 and count["status"] == "fail"
    assert count["edopro"] == 45 and count["mycard"] == 2


def test_count_refuses_untagged_v1_and_duplicates():
    good = record()
    untagged = {k: v for k, v in good.items() if k != "backend"}
    with pytest.raises(VS.Refused, match="backend"):
        VS.count_floor(edopro=[], mycard=[untagged], quota=76)
    v1 = dict(good, obs_semantics="v1")
    with pytest.raises(VS.Refused, match="v1"):
        VS.count_floor(edopro=[], mycard=[v1], quota=76)
    with pytest.raises(VS.Refused, match="twice"):
        VS.count_floor(edopro=[], mycard=[good, dict(good)], quota=76)
    with pytest.raises(VS.Refused, match="both backends"):
        VS.count_floor(edopro=[good["game"]], mycard=[good], quota=76)


def test_edopro_count_only_clean_starts():
    assert VS.edopro_counted(edopro_summary(["a", "b"])) == ["a", "b"]
    assert VS.edopro_counted(edopro_summary(["a", "b"], bad={"b"})) == ["a"]
    with pytest.raises(VS.Refused):
        VS.edopro_counted({"results": []})
