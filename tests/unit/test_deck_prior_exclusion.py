"""The gate's leak control (plan §5.2): the Python belief path never picks the opponent's own list.

`BeliefWorldSource._completion` draws the opponent's list from the prior. With
`prior_exclude_lists=[true main+extra]` (`search_match --prior-exclude-opponent-list 1`) a pick may be neither the
excluded list nor a list sharing >= 90 % of its copies (`DeckPrior.NEAR_DUP`), and the game's `seat_stats` carries
`seat_prior_excl_exact` / `seat_prior_excl_near`. The exclusion cannot fire on either gate arm (measured max copy
overlap 0.691 public / 0.492 private vs 0.9), so this file also holds the deterministic synthetic positive control:
a prior whose injected list has weight 1e6 is picked without the flag (counter > 0) and refused with it (counter 0).

No engine, no model: `_completion`'s pick is exercised on a constructed source, as it runs in a game.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

from decklight.search.belief_world import BeliefWorldSource
from decklight.search.deck_prior import DeckPrior

NEAR_DUP = DeckPrior.NEAR_DUP


def _write(d: Path, name: str, codes: list[int]) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.ydk").write_text("#main\n" + "\n".join(str(c) for c in codes) + "\n#extra\n")


def _prior(tmp_path: Path, lists: dict[str, tuple[list[int], float]]) -> DeckPrior:
    d = tmp_path / "prior"
    for name, (codes, _w) in lists.items():
        _write(d, name, codes)
    (d / "weights.json").write_text(
        "{" + ", ".join(f'"{name}": {w}' for name, (_c, w) in lists.items()) + "}\n"
    )
    return DeckPrior.from_dirs([d], cond=True)


def _source(
    prior: DeckPrior, exclude_lists: list[list[int]] | None = None, apply: bool = True
) -> BeliefWorldSource:
    """The fields `_completion` touches, without an engine (the pick is the production call).

    `apply=False` is the synthetic positive control's flag-off arm: the lists are counted, never filtered."""
    src = object.__new__(BeliefWorldSource)
    src.sampler = prior
    src.rng = random.Random(7)
    src.prior_exclude = ()
    src.prior_exclude_lists = tuple(tuple(int(c) for c in x) for x in (exclude_lists or ()))
    src.prior_exclude_apply = apply
    src.completion = "prior"
    src.opp_floating = []
    src.seat_stats = {}
    src._opp_known_codes = lambda: []  # type: ignore[method-assign]
    return src


def _multiset(out: dict) -> Counter:
    return Counter(int(c) for c in out["main"]) + Counter(int(c) for c in out["extra"])


def _codes(start: int, n: int = 40) -> list[int]:
    return list(range(start, start + n))


def test_exclusion_refuses_the_exact_list_and_its_near_duplicates(tmp_path):
    excluded = _codes(11111111)
    near = excluded[:-2] + [22222222, 22222223]  # 38/40 = 95 % of the copies, >= NEAR_DUP
    other = _codes(33333333)
    prior = _prior(
        tmp_path,
        {
            "injected": (excluded, 1e6),  # the pick by mass when nothing is excluded
            "near": (near, 1e3),
            "other": (other, 1.0),
        },
    )
    assert len(prior.decks) == 3
    src = _source(prior, [excluded])
    ref = Counter(excluded)
    for _ in range(200):
        picked = _multiset(src._completion())
        assert picked != ref, "an exact copy of the excluded list was returned"
        shared = sum(min(n, ref[c]) for c, n in picked.items())
        assert shared < NEAR_DUP * len(excluded), f"a >= 90 % near-duplicate was returned ({shared}/{len(excluded)})"
    assert src.seat_stats.get("seat_prior_excl_exact", 0) == 0
    assert src.seat_stats.get("seat_prior_excl_near", 0) == 0


def test_positive_control_without_the_flag_picks_the_injected_list_and_counts_it(tmp_path):
    excluded = _codes(11111111)
    other = _codes(33333333)
    prior = _prior(tmp_path, {"injected": (excluded, 1e6), "other": (other, 1.0)})
    src = _source(prior, [excluded], apply=False)  # flag off: counted, never filtered
    out = src._completion()
    assert _multiset(out) == Counter(excluded), "the weight-1e6 injected list must be the pick by mass"
    assert src.seat_stats == {"seat_prior_excl_exact": 1}, src.seat_stats


def test_a_near_duplicate_pick_is_counted_as_near_not_exact(tmp_path):
    excluded = _codes(11111111)
    near = excluded[:-4] + [22222222] * 2 + [22222223, 22222224]  # 36/40 = 90 %
    other = _codes(33333333)
    prior = _prior(tmp_path, {"near": (near, 1e6), "other": (other, 1.0)})
    src = _source(prior, [excluded], apply=False)  # flag off: the near-duplicate is the pick by mass
    out = src._completion()
    assert _multiset(out) == Counter(near)
    assert src.seat_stats == {"seat_prior_excl_near": 1}, src.seat_stats


def test_the_flag_refuses_the_injected_list_and_leaves_the_counters_at_zero(tmp_path):
    excluded = _codes(11111111)
    other = _codes(33333333)
    prior = _prior(tmp_path, {"injected": (excluded, 1e6), "other": (other, 1.0)})
    src = _source(prior, [excluded])
    for _ in range(50):
        assert _multiset(src._completion()) == Counter(other)
    assert src.seat_stats.get("seat_prior_excl_exact", 0) == 0
    assert src.seat_stats.get("seat_prior_excl_near", 0) == 0


def test_the_record_and_the_summary_keep_both_counters(tmp_path):
    """The two seat-prefix filters (plan §5.2): the game record and `summary.json` must carry the counters."""
    from scripts.eval import search_match as SM

    stats = {"seat_skipped": 0, "seat_misses": 0, "seat_syncs": 3, "seat_streams": 1,
             "seat_prior_excl_exact": 2, "seat_prior_excl_near": 1}
    fields = SM.seat_counter_fields(stats)
    assert fields == stats
    rec = {
        "decks": ["s", "r"], "s_seat": 0, "winner": 0, "truncated": False, "turns": 3,
        "n_searched": 1, "n_override": 0, "search_s": 0.1, "n_branches": 1, "n_capped": 0,
        "det_proposals": 0, "det_accepted": 0, "det_fallbacks": 0, "det_skipped": 0,
        "raw": False, "search": [], **fields,
    }
    out = tmp_path / "arm"
    out.mkdir()
    (out / "games-0.jsonl").write_text(json.dumps(rec) + "\n")
    SM.summarize(out)
    summ = json.loads((out / "summary.json").read_text())
    assert summ["seat_prior_excl_exact"] == 2
    assert summ["seat_prior_excl_near"] == 1
