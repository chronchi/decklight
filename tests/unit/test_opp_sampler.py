"""The shared opponent-sampler spec (search/deck_prior.build_sampler) and search_match's `--opp-sampler` flag.

Prereg: the internal note (the sampler pair: `mycard` vs `either`). ONE implementation: world_rate.py
--sampler and search_match.py --opp-sampler both call `parse_sampler` / `build_sampler`.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from decklight.search.deck_prior import (
    DeckPrior,
    GuesserPrior,
    ListPrior,
    MixPrior,
    build_sampler,
    describe_sampler,
)

ROOT = Path(__file__).resolve().parents[2]
GUESS = ROOT / "data" / "cache" / "wsp_guess"
EITHER = ("either:lists=data/cache/wsp_guess/corpus_pool.npz,"
          "guess=data/cache/wsp_guess/final.pt,temp=1,share=0.5")


def test_parse_sampler_reads_a_spec_and_rejects_a_typo():
    from decklight.search.deck_prior import parse_sampler

    assert parse_sampler("either:lists=a.npz,guess=b.pt,temp=1,share=0.5") == (
        "either", {"lists": "a.npz", "guess": "b.pt", "temp": "1", "share": "0.5"})
    assert parse_sampler("true:") == ("true", {})
    with pytest.raises(ValueError, match="unknown sampler key 'lsts'"):
        parse_sampler("either:lsts=a.npz")
    with pytest.raises(ValueError, match="no name"):
        parse_sampler(":lists=a.npz")


@pytest.mark.skipif(not (GUESS / "final.pt").is_file() or not (GUESS / "corpus_pool.npz").is_file(),
                    reason="the guesser and corpus pool are not on this machine")
def test_build_either_is_the_corpus_pool_mixed_with_the_guesser(engine):
    """The G1 arm's spec builds exactly the screened sampler: ListPrior + GuesserPrior, share 0.5."""
    prior = build_sampler(EITHER, engine.cards)
    assert isinstance(prior, MixPrior)
    assert isinstance(prior.a, ListPrior) and isinstance(prior.b, GuesserPrior)
    assert prior.a.n > 1000 and prior.b.temp == 1.0 and prior.share == 0.5
    assert "MixPrior share 0.5" in describe_sampler(EITHER, prior)
    rng = random.Random(0)
    d = prior.pick(rng, seen_codes=[], exclude=frozenset({"Labrynth"}), sizes=(40, 15))
    assert d.main and len(d.main) <= 60  # a real list's main part (the pool's own size)
    assert set(d.main) & set(d.extra) == set()
    assert sum(prior.picks.values()) == 1


def test_build_true_and_prior_specs():
    assert build_sampler("true:", None) is None  # no prior: the caller keeps the true decklist
    p = build_sampler(f"gauntlet:prior={ROOT / 'decks' / 'gauntlet'}", None)
    assert isinstance(p, DeckPrior) and p.decks and p.cond
    assert build_sampler("x:weighted=1", None) is None  # keys that need no prior: still the true decklist


def test_cli_rejects_the_sampler_with_the_other_prior_flags(tmp_path):
    """--opp-sampler and --opp-deck-prior/--opp-guess: exit 2 with an actionable message (prereg §2)."""
    from decklight.engine.resources import CORE_LIB

    if not CORE_LIB.exists():
        pytest.skip("core not built: run scripts/dev/build_core.sh")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    p = subprocess.run([sys.executable, str(ROOT / "scripts/eval/search_match.py"),
                        "--honest", "1", "--ckpt", str(tmp_path / "none.pt"), "--out", str(tmp_path / "o"),
                        "--opp-sampler", EITHER, "--opp-guess", str(tmp_path / "g.pt")],
                       capture_output=True, text=True, cwd=ROOT, env=env, check=False)  # fmt: skip
    assert p.returncode == 2, p.stdout + p.stderr
    assert "--opp-sampler excludes --opp-guess and --opp-deck-prior" in p.stderr
