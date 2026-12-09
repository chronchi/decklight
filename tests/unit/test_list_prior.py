"""search/deck_prior.ListPrior: DeckPrior's posterior over a large list pool, vectorised."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest

from decklight.engine import constants as C
from decklight.search.deck_prior import ListPrior


class Cards(dict):
    pass


def _cards():
    cs = Cards()
    for c in range(1, 40):
        cs[c] = SimpleNamespace(type=C.TYPE_MONSTER, alias=0)
    for c in (90, 91):
        cs[c] = SimpleNamespace(type=C.TYPE_MONSTER | C.TYPE_XYZ, alias=0)
    cs[1001] = SimpleNamespace(type=C.TYPE_MONSTER, alias=1)  # alternate artwork of 1
    return cs


A = [1, 1, 2, 3, 4, 5, 90]
B = [10, 11, 12, 13, 14, 15, 91]
A2 = [1, 1, 2, 3, 4, 5, 91]  # 6 of A's 7 copies: below NEAR_DUP 0.9 of A


def test_conditions_on_seen_and_splits_extra():
    p = ListPrior([A, B, A2], _cards())
    rng = random.Random(0)
    names = [p.pick(rng, [10, 11]).name for _ in range(200)]
    assert names.count("list1") >= 195  # B explains both seen cards; the others miss 2 copies each (eps^2)
    d = p.pick(rng, [10])
    assert 91 in d.extra and 91 not in d.main and len(d.main) + len(d.extra) == 7
    # an alternate artwork counts as its canonical card
    assert {p.pick(rng, [1001, 1001]).name for _ in range(100)} <= {"list0", "list2"}


def test_excludes_true_list_and_near_duplicates_only():
    p = ListPrior([A, B, A2, list(A)], _cards())
    rng = random.Random(1)
    got = {p.pick(rng, [1, 2], exclude_lists=[tuple(A)]).name for _ in range(300)}
    assert "list0" not in got and "list3" not in got  # A and its exact copy
    assert "list2" in got  # A2 holds 6/7 < 0.9 of A's copies: still a candidate
    with pytest.raises(ValueError, match="every list is excluded"):
        ListPrior([A], _cards()).pick(rng, [1], exclude_lists=[tuple(A)])


def test_load_rejects_codes_the_engine_lacks(tmp_path):
    f = tmp_path / "pool.npz"
    np.savez(f, codes=np.array(A + [777], np.int64), offsets=np.array([0, 8], np.int64), purge=np.float64(0.9))
    with pytest.raises(ValueError, match="not in the engine's card table"):
        ListPrior.load(f, _cards(), weighted=False)


def test_weights_shift_picks_and_mixprior_shares_budget(tmp_path):
    from decklight.search.deck_prior import MixPrior

    # with no seen card, picks follow the weights (wpow 1), or flatten toward uniform (wpow 0)
    p = ListPrior([A, B], _cards(), weights=[9.0, 1.0])
    rng = random.Random(2)
    share0 = sum(p.pick(rng, []).name == "list0" for _ in range(2000)) / 2000
    assert 0.86 < share0 < 0.94
    p0 = ListPrior([A, B], _cards(), weights=[9.0, 1.0], wpow=0.0)
    assert 0.45 < sum(p0.pick(rng, []).name == "list0" for _ in range(2000)) / 2000 < 0.55
    with pytest.raises(ValueError, match="positive"):
        ListPrior([A, B], _cards(), weights=[1.0, 0.0])
    # a pool without weights fails loud unless weighted=False
    f = tmp_path / "pool.npz"
    np.savez(f, codes=np.array(A + B, np.int64), offsets=np.array([0, 7, 14], np.int64))
    with pytest.raises(ValueError, match="no weights"):
        ListPrior.load(f, _cards())
    assert ListPrior.load(f, _cards(), weighted=False).n == 2
    # MixPrior: share of picks from a
    m = MixPrior(ListPrior([A], _cards()), ListPrior([B], _cards()), share=0.25)
    got = [m.pick(rng, []).name for _ in range(2000)]
    assert 0.21 < m.picks["a"] / 2000 < 0.29 and len(got) == 2000
    with pytest.raises(ValueError, match="share"):
        MixPrior(p, p, share=1.0)
