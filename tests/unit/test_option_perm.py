"""The public adoption check's multiset option comparison (`root_obs_equal_public_unordered`)."""

from __future__ import annotations

import numpy as np

from decklight.search.determinize import root_obs_equal_public, root_obs_equal_public_unordered

_COLS = 10


def _obs(options: list[tuple[int, int]], *, cards: int = 0) -> dict:
    """A minimal public obs: two legal options `(kind, code)` in order (row_of = the option's own index)."""
    actions = np.zeros((4, _COLS), np.int32)
    mask = np.zeros(4, bool)
    for i, (kind, code) in enumerate(options):
        actions[i] = [kind, 20 + i, code, code, 1, 0, 11, 7, 0, 0]
        mask[i] = True
    return {"actions": actions, "action_mask": mask, "cards": np.full(4, cards, np.int32),
            "obs_history": np.zeros((4, 14), np.int32)}


def test_accepts_a_permutation_and_returns_the_map():
    seat = _obs([(2, 24361622), (2, 73580471)])
    world = _obs([(2, 73580471), (2, 24361622)])
    ok, idx = root_obs_equal_public_unordered(world, seat)  # world -> seat map
    assert ok and idx[:2] == [1, 0]
    ok, idx = root_obs_equal_public_unordered(seat, world)  # seat -> world map (the adoption direction)
    assert ok and idx[:2] == [1, 0]
    # The old exact check still rejects the same pair (the Determinizer path is unchanged).
    assert not root_obs_equal_public(seat, world)


def test_duplicate_keys_are_mapped_in_order():
    seat = _obs([(2, 111), (2, 111)])
    world = _obs([(2, 111), (2, 111)])
    ok, idx = root_obs_equal_public_unordered(seat, world)
    assert ok and idx[:2] == [0, 1]


def test_rejects_a_different_multiset():
    seat = _obs([(2, 111), (2, 222)])
    world = _obs([(2, 111), (2, 333)])
    ok, idx = root_obs_equal_public_unordered(seat, world)
    assert not ok and idx is None


def test_rejects_when_another_public_field_differs():
    seat = _obs([(2, 111), (2, 222)], cards=0)
    world = _obs([(2, 222), (2, 111)], cards=0x200000)  # e.g. the missing STATUS_ATTACK_CANCELED bit
    ok, idx = root_obs_equal_public_unordered(seat, world)
    assert not ok and idx is None


def test_identity_map_keeps_identical_rows():
    seat = _obs([(2, 111), (2, 222)])
    world = _obs([(2, 111), (2, 222)])
    ok, idx = root_obs_equal_public_unordered(seat, world)
    assert ok and idx[:2] == [0, 1]
    assert root_obs_equal_public(seat, world)
