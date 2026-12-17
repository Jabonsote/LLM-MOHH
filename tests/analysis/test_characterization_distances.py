"""Pure permutation distance tests."""

import pytest

from mohh.characterization import (
    adjacency_distance,
    hamming_distance,
    kendall_tau_distance,
)


def test_permutation_distances_match_known_values():
    first = (0, 1, 2, 3)
    second = (3, 2, 1, 0)
    assert hamming_distance(first, second) == 4
    assert kendall_tau_distance(first, second) == 6
    assert adjacency_distance(first, second) == 6


def test_order_distances_reject_incompatible_permutations():
    with pytest.raises(ValueError):
        kendall_tau_distance((0, 1), (0, 2))
    with pytest.raises(ValueError):
        adjacency_distance((0, 1), (0, 2))


def test_hamming_distance_accounts_for_length_difference():
    assert hamming_distance((1, 2), (1, 2, 3)) == 1
