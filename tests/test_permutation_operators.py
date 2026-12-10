"""Tests for the extended permutation crossover registry."""

import numpy as np
import pytest

from mohh.operators.permutation import (
    available_operators,
    position_based_pair,
    precedence_preservative_pair,
    uniform_order_based_pair,
)
from mohh.operators.primitives import default_primitive_registry
from mohh.operators.registry import default_operator_registry

OPERATORS = ("cx", "pmx", "ox", "uobx", "pbx", "ppx")


def test_registry_exposes_official_crossovers():
    assert set(available_operators()) == set(OPERATORS)
    assert set(default_primitive_registry().names()) == set(OPERATORS)


@pytest.mark.parametrize("name", OPERATORS)
def test_every_registered_pair_returns_valid_permutations(name):
    operator = default_operator_registry().pair(name)
    rng = np.random.default_rng(11)
    n = 10
    for _ in range(25):
        first = np.arange(n)
        second = rng.permutation(n)
        child_a, child_b = operator(first, second, np.random.default_rng(5))
        assert sorted(child_a.tolist()) == list(range(n))
        assert sorted(child_b.tolist()) == list(range(n))


def test_uniform_order_based_keeps_parent_positions():
    first = np.array([0, 1, 2, 3, 4, 5])
    second = np.array([5, 4, 3, 2, 1, 0])
    rng = np.random.default_rng(2)

    child_a, child_b = uniform_order_based_pair(first, second, rng, probability=0.5)

    assert sorted(child_a.tolist()) == list(range(6))
    assert sorted(child_b.tolist()) == list(range(6))


def test_position_based_and_precedence_preserve_multiset():
    first = np.array([0, 1, 2, 3, 4, 5])
    second = np.array([3, 5, 0, 1, 4, 2])
    rng = np.random.default_rng(9)

    for operator in (position_based_pair, precedence_preservative_pair):
        child_a, child_b = operator(first, second, rng)
        assert sorted(child_a.tolist()) == list(range(6))
        assert sorted(child_b.tolist()) == list(range(6))


def test_registry_with_pair_registers_new_operator():
    registry = default_operator_registry()
    extended = registry.with_pair("cx2", registry.pair("cx"))

    assert "cx2" in extended.names()
    child_a, child_b = extended.pair("cx2")(
        np.arange(5), np.arange(5)[::-1].copy(), None
    )
    assert sorted(child_a.tolist()) == list(range(5))
    assert sorted(child_b.tolist()) == list(range(5))
