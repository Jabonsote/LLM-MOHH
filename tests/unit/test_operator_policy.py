"""Weighted operator policy: weights, parent count and determinism."""

import pytest

from mohh.search.llamea.operator_policy import (
    CLUSTER_POLICY,
    MINIMAL_POLICY,
    OperatorPolicy,
    resolve_policy,
)


def test_cluster_policy_weights_sum_to_one() -> None:
    assert sum(weight for _, weight in CLUSTER_POLICY.weights) == pytest.approx(1.0)


def test_cluster_policy_is_the_default() -> None:
    assert resolve_policy().name == "cluster"


def test_combine_is_only_offered_with_two_parents() -> None:
    names = {name for name, _ in CLUSTER_POLICY.weights_for(two_parents=False)}
    assert "combine" not in names
    assert names == {"refine", "redesign"}


def test_minimal_policy_never_combines() -> None:
    assert MINIMAL_POLICY.weights_for(two_parents=True) == (
        ("refine", 0.5),
        ("redesign", 0.5),
    )


def test_choice_is_deterministic() -> None:
    first = [CLUSTER_POLICY.choose(7, iteration, True) for iteration in range(20)]
    second = [CLUSTER_POLICY.choose(7, iteration, True) for iteration in range(20)]
    assert first == second


def test_choice_uses_every_operator_with_two_parents() -> None:
    chosen = {CLUSTER_POLICY.choose(3, iteration, True) for iteration in range(200)}
    assert chosen == {"refine", "redesign", "combine"}


def test_invalid_weights_are_rejected() -> None:
    with pytest.raises(ValueError, match="sum to one"):
        OperatorPolicy("bad", (("refine", 0.9),))


def test_unknown_policy_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown operator policy"):
        resolve_policy("nope")
