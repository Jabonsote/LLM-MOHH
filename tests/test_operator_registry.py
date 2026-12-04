"""Tests for isolated, persistent operator composition registries."""

import numpy as np
import pytest

from mohh.operators.registry import OperatorRegistry, default_operator_registry


def test_custom_operator_registration_does_not_mutate_default_registry():
    registry = default_operator_registry()

    def child(first, _second, _rng):
        return first.copy()

    def pair(first, second, _rng):
        return first.copy(), second.copy()

    extended = registry.register("identity", child, pair)
    assert registry.names() == ("cx", "pmx", "ox")
    assert extended.names() == ("cx", "pmx", "ox", "identity")
    first = np.array([0, 1])
    second = np.array([1, 0])
    result = extended.pair("identity")(first, second, np.random.default_rng())
    assert np.array_equal(result[0], first)
    assert np.array_equal(result[1], second)


def test_operator_registry_rejects_duplicate_or_unknown_names():
    registry = default_operator_registry()
    with pytest.raises(ValueError, match="already registered"):
        registry.register("cx", lambda *_: np.array([0]), lambda *_: ())
    with pytest.raises(ValueError, match="unsupported"):
        registry.pair("missing")


def test_operator_registry_rejects_partial_initial_maps():
    with pytest.raises(ValueError, match="same names"):
        OperatorRegistry({"one": lambda *_: np.array([0])}, {})
