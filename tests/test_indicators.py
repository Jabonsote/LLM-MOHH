"""Tests for auxiliary indicators and their immutable registry."""

import numpy as np
import pytest

from mohh.indicators import (
    IndicatorRegistry,
    inverted_generational_distance,
    morales_hypervolume,
)


def test_igd_requires_explicit_compatible_reference():
    front = np.array([[1.0, 1.0], [2.0, 0.5]])
    assert inverted_generational_distance(front, front) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="finite nonempty"):
        inverted_generational_distance(front, np.empty((0, 2)))


def test_hypervolume_requires_matching_finite_front_and_reference():
    with pytest.raises(ValueError, match="dimensions"):
        morales_hypervolume(np.ones((1, 2)), np.ones(3))


def test_indicator_registry_is_immutable_and_explicit():
    registry = IndicatorRegistry().register("igd", inverted_generational_distance)
    assert registry.names() == ("igd",)
    with pytest.raises(ValueError, match="already"):
        registry.register("igd", inverted_generational_distance)
    with pytest.raises(ValueError, match="unknown"):
        registry.resolve("hv")


def test_indicator_registry_validates_names_and_callables():
    with pytest.raises(ValueError, match="name"):
        IndicatorRegistry().register("", inverted_generational_distance)
    with pytest.raises(TypeError, match="callable"):
        IndicatorRegistry().register("invalid", object())


def test_indicator_registry_validates_initial_values():
    with pytest.raises(ValueError, match="names"):
        IndicatorRegistry({1: inverted_generational_distance})
    with pytest.raises(TypeError, match="callable"):
        IndicatorRegistry({"invalid": object()})
