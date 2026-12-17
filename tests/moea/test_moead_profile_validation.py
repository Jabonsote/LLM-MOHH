"""Edge-case validation for the canonical MOEA/D profile and mutation helpers."""

import numpy as np
import pytest

from mohh.moea import MoeadConfig
from mohh.moea.mutation import SwapMutation, profile_mutation
from mohh.moea.profile import canonical_moea_parameters, moead_profile_payload
from mohh.moea.reference_directions import (
    _validate_directions,
    das_dennis_directions,
    direction_count,
    effective_reference_directions,
    riesz_energy_directions,
)


def test_canonical_parameters_match_payload():
    payload = moead_profile_payload()
    parameters = canonical_moea_parameters()

    assert parameters["population_size"] == payload["population_size"]
    assert parameters["direction_method"] == "energy"
    assert parameters["generations"] == payload["generations"]
    assert parameters["neighbors"] == payload["neighbors"]
    assert parameters["mutation_enabled"] == payload["mutation"]["enabled"]


@pytest.mark.parametrize(
    "values",
    [
        {"direction_method": "bad"},
        {"partitions": 1, "population_size": 2},
        {"direction_method": "energy", "partitions": 1},
        {"direction_method": "das-dennis", "population_size": 2},
        {"population_size": True},
        {"population_size": 0},
        {"neighbors": 1},
        {"generations": 0},
        {"prob_neighbor_mating": True},
        {"prob_neighbor_mating": 2},
    ],
)
def test_moead_config_rejects_invalid_profile(values):
    with pytest.raises(ValueError):
        MoeadConfig(**values)


@pytest.mark.parametrize("budgets", [1, (0,), (2, 1), (1, 1), (True,)])
def test_moead_config_rejects_invalid_budgets(budgets):
    with pytest.raises(ValueError, match="evaluation budgets"):
        MoeadConfig(evaluation_budgets=budgets)


@pytest.mark.parametrize(("enabled", "probability"), [(1, 0), (True, "0"), (False, 1)])
def test_profile_mutation_rejects_invalid_profile(enabled, probability):
    with pytest.raises(ValueError):
        profile_mutation(enabled, probability)


@pytest.mark.parametrize("probability", [True, -1, 2, np.nan])
def test_swap_mutation_rejects_invalid_probability(probability):
    with pytest.raises(ValueError, match="between 0 and 1"):
        SwapMutation(probability)


def test_reference_directions_reject_unknown_method():
    with pytest.raises(ValueError, match="unsupported"):
        effective_reference_directions("bad", 2, population_size=2)


def test_das_dennis_requires_partitions():
    with pytest.raises(ValueError, match="require partitions"):
        effective_reference_directions("das-dennis", 2)


def test_das_dennis_rejects_zero_partitions():
    with pytest.raises(ValueError, match="partitions must be positive"):
        das_dennis_directions(2, 0)


def test_das_dennis_produces_unit_simplex():
    directions = das_dennis_directions(2, 1)

    assert directions.shape == (2, 2)
    assert np.allclose(directions.sum(axis=1), 1.0)


def test_direction_count_requires_partitions_or_population():
    with pytest.raises(ValueError, match="partitions or population_size"):
        direction_count(2, None, None)


def test_riesz_energy_cache_returns_copies():
    first = riesz_energy_directions(2, 4)
    second = riesz_energy_directions(2, 4)

    assert first.tolist() == second.tolist()
    assert first is not second


@pytest.mark.parametrize(
    ("directions", "message"),
    [
        (np.array([1.0, 2.0]), "matrix with objective columns"),
        (np.array([[1.0, -1.0]]), "nonnegative"),
        (np.array([[0.1, 0.2]]), "unit simplex"),
    ],
)
def test_validate_directions_rejects_bad_values(directions, message):
    with pytest.raises(ValueError, match=message):
        _validate_directions(directions, 2)
