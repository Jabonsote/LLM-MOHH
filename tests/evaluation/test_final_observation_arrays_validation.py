"""Regression tests for final-evaluation array validation helpers."""

import numpy as np
import pytest

from mohh.evaluation._final_observation_arrays import (
    readonly_decisions,
    readonly_matrix,
    validate_elapsed_time,
    validate_initial_cohort,
)


def test_readonly_matrix_accepts_float_matrix():
    matrix = readonly_matrix(np.array([[1.0, 2.0]]), "front")

    assert matrix is not None
    assert matrix.shape == (1, 2)
    assert not matrix.flags.writeable


def test_readonly_matrix_accepts_none():
    assert readonly_matrix(None, "front") is None


@pytest.mark.parametrize(
    "values",
    [
        np.array([1.0, 2.0]),
        np.empty((0, 2), dtype=np.float64),
        np.array([[np.nan, 1.0]]),
    ],
)
def test_readonly_matrix_rejects_invalid(values):
    with pytest.raises(ValueError, match="finite matrix"):
        readonly_matrix(values, "front")


def test_readonly_decisions_accepts_numeric_matrix():
    decisions = readonly_decisions(np.array([[0, 1], [1, 0]]))

    assert decisions is not None
    assert decisions.shape == (2, 2)
    assert not decisions.flags.writeable


def test_readonly_decisions_accepts_none():
    assert readonly_decisions(None) is None


@pytest.mark.parametrize(
    "values",
    [
        np.array([0, 1]),
        np.empty((0, 2), dtype=np.float64),
        np.array([["a", "b"]]),
        np.array([[np.inf, 1]]),
    ],
)
def test_readonly_decisions_rejects_invalid(values):
    with pytest.raises(ValueError, match="numeric matrix"):
        readonly_decisions(values)


def test_validate_initial_cohort_accepts_matching_cohort():
    initial = np.array([[0, 1]])
    objectives = np.array([[1.0, 2.0]])

    validate_initial_cohort(initial, objectives, 2, 1)


def test_validate_initial_cohort_accepts_none_pair():
    validate_initial_cohort(None, None, 2, 1)


@pytest.mark.parametrize(
    ("initial", "objectives", "objective_count", "population_size", "message"),
    [
        (np.array([[0, 1]]), None, 2, 1, "provided together"),
        (None, np.array([[1.0, 2.0]]), 2, 1, "provided together"),
        (np.array([[0, 1]]), np.array([[1.0, 2.0], [3.0, 4.0]]), 2, 1, "incompatible"),
        (np.array([[0, 1]]), np.array([[1.0, 2.0]]), 3, 1, "incompatible"),
    ],
)
def test_validate_initial_cohort_rejects_incompatible_cohort(
    initial,
    objectives,
    objective_count,
    population_size,
    message,
):
    with pytest.raises(ValueError, match=message):
        validate_initial_cohort(initial, objectives, objective_count, population_size)


def test_validate_initial_cohort_allows_final_population_size_to_differ():
    validate_initial_cohort(
        np.array([[0, 1]]), np.array([[1.0, 2.0]]), 2, population_size=2
    )


def test_validate_elapsed_time_accepts_none_and_nonnegative():
    validate_elapsed_time(None, 0, 5)


@pytest.mark.parametrize("value", [True, -1, 0.5])
def test_validate_elapsed_time_rejects_invalid(value):
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_elapsed_time(value)
