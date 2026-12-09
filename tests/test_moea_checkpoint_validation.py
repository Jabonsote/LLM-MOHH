"""Regression tests for MOEA checkpoint validation helpers."""

import numpy as np
import pytest

from mohh.moea._checkpoint_validation import (
    normalized_arrays,
    validate_budgets,
    validate_counters,
    validate_requested,
    validate_uncaptured,
)


def test_validate_requested_accepts_positive():
    validate_requested(1)


@pytest.mark.parametrize("value", [True, 0, -1])
def test_validate_requested_rejects_invalid(value):
    with pytest.raises(ValueError, match="positive integer"):
        validate_requested(value)


def test_validate_uncaptured_accepts_none_values():
    validate_uncaptured((None, None))


@pytest.mark.parametrize("values", [(1,), (None, 1), (None, np.array([1.0]))])
def test_validate_uncaptured_rejects_data(values):
    with pytest.raises(ValueError, match="result data"):
        validate_uncaptured(values)


def test_validate_counters_accepts_valid_counters():
    validate_counters(1, 1, 0, 1)


@pytest.mark.parametrize(
    "counters",
    [
        (True, 1, 0, 1),
        (1, True, 0, 1),
        (-1, 1, 0, 1),
        (0, 1, 0, 1),
        (1, 0, 0, 1),
        (1, 1, 0, 0),
        (1, 1, 2, 1),
    ],
)
def test_validate_counters_rejects_invalid_counters(counters):
    with pytest.raises(ValueError):
        validate_counters(*counters)


def test_normalized_arrays_accepts_compatible_matrices():
    front, solutions = normalized_arrays(
        np.array([[1.0, 2.0]]),
        np.array([[0, 1]]),
    )

    assert front.shape == (1, 2)
    assert solutions.shape == (1, 2)
    assert not front.flags.writeable
    assert not solutions.flags.writeable


@pytest.mark.parametrize(
    "front, solutions",
    [
        (np.array([1.0, 2.0]), np.array([[0, 1]])),
        (np.array([[], []], dtype=np.float64), np.array([[0]])),
        (np.array([[np.nan, 1.0]]), np.array([[0, 1]])),
        (np.array([[1.0, 2.0]]), np.array([0, 1])),
        (np.array([[1.0, 2.0]]), np.array([[0, 1], [1, 0]])),
    ],
)
def test_normalized_arrays_rejects_incompatible_matrices(front, solutions):
    with pytest.raises(ValueError, match="compatible"):
        normalized_arrays(front, solutions)


def test_validate_budgets_accepts_sorted_unique():
    validate_budgets((1, 2))


@pytest.mark.parametrize("budgets", [(), (True,), (0,), (2, 1), (1, 1)])
def test_validate_budgets_rejects_invalid(budgets):
    with pytest.raises(ValueError):
        validate_budgets(budgets)
