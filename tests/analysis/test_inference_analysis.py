"""Tests for deterministic exploratory confidence intervals."""

import pytest

from mohh.analysis import bootstrap_mean_ci


def test_bootstrap_interval_is_reproducible_and_contains_estimate():
    first = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=7, resamples=500)
    second = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=7, resamples=500)
    assert first == second
    assert first.lower <= first.estimate <= first.upper


def test_bootstrap_rejects_invalid_observations():
    with pytest.raises(ValueError, match="valid"):
        bootstrap_mean_ci([], resamples=2)
    with pytest.raises(ValueError, match="finite"):
        bootstrap_mean_ci([float("inf")])


def test_bootstrap_rejects_negative_seed():
    with pytest.raises(ValueError, match="seed"):
        bootstrap_mean_ci([1.0, 2.0], seed=-1)
