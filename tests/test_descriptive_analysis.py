"""Tests for reproducible descriptive analysis."""

import pytest

from mohh.analysis import summarize_numeric
from mohh.analysis.descriptive import NumericSummary


def test_summary_preserves_missing_denominator_and_quartiles():
    summary = summarize_numeric([1.0, None, 3.0, 5.0])
    assert summary.count == 3
    assert summary.missing == 1
    assert summary.mean == pytest.approx(3.0)
    assert summary.q1 == pytest.approx(2.0)
    assert summary.q3 == pytest.approx(4.0)


def test_empty_summary_is_explicit_and_nonfinite_is_rejected():
    assert summarize_numeric([None]).mean is None
    with pytest.raises(ValueError, match="finite"):
        summarize_numeric([float("nan")])


def test_summary_rejects_boolean_observations():
    with pytest.raises(ValueError, match="booleans"):
        summarize_numeric([True])


def test_summary_rejects_numeric_strings():
    with pytest.raises(ValueError, match="numbers"):
        summarize_numeric(["1"])


def test_numeric_summary_rejects_inconsistent_direct_construction():
    with pytest.raises(ValueError, match="counts"):
        NumericSummary(-1, 0, None, None, None, None, None, None, None)
    with pytest.raises(ValueError, match="statistics"):
        NumericSummary(0, 0, 1.0, None, None, None, None, None, None)
