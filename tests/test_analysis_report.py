"""Tests for report assembly from persisted summaries."""

import pytest

from mohh.analysis import build_report, summarize_numeric


def test_report_is_json_compatible_and_preserves_limitations():
    report = build_report(
        "exp-1",
        "abc123",
        {"hv": summarize_numeric([1.0, 2.0])},
        limitations=("synthetic",),
    )
    assert report["schema_version"] == "analysis-report-1"
    assert report["summaries"]["hv"]["count"] == 2
    assert report["limitations"] == ["synthetic"]


def test_report_requires_identity():
    with pytest.raises(ValueError, match="identity"):
        build_report("", "abc", {})
