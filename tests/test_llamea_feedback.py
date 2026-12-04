"""Tests for explicit LLaMEA feedback policies."""

import pytest

from mohh.search.llamea import build_feedback


def test_disabled_feedback_contains_no_performance_values():
    feedback = build_feedback("disabled")
    assert feedback.context_id is None
    assert dict(feedback.values) == {}


def test_ranking_feedback_requires_authorized_snapshot():
    with pytest.raises(ValueError, match="requires a snapshot"):
        build_feedback("ranking")
