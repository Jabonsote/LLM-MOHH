"""Tests for explicit LLaMEA feedback policies."""

import pytest

from mohh.search.llamea import build_feedback
from mohh.search.llamea.feedback import FeedbackArtifact


def test_disabled_feedback_contains_no_performance_values():
    feedback = build_feedback("disabled")
    assert feedback.context_id is None
    assert dict(feedback.values) == {}


def test_ranking_feedback_requires_authorized_snapshot():
    with pytest.raises(ValueError, match="requires a snapshot"):
        build_feedback("ranking")


def test_feedback_artifact_freezes_direct_inputs_and_validates_context():
    values = {"candidate": 1.0}
    artifact = FeedbackArtifact("ranking", "context", values)
    values["other"] = 2.0
    assert dict(artifact.values) == {"candidate": 1.0}
    with pytest.raises(TypeError):
        artifact.values["new"] = 3.0
    with pytest.raises(ValueError, match="context"):
        FeedbackArtifact("ranking", None, {})
    with pytest.raises(ValueError, match="disabled"):
        FeedbackArtifact("disabled", "context", {})
    with pytest.raises(ValueError, match="performance"):
        FeedbackArtifact("disabled", None, {"candidate": 1.0})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "1"])
def test_feedback_artifact_rejects_non_finite_or_non_numeric_values(value):
    with pytest.raises(ValueError, match="finite"):
        FeedbackArtifact("ranking", "context", {"candidate": value})


def test_feedback_artifact_rejects_unknown_policy_and_invalid_keys():
    with pytest.raises(ValueError, match="unsupported"):
        FeedbackArtifact("unknown", None, {})
    with pytest.raises(ValueError, match="candidate identities"):
        FeedbackArtifact("ranking", "context", {1: 1.0})
    with pytest.raises(ValueError, match="candidate identities"):
        FeedbackArtifact("ranking", "context", {" ": 1.0})
