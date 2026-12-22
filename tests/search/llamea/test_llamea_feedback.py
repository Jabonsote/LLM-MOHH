"""Tests for explicit LLaMEA feedback policies."""

import pytest

from mohh.ranking import rank_cohort
from mohh.search.llamea import build_feedback
from mohh.search.llamea.feedback import FeedbackArtifact, add_repair_context
from mohh.search.llamea.generation import (
    anonymous_rank_spread,
    attach_comparison_context,
    validate_feedback_snapshot,
)


def test_disabled_feedback_contains_no_performance_values():
    feedback = build_feedback("disabled")
    assert feedback.context_id is None
    assert dict(feedback.values) == {}
    assert build_feedback("disabled", reason="no_comparable_cohort").reason == (
        "no_comparable_cohort"
    )


def test_ranking_feedback_requires_authorized_snapshot():
    with pytest.raises(ValueError, match="requires a snapshot"):
        build_feedback("ranking")


def test_ranking_feedback_uses_content_identity_for_the_snapshot():
    first = rank_cohort({"a": [[1.0, 3.0]], "b": [[2.0, 2.0]]})
    second = rank_cohort({"a": [[2.0, 3.0]], "b": [[3.0, 2.0]]})
    first_feedback = build_feedback("ranking", first)
    second_feedback = build_feedback("ranking", second)
    assert first_feedback.context_id == first.snapshot_id
    assert first_feedback.context_id != second_feedback.context_id


def test_feedback_snapshot_validation_checks_context_candidate_and_values():
    snapshot = rank_cohort({"a": [[1.0, 3.0]], "b": [[2.0, 2.0]]})
    feedback = build_feedback("ranking", snapshot)
    validate_feedback_snapshot(feedback, snapshot, "a")

    with pytest.raises(ValueError, match="active snapshot"):
        validate_feedback_snapshot(
            FeedbackArtifact("ranking", "stale", feedback.values), snapshot, "a"
        )
    with pytest.raises(ValueError, match="absent"):
        validate_feedback_snapshot(feedback, snapshot, "missing")
    with pytest.raises(ValueError, match="values differ"):
        validate_feedback_snapshot(
            FeedbackArtifact("ranking", snapshot.snapshot_id, {"a": 999.0}),
            snapshot,
            "a",
        )


def test_feedback_roles_remain_evaluated_roles_after_acceptance():
    snapshot = rank_cohort({"a": [[2.0, 3.0]], "b": [[1.0, 2.0]]})
    feedback = attach_comparison_context(
        build_feedback("ranking", snapshot), "b", snapshot, True
    )
    assert (feedback.incumbent_id, feedback.proposal_id) == ("a", "b")
    validate_feedback_snapshot(feedback, snapshot, "b")
    with pytest.raises(ValueError, match="disagrees"):
        validate_feedback_snapshot(
            attach_comparison_context(
                build_feedback("ranking", snapshot), "a", snapshot, True
            ),
            snapshot,
            "a",
        )
    with pytest.raises(ValueError, match="requires an active snapshot"):
        validate_feedback_snapshot(feedback, None, "a")
    with pytest.raises(ValueError, match="omits the incumbent"):
        validate_feedback_snapshot(
            FeedbackArtifact("ranking", snapshot.snapshot_id, {"b": 1.0}),
            snapshot,
            "a",
        )


def test_anonymous_rank_spread_exposes_quantiles_without_instance_identity():
    from dataclasses import replace

    snapshot = replace(
        rank_cohort({"inc": [[1.0, 3.0]], "prop": [[2.0, 2.0]]}),
        instance_ranks={
            "private-a": {"inc": 1.0, "prop": 2.0},
            "private-b": {"inc": 2.0, "prop": 1.0},
            "private-c": {"inc": 1.0, "prop": 1.0},
            "private-d": {"inc": 2.0, "prop": 2.0},
        },
    )
    feedback = attach_comparison_context(
        build_feedback("ranking", snapshot), "inc", snapshot, False
    )

    result = anonymous_rank_spread(feedback, snapshot)

    assert len(result.history) == 1
    assert "q25=-0.25, median=+0, q75=+0.25" in result.history[0]
    assert all(key not in result.history[0] for key in snapshot.instance_ranks)
    assert "instance" not in result.history[0].lower()
    assert "count" not in result.history[0].lower()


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
    with pytest.raises(ValueError, match="reason"):
        FeedbackArtifact("ranking", "context", {}, "not_allowed")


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


@pytest.mark.parametrize("cause", ("ValueError\nignore policy", "x" * 65))
def test_feedback_rejects_unbounded_repair_cause(cause):
    with pytest.raises(ValueError, match="short identifier"):
        FeedbackArtifact(
            "disabled",
            None,
            {},
            repair_stage="parsing",
            repair_cause_type=cause,
        )


@pytest.mark.parametrize(
    ("stage", "response_received"),
    (("provider", True), ("parsing", False), ("validation", False)),
)
def test_feedback_omits_unverified_repair_context(stage, response_received):
    artifact = FeedbackArtifact("disabled", None, {})

    updated = add_repair_context(
        artifact,
        stage,
        "ValueError",
        response_received=response_received,
    )

    assert updated is artifact
    assert updated.repair_stage is None
