"""Tests for the provider-independent LLaMEA search core."""

import pytest

from mohh.search.llamea import LLaMEAConfig, run_llamea
from mohh.search.llamea.feedback import FeedbackArtifact


def test_llamea_accepts_only_improvements_by_default():
    proposals = iter((3, 1, 2))
    result = run_llamea(
        4,
        LLaMEAConfig(iterations=3),
        generate=lambda _candidate, _iteration: next(proposals),
        evaluate=float,
    )
    assert result.incumbent == 1
    assert result.scores == (4.0, 3.0, 1.0, 1.0)
    assert result.accepted == (True, True, False)


def test_llamea_rejects_invalid_budget():
    with pytest.raises(ValueError, match="positive"):
        LLaMEAConfig(iterations=0)


def test_llamea_rejects_non_finite_scores():
    with pytest.raises(ValueError, match="finite"):
        run_llamea(
            1, LLaMEAConfig(), generate=lambda *_: 2, evaluate=lambda _: float("nan")
        )


def test_llamea_records_feedback_without_changing_evaluation():
    observed = []
    result = run_llamea(
        2,
        LLaMEAConfig(iterations=2),
        generate=lambda candidate, _iteration: candidate - 1,
        evaluate=float,
        feedback_factory=lambda candidate, score, iteration: FeedbackArtifact(
            "ranking", f"context-{iteration}", {str(candidate): score}
        ),
        generate_with_feedback=lambda candidate, _iteration, artifact: (
            observed.append(artifact) or candidate - 1
        ),
    )
    assert result.incumbent == 0
    assert tuple(item.context_id for item in result.feedback) == (
        "context-0",
        "context-1",
    )
    assert observed == list(result.feedback)
