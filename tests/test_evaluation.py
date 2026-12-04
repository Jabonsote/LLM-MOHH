"""Tests for shared, context-aware candidate evaluation."""

import numpy as np
import pytest

from mohh.evaluation import EvaluationContext, EvaluationResult, evaluate_pending


def test_evaluate_pending_reuses_only_matching_context_results():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    calls: list[str] = []

    def evaluate(candidate_id, selected_context):
        calls.append(candidate_id)
        return EvaluationResult(
            candidate_id,
            selected_context,
            {"i1": np.array([[1.0, 2.0]])},
            3,
        )

    known: dict[tuple[str, str], EvaluationResult] = {}
    first = evaluate_pending(("a", "b"), known, context, evaluate)
    second = evaluate_pending(("a", "b"), known, context, evaluate)
    assert len(first) == len(second) == 2
    assert calls == ["a", "b"]


def test_incompatible_evaluation_result_is_rejected():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")

    def evaluate(candidate_id, selected_context):
        return EvaluationResult(candidate_id, selected_context, {}, 0)

    with pytest.raises(ValueError, match="exactly"):
        evaluate_pending(("a",), {}, context, evaluate)
