"""Tests for shared, context-aware candidate evaluation."""

import numpy as np
import pytest

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    evaluate_pending,
)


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


@pytest.mark.parametrize("candidate_ids", [("",), (None,), ("a", "a")])
def test_evaluate_pending_rejects_ambiguous_candidate_ids(candidate_ids):
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    with pytest.raises(ValueError, match="candidate identities"):
        evaluate_pending(candidate_ids, {}, context, lambda *_: None)


def test_evaluation_fronts_are_read_only_copies():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    source = np.array([[1.0, 2.0]])
    result = EvaluationResult("a", context, {"i1": source}, 1)
    source[0, 0] = 99.0
    assert result.fronts["i1"][0, 0] == 1.0
    with pytest.raises(ValueError):
        result.fronts["i1"][0, 0] = 0.0


def test_cached_evaluation_is_validated_before_reuse():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    cached = EvaluationResult("a", context, {}, 0)
    with pytest.raises(ValueError, match="instances"):
        evaluate_pending(("a",), {("ctx", "a"): cached}, context, lambda *_: cached)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"context_id": 1},
        {"moea_id": 1},
        {"budget_id": 1},
        {"seed": True},
        {"instance_ids": (1,)},
    ),
)
def test_evaluation_context_rejects_noncanonical_identity_values(kwargs):
    values = {
        "context_id": "ctx",
        "instance_ids": ("i1",),
        "moea_id": "moead",
        "seed": 1,
        "budget_id": "b1",
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        EvaluationContext(**values)


def test_evaluation_context_requires_tuple_instance_ids():
    with pytest.raises(ValueError, match="tuple"):
        EvaluationContext("ctx", ["i1"], "moead", 1, "b1")


def test_evaluation_context_assigns_seeds_by_declared_instance_order():
    context = EvaluationContext("ctx", ("second", "first"), "moead", 20, "b1")
    assert context.seed_for_instance("second") == 20
    assert context.seed_for_instance("first") == 21
    with pytest.raises(ValueError, match="belong"):
        context.seed_for_instance("unknown")


def test_evaluation_result_exposes_immutable_effective_instance_seeds():
    context = EvaluationContext("ctx", ("b", "a"), "moead", 12, "budget")
    result = EvaluationResult(
        "candidate", context, {"b": np.ones((1, 2)), "a": np.ones((1, 2))}, 2
    )
    assert dict(result.instance_seeds) == {"b": 12, "a": 13}
    with pytest.raises(TypeError):
        result.instance_seeds["a"] = 99


@pytest.mark.parametrize(
    ("candidate_id", "evaluations", "status"),
    ((1, 1, "completed"), ("candidate", True, "completed"), ("candidate", 1, 1)),
)
def test_evaluation_result_rejects_noncanonical_identity_and_status(
    candidate_id, evaluations, status
):
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    with pytest.raises(ValueError):
        EvaluationResult(
            candidate_id,
            context,
            {"i1": np.array([[1.0, 2.0]])},
            evaluations,
            status,
        )


def test_evaluation_result_rejects_invalid_context_and_front_container():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    with pytest.raises(ValueError, match="context"):
        EvaluationResult("a", object(), {}, 1)
    with pytest.raises(ValueError, match="mapping"):
        EvaluationResult("a", context, [], 1)
