"""Regression tests for evaluation result and instance evidence contracts."""

from dataclasses import replace

import numpy as np
import pytest

from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
    validate_result,
)


def _context() -> EvaluationContext:
    return EvaluationContext(
        context_id="context-1",
        instance_ids=("a", "b"),
        moea_id="moead",
        seed=7,
        budget_id="small",
    )


def _front() -> np.ndarray:
    return np.array([[1.0, 2.0], [2.0, 1.0]])


def _valid() -> EvaluationResult:
    return EvaluationResult(
        candidate_id="candidate-1",
        context=_context(),
        fronts={"a": _front(), "b": _front()},
        evaluations=2,
    )


def test_validate_result_accepts_valid_result():
    validate_result(_valid())


def test_evaluation_result_rejects_non_mapping_fronts():
    with pytest.raises(ValueError, match="fronts must be a mapping"):
        EvaluationResult(
            candidate_id="candidate-1",
            context=_context(),
            fronts=[],
            evaluations=2,
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"fronts": {"a": _front()}}, "exactly the declared instances"),
        (
            {"fronts": {"a": _front(), "b": np.array([[1.0], [2.0]])}},
            "same objective count",
        ),
        ({"evaluations": 0}, "positive evaluations"),
        ({"status": "failed"}, "only completed"),
    ],
)
def test_validate_result_rejects_incomplete_results(changes, message):
    with pytest.raises(ValueError, match=message):
        validate_result(replace(_valid(), **changes))


def test_instance_results_match_fronts():
    result = replace(
        _valid(),
        instance_results={
            "a": CandidateInstanceResult(
                solutions=_front(),
                weak_non_dominated=2,
                unique_solutions=2,
                strong_non_dominated=2,
            ),
            "b": CandidateInstanceResult(
                solutions=_front(),
                weak_non_dominated=2,
                unique_solutions=2,
                strong_non_dominated=2,
            ),
        },
    )

    validate_result(result)


def test_instance_results_reject_mismatched_instances():
    with pytest.raises(ValueError, match="instance results must match"):
        replace(
            _valid(),
            instance_results={
                "a": CandidateInstanceResult(
                    solutions=_front(),
                    weak_non_dominated=2,
                    unique_solutions=2,
                    strong_non_dominated=2,
                )
            },
        )


def test_instance_results_reject_invalid_type():
    with pytest.raises(ValueError, match="instance result has an invalid type"):
        replace(_valid(), instance_results={"a": object(), "b": object()})


def test_instance_results_reject_mismatched_strong_count():
    with pytest.raises(ValueError, match="strong count must match"):
        replace(
            _valid(),
            instance_results={
                "a": CandidateInstanceResult(
                    solutions=_front(),
                    weak_non_dominated=2,
                    unique_solutions=2,
                    strong_non_dominated=3,
                ),
                "b": CandidateInstanceResult(
                    solutions=_front(),
                    weak_non_dominated=2,
                    unique_solutions=2,
                    strong_non_dominated=2,
                ),
            },
        )


def test_initial_populations_match_instances():
    snapshot = InitialPopulationSnapshot(
        population=np.array([[0, 1], [1, 0]]),
        objectives=_front(),
    )

    result = replace(
        _valid(),
        initial_populations={"a": snapshot, "b": snapshot},
    )

    validate_result(result)


def test_initial_populations_reject_unknown_instances():
    snapshot = InitialPopulationSnapshot(
        population=np.array([[0, 1], [1, 0]]),
        objectives=_front(),
    )

    with pytest.raises(ValueError, match="belong to evaluated instances"):
        replace(_valid(), initial_populations={"c": snapshot})


def test_initial_populations_reject_invalid_type():
    with pytest.raises(ValueError, match="snapshot has an invalid type"):
        replace(_valid(), initial_populations={"a": object(), "b": object()})
