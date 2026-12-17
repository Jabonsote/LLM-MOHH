"""Integration tests for evaluation results and shared ranking."""

import numpy as np
import pytest

from mohh.evaluation import EvaluationContext, EvaluationResult
from mohh.ranking.original import rank_evaluations


def test_rank_evaluations_rejects_empty_cohort():
    with pytest.raises(ValueError, match="must not be empty"):
        rank_evaluations(())


@pytest.mark.parametrize("seed", [-1, 1.0, True])
def test_evaluation_context_rejects_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        EvaluationContext("ctx", ("i1",), "moead", seed, "budget")


def test_rank_evaluations_averages_instance_ranks():
    context = EvaluationContext("ctx", ("i1", "i2"), "moead", 1, "b1")
    results = tuple(
        EvaluationResult(
            candidate,
            context,
            {
                "i1": np.array([[value, 4 - value]]),
                "i2": np.array([[value, 4 - value]]),
            },
            2,
        )
        for candidate, value in (("a", 1.0), ("b", 2.0), ("c", 3.0))
    )
    snapshot = rank_evaluations(results)
    assert set(snapshot.instance_ranks) == {"i1", "i2"}
    assert snapshot.fitness["b"] < snapshot.fitness["a"]
    assert not snapshot.consolidated_front.flags.writeable
    assert not snapshot.nadir.flags.writeable


def test_rank_evaluations_rejects_mixed_contexts():
    first = EvaluationContext("one", ("i1",), "moead", 1, "b1")
    second = EvaluationContext("two", ("i1",), "moead", 1, "b1")

    def result(context):
        return EvaluationResult("a", context, {"i1": np.ones((1, 2))}, 1)

    with pytest.raises(ValueError, match="shared"):
        rank_evaluations((result(first), result(second)))


def test_rank_evaluations_rejects_duplicate_candidates():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    results = tuple(
        EvaluationResult("same", context, {"i1": np.ones((1, 2))}, 1) for _ in range(2)
    )
    with pytest.raises(ValueError, match="unique"):
        rank_evaluations(results)
