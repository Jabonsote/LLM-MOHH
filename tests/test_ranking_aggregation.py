"""Tests for explicit cooperative ordinal aggregation."""

import numpy as np
import pytest

from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.ranking import aggregate_mean_ranks
from mohh.ranking.original import rank_evaluations


def _snapshot(context_id: str, values: tuple[float, float]):
    context = EvaluationContext(context_id, ("i",), "moea", 1, "b")
    results = tuple(
        EvaluationResult(
            candidate,
            context,
            {"i": np.array([[value, value + 1.0]])},
            1,
        )
        for candidate, value in zip(("a", "b"), values, strict=True)
    )
    return rank_evaluations(results)


def test_one_snapshot_aggregation_is_identity():
    snapshot = _snapshot("one", (1.0, 2.0))
    assert aggregate_mean_ranks({"moead": snapshot}) == dict(snapshot.fitness)


def test_aggregation_requires_matching_cohorts():
    first = _snapshot("one", (1.0, 2.0))
    second = _snapshot("two", (1.0, 2.0))
    object.__setattr__(second, "candidate_ids", ("a", "c"))
    with pytest.raises(ValueError, match="same ordered cohort"):
        aggregate_mean_ranks({"a": first, "b": second})


def test_aggregation_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        aggregate_mean_ranks({})


def test_aggregation_rejects_incompatible_experiment_contexts():
    first = _snapshot("one", (1.0, 2.0))
    second = _snapshot("two", (1.0, 2.0))
    context = EvaluationContext("two", ("other",), "moea", 1, "b")
    object.__setattr__(second, "evaluation_context", context)
    with pytest.raises(ValueError, match="instances"):
        aggregate_mean_ranks({"a": first, "b": second})
