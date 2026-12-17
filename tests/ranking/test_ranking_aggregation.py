"""Tests for explicit cooperative ordinal aggregation."""

import numpy as np
import pytest

from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.ranking import aggregate_mean_ranks
from mohh.ranking.original import rank_evaluations


def _snapshot(context_id: str, values: tuple[float, float]):
    context = EvaluationContext(context_id, ("i",), context_id, 1, "b")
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


def test_aggregation_rejects_mixed_contextual_and_context_free_snapshots():
    contextual = _snapshot("contextual", (1.0, 2.0))
    context_free = rank_evaluations(
        tuple(
            EvaluationResult(
                candidate,
                contextual.evaluation_context,
                {"i": np.array([[value, value + 1.0]])},
                1,
            )
            for candidate, value in zip(("a", "b"), (1.0, 2.0), strict=True)
        )
    )
    object.__setattr__(context_free, "evaluation_context", None)
    with pytest.raises(ValueError, match="all declare"):
        aggregate_mean_ranks({"contextual": contextual, "missing": context_free})


def test_aggregation_rejects_same_moea_twice():
    first = _snapshot("first", (1.0, 2.0))
    second = _snapshot("second", (2.0, 1.0))
    duplicate_moea = EvaluationContext("second", ("i",), "first", 1, "b")
    object.__setattr__(second, "evaluation_context", duplicate_moea)
    with pytest.raises(ValueError, match="distinct MOEAs"):
        aggregate_mean_ranks({"a": first, "b": second})
