"""Tests for the shared ranking snapshot pipeline."""

import numpy as np
import pytest

from mohh.evaluation import EvaluationContext, EvaluationResult
from mohh.ranking import add_front, empty_archive, rank_cohort, rank_historical


def test_rank_cohort_uses_one_consolidated_reference_and_preserves_ties():
    snapshot = rank_cohort(
        {
            "a": np.array([[1.0, 3.0], [3.0, 1.0]]),
            "b": np.array([[1.0, 3.0], [3.0, 1.0]]),
            "c": np.array([[2.0, 2.0]]),
        }
    )
    assert snapshot.candidate_ids == ("a", "b", "c")
    assert snapshot.ranks["a"] == pytest.approx(snapshot.ranks["b"])
    assert snapshot.ranks["a"] == pytest.approx(2.5)
    assert snapshot.fitness == snapshot.ranks
    assert not snapshot.nadir.flags.writeable


def test_rank_cohort_rejects_incompatible_contexts():
    with pytest.raises(ValueError):
        rank_cohort({"a": np.ones((1, 2)), "b": np.ones((1, 3))})


def test_historical_ranking_recalculates_hv_against_updated_nadir():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    historical = rank_historical(
        (EvaluationResult("b", context, {"i1": np.array([[2.0, 2.0]])}, 1),),
        {
            "i1": empty_archive("ctx/i1"),
        },
    )
    assert historical.instance_hypervolumes["i1"]["b"] == pytest.approx(0.0)

    archive = empty_archive("ctx/i1")
    archive = add_front(archive, "a", np.array([[1.0, 3.0], [3.0, 1.0]]))
    snapshot = rank_historical(
        (EvaluationResult("b", context, {"i1": np.array([[2.0, 2.0]])}, 1),),
        {"i1": archive},
    )
    assert snapshot.instance_nadirs["i1"].tolist() == [3.0, 3.0]
    assert (
        snapshot.instance_hypervolumes["i1"]["b"]
        > snapshot.instance_hypervolumes["i1"]["a"]
    )
