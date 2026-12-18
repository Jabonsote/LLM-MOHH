"""Tests for the shared ranking snapshot pipeline."""

import numpy as np
import pytest

from mohh.evaluation import EvaluationContext, EvaluationResult
from mohh.ranking import add_front, empty_archive, rank_cohort, rank_historical
from mohh.ranking.original import RankingSnapshot, rank_evaluations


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


def test_rank_cohort_applies_morales_reference_margin():
    snapshot = rank_cohort(
        {
            "dominant": np.array([[1.0, 1.0]]),
            "dominated": np.array([[2.0, 2.0]]),
        }
    )

    assert snapshot.nadir.tolist() == [1.0, 1.0]
    assert snapshot.hypervolumes["dominant"] == pytest.approx(0.01)
    assert snapshot.hypervolumes["dominated"] == pytest.approx(0.0)
    assert snapshot.ranks == {"dominant": 1.0, "dominated": 2.0}


def test_rank_cohort_rejects_incompatible_contexts():
    with pytest.raises(ValueError):
        rank_cohort({"a": np.ones((1, 2)), "b": np.ones((1, 3))})


def test_rank_cohort_rejects_empty_cohort():
    with pytest.raises(ValueError, match="must not be empty"):
        rank_cohort({})


def test_rank_evaluations_preserves_instance_hv_and_nadir():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    snapshot = rank_evaluations(
        (
            EvaluationResult("a", context, {"i1": np.array([[1.0, 3.0]])}, 1),
            EvaluationResult("b", context, {"i1": np.array([[2.0, 2.0]])}, 1),
        )
    )
    assert set(snapshot.instance_hypervolumes["i1"]) == {"a", "b"}
    assert snapshot.instance_nadirs["i1"].tolist() == [2.0, 3.0]


@pytest.mark.parametrize(
    "front",
    (np.array([]), np.array([[1.0, np.inf]])),
)
def test_rank_cohort_rejects_invalid_front(front):
    with pytest.raises(ValueError, match="fronts"):
        rank_cohort({"a": front})


@pytest.mark.parametrize("candidate_id", ("", 1))
def test_rank_cohort_rejects_invalid_candidate_identity(candidate_id):
    with pytest.raises(ValueError, match="identities"):
        rank_cohort({candidate_id: np.array([[1.0, 2.0]])})


def test_historical_ranking_recalculates_hv_against_updated_nadir():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    historical = rank_historical(
        (EvaluationResult("b", context, {"i1": np.array([[2.0, 2.0]])}, 1),),
        {
            "i1": empty_archive(context.archive_id("i1")),
        },
        ("b",),
    )
    assert historical.instance_hypervolumes["i1"]["b"] == pytest.approx(0.04)

    archive = empty_archive(context.archive_id("i1"))
    archive = add_front(archive, "a", np.array([[1.0, 3.0], [3.0, 1.0]]))
    snapshot = rank_historical(
        (EvaluationResult("b", context, {"i1": np.array([[2.0, 2.0]])}, 1),),
        {"i1": archive},
        ("a", "b"),
    )
    assert snapshot.instance_nadirs["i1"].tolist() == [3.0, 3.0]
    assert (
        snapshot.instance_hypervolumes["i1"]["b"]
        > snapshot.instance_hypervolumes["i1"]["a"]
    )


def test_historical_ranking_uses_the_active_cohort_nadir():
    """Morales' 10% reference margin separates outside points."""
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    archive = add_front(
        empty_archive(context.archive_id("i1")),
        "dominant",
        np.array([[1.0, 1.0]]),
    )
    snapshot = rank_historical(
        (EvaluationResult("dominated", context, {"i1": np.array([[2.0, 2.0]])}, 1),),
        {"i1": archive},
        ("dominant", "dominated"),
    )
    values = snapshot.instance_hypervolumes["i1"]
    assert values["dominant"] > values["dominated"]
    assert snapshot.instance_ranks["i1"] == {
        "dominant": pytest.approx(1.0),
        "dominated": pytest.approx(2.0),
    }


def test_historical_ranking_rejects_missing_or_misaligned_archives():
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    result = EvaluationResult("a", context, {"i1": np.ones((1, 2))}, 1)
    with pytest.raises(ValueError, match="results and archives"):
        rank_historical((), {}, ())
    with pytest.raises(ValueError, match="instances"):
        rank_historical((result,), {"other": empty_archive("ctx/other")}, ("a",))


def test_historical_ranking_requires_the_same_cohort_per_instance():
    context = EvaluationContext("ctx", ("i1", "i2"), "moead", 1, "b1")
    result = EvaluationResult(
        "b",
        context,
        {"i1": np.ones((1, 2)), "i2": np.ones((1, 2))},
        1,
    )
    first = add_front(empty_archive(context.archive_id("i1")), "a", np.ones((1, 2)))
    second = add_front(empty_archive(context.archive_id("i2")), "c", np.ones((1, 2)))
    with pytest.raises(ValueError, match="same candidate cohort"):
        rank_historical((result,), {"i1": first, "i2": second}, ("a", "b"))


def test_historical_candidate_changes_nadir_without_entering_active_ranks():
    from mohh.core.identity import config_id

    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    archive = empty_archive(context.archive_id("i1"))
    archive = add_front(archive, "active-a", np.array([[1.0, 8.0]]))
    archive = add_front(archive, "active-b", np.array([[4.0, 4.0]]))
    archive = add_front(archive, "removed", np.array([[10.0, 1.0]]))
    snapshot = rank_historical(
        (EvaluationResult("active-c", context, {"i1": np.array([[2.0, 6.0]])}, 1),),
        {"i1": archive},
        ("active-a", "active-b", "active-c"),
    )
    assert snapshot.instance_nadirs["i1"].tolist() == [4.0, 8.0]
    assert snapshot.candidate_ids == ("active-a", "active-b", "active-c")
    assert "removed" not in snapshot.instance_ranks["i1"]
    complete_archive = add_front(archive, "active-c", np.array([[2.0, 6.0]]))
    assert snapshot.instance_archive_ids["i1"] == (
        "historical-archive-v1:" + config_id(complete_archive.to_payload())
    )
    without_removed_archive = add_front(
        empty_archive(context.archive_id("i1")), "active-a", np.array([[1.0, 8.0]])
    )
    without_removed_archive = add_front(
        without_removed_archive, "active-b", np.array([[4.0, 4.0]])
    )
    without_removed = rank_historical(
        (EvaluationResult("active-c", context, {"i1": np.array([[2.0, 6.0]])}, 1),),
        {"i1": without_removed_archive},
        ("active-a", "active-b", "active-c"),
    )
    assert snapshot.instance_archive_ids != without_removed.instance_archive_ids
    assert snapshot.snapshot_id != without_removed.snapshot_id
    assert all(
        np.array_equal(
            snapshot.instance_nadirs[instance],
            without_removed.instance_nadirs[instance],
        )
        for instance in snapshot.instance_nadirs
    )
    assert snapshot.instance_hypervolumes == without_removed.instance_hypervolumes
    assert snapshot.instance_ranks == without_removed.instance_ranks
    assert snapshot.fitness == without_removed.fitness


def test_historical_multi_instance_ranks_only_the_active_cohort():
    context = EvaluationContext("ctx", ("i1", "i2"), "moead", 1, "b1")
    fronts = {
        "active-a": (np.array([[1.0, 8.0]]), np.array([[2.0, 5.0]])),
        "active-b": (np.array([[4.0, 4.0]]), np.array([[4.0, 4.0]])),
        "removed": (np.array([[10.0, 1.0]]), np.array([[1.0, 10.0]])),
    }
    archives = {
        instance: empty_archive(context.archive_id(instance))
        for instance in context.instance_ids
    }
    for candidate, candidate_fronts in fronts.items():
        for instance, front in zip(context.instance_ids, candidate_fronts, strict=True):
            archives[instance] = add_front(archives[instance], candidate, front)
    snapshot = rank_historical(
        (
            EvaluationResult(
                "active-c",
                context,
                {"i1": np.array([[2.0, 6.0]]), "i2": np.array([[6.0, 2.0]])},
                1,
            ),
        ),
        archives,
        ("active-a", "active-b", "active-c"),
    )

    assert snapshot.candidate_ids == ("active-a", "active-b", "active-c")
    assert snapshot.instance_nadirs["i1"].tolist() == [4.0, 8.0]
    assert snapshot.instance_nadirs["i2"].tolist() == [6.0, 5.0]
    assert snapshot.instance_ranks["i1"] == {
        "active-a": 2.0,
        "active-b": 3.0,
        "active-c": 1.0,
    }
    assert snapshot.instance_ranks["i2"] == {
        "active-a": 2.0,
        "active-b": 1.0,
        "active-c": 3.0,
    }
    assert snapshot.fitness == {
        "active-a": 2.0,
        "active-b": 2.0,
        "active-c": 2.0,
    }
    assert set(snapshot.instance_archive_ids) == {"i1", "i2"}


@pytest.mark.parametrize(
    "different",
    (
        EvaluationContext("ctx", ("i1",), "moead", 2, "b1"),
        EvaluationContext("ctx", ("i1",), "nsga2", 1, "b1"),
        EvaluationContext("ctx", ("i1",), "moead", 1, "b2"),
        EvaluationContext("other", ("i1",), "moead", 1, "b1"),
    ),
)
def test_historical_ranking_rejects_archives_from_another_context(different):
    context = EvaluationContext("ctx", ("i1",), "moead", 1, "b1")
    archive = add_front(
        empty_archive(different.archive_id("i1")), "a", np.array([[1.0, 2.0]])
    )
    result = EvaluationResult("a", context, {"i1": np.array([[1.0, 2.0]])}, 1)
    with pytest.raises(ValueError, match="archive context"):
        rank_historical((result,), {"i1": archive}, ("a",))


def test_ranking_snapshot_defensively_freezes_arrays_and_mappings():
    snapshot = rank_cohort({"a": np.array([[1.0, 2.0]])})
    with pytest.raises(ValueError):
        snapshot.consolidated_front[0, 0] = 9.0
    with pytest.raises(TypeError):
        snapshot.fitness["new"] = 1.0


def test_ranking_snapshot_rejects_misaligned_candidate_maps():
    with pytest.raises(ValueError, match="keys must match"):
        RankingSnapshot(
            ("a",),
            np.ones((1, 2)),
            np.ones(2),
            {"b": 1.0},
            {"a": 1.0},
            {"a": 1.0},
        )
