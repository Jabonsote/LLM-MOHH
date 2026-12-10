"""Historical archive tests for one isolated ranking context."""

import numpy as np
import pytest

from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.ranking import ArchiveState, add_front, empty_archive, rank_historical


def test_archive_consolidates_nondominated_fronts_without_mutating_previous_state():
    first = add_front(
        empty_archive("train-1/moead"), "a", np.array([[1.0, 4.0], [4.0, 1.0]])
    )
    second = add_front(first, "b", np.array([[2.0, 2.0]]))
    assert set(first.fronts) == {"a"}
    assert set(second.fronts) == {"a", "b"}
    assert second.consolidated.shape == (3, 2)
    assert not second.consolidated.flags.writeable
    assert np.array_equal(first.consolidated, np.array([[1.0, 4.0], [4.0, 1.0]]))
    assert not first.nadir.flags.writeable


def test_archive_accepts_new_objective_counts_per_candidate():
    archive = add_front(empty_archive("context"), "a", np.ones((1, 2)))
    replaced = add_front(archive, "a", np.ones((1, 3)))

    assert replaced.fronts["a"].shape == (1, 3)


@pytest.mark.parametrize("context_id", ["", " ", None, 1])
def test_empty_archive_requires_context_identity(context_id):
    with pytest.raises(ValueError, match="context_id"):
        empty_archive(context_id)


def test_archive_state_validates_direct_construction():
    with pytest.raises(ValueError, match="context_id"):
        ArchiveState(" ", {}, np.empty((0, 0)), np.empty((0,)))
    with pytest.raises(ValueError):
        ArchiveState(
            "ctx",
            {"a": np.ones((1, 2)), "b": np.ones((1, 3))},
            np.ones((1, 2)),
            np.ones(2),
        )


def test_archive_state_rejects_inconsistent_derived_values():
    with pytest.raises(ValueError, match="consolidated front"):
        ArchiveState(
            "ctx",
            {"a": np.array([[1.0, 2.0]])},
            np.array([[2.0, 3.0]]),
            np.array([2.0, 3.0]),
        )
    with pytest.raises(ValueError, match="nadir"):
        ArchiveState(
            "ctx",
            {"a": np.array([[1.0, 2.0]])},
            np.array([[1.0, 2.0]]),
            np.array([9.0, 9.0]),
        )


@pytest.mark.parametrize("candidate_id", ["", " ", None, 1])
def test_archive_rejects_empty_candidate_identity(candidate_id):
    archive = empty_archive("context")
    with pytest.raises(ValueError, match="candidate_id"):
        add_front(archive, candidate_id, np.ones((1, 2)))


@pytest.mark.parametrize(
    "front",
    [np.ones(2), np.empty((0, 2)), np.array([[np.inf, 1.0]])],
)
def test_archive_rejects_invalid_front_matrices(front):
    with pytest.raises(ValueError, match="front"):
        add_front(empty_archive("context"), "candidate", front)


def test_replacing_a_candidate_recomputes_from_all_candidate_fronts():
    archive = empty_archive("context")
    archive = add_front(archive, "a", np.array([[1.0, 4.0]]))
    archive = add_front(archive, "b", np.array([[2.0, 2.0]]))
    updated = add_front(archive, "a", np.array([[5.0, 5.0]]))
    assert np.array_equal(updated.consolidated, np.array([[2.0, 2.0]]))


def test_archive_payload_round_trip_is_immutable_and_verified():
    archive = add_front(empty_archive("ctx"), "candidate", np.array([[1.0, 2.0]]))
    restored = type(archive).from_payload(archive.to_payload())
    assert restored.context_id == archive.context_id
    assert np.array_equal(restored.consolidated, archive.consolidated)
    with pytest.raises(ValueError):
        restored.consolidated[0, 0] = 4.0


def test_archive_payload_rejects_inconsistent_derived_values():
    archive = add_front(empty_archive("ctx"), "candidate", np.array([[1.0, 2.0]]))
    payload = archive.to_payload()
    payload["nadir"] = [[99.0, 99.0]]
    with pytest.raises(ValueError, match="nadir"):
        type(archive).from_payload(payload)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("consolidated", [[1.0, 3.0]], "consolidated front"),
        ("consolidated", [[1.0, 2.0], [3.0, 4.0]], "consolidated front"),
        ("nadir", [1.0], "nadir is inconsistent"),
    ],
)
def test_archive_payload_rejects_manipulated_derived_values(field, value, message):
    archive = add_front(empty_archive("ctx"), "candidate", np.array([[1.0, 2.0]]))
    payload = archive.to_payload()
    payload[field] = value

    with pytest.raises(ValueError, match=message):
        type(archive).from_payload(payload)


def test_archive_payload_rejects_non_mapping_and_inconsistent_empty_values():
    with pytest.raises(ValueError, match="mapping"):
        type(empty_archive("ctx")).from_payload([])
    payload = empty_archive("ctx").to_payload()
    payload["consolidated"] = [[1.0, 2.0]]
    with pytest.raises(ValueError, match="empty archive"):
        type(empty_archive("ctx")).from_payload(payload)


def test_restored_archive_matches_continuous_historical_ranking():
    context = EvaluationContext("ctx", ("instance-a",), "nsga2", 3, "g1")
    first = EvaluationResult("a", context, {"instance-a": np.array([[1.0, 4.0]])}, 2)
    second = EvaluationResult("b", context, {"instance-a": np.array([[2.0, 2.0]])}, 2)
    empty = {"instance-a": empty_archive(context.archive_id("instance-a"))}
    continuous = rank_historical((first, second), empty, ("a", "b"))
    archive = add_front(empty["instance-a"], "a", first.fronts["instance-a"])
    restored = type(archive).from_payload(archive.to_payload())
    resumed = rank_historical((second,), {"instance-a": restored}, ("a", "b"))
    assert resumed.instance_ranks == continuous.instance_ranks
    assert resumed.instance_hypervolumes == continuous.instance_hypervolumes
