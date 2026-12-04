"""Historical archive tests for one isolated ranking context."""

import numpy as np
import pytest

from mohh.ranking import add_front, empty_archive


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


def test_archive_rejects_incompatible_replacement():
    archive = add_front(empty_archive("context"), "a", np.ones((1, 2)))
    with pytest.raises(ValueError):
        add_front(archive, "a", np.ones((1, 3)))


def test_replacing_a_candidate_recomputes_from_all_candidate_fronts():
    archive = empty_archive("context")
    archive = add_front(archive, "a", np.array([[1.0, 4.0]]))
    archive = add_front(archive, "b", np.array([[2.0, 2.0]]))
    updated = add_front(archive, "a", np.array([[5.0, 5.0]]))
    assert np.array_equal(updated.consolidated, np.array([[2.0, 2.0]]))
