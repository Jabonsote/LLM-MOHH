"""Independent mathematical examples, not a historical regression oracle."""

import numpy as np
import pytest

from mohh.core.fronts import hypervolume, nadir, nondominated, update_front


def test_front_dominance_duplicates_and_nadir():
    points = np.array([[1, 3], [2, 2], [3, 1], [3, 3], [1, 3]], dtype=float)
    front = nondominated(points)
    assert front.tolist() == [[1, 3], [2, 2], [3, 1]]
    assert nadir(front).tolist() == [3, 3]
    assert points.tolist()[-1] == [1, 3]


def test_hypervolume_with_independently_calculated_area():
    front = np.array([[1, 3], [2, 2], [3, 1]], dtype=float)
    assert hypervolume(front, np.array([4, 4], dtype=float)) == pytest.approx(6.0)


def test_consolidation_preserves_previous_nondominated_points():
    history = np.array([[1, 3], [3, 1]], dtype=float)
    incoming = np.array([[2, 2], [3, 3]], dtype=float)
    combined = update_front(history, incoming)
    assert combined.tolist() == [[1, 3], [3, 1], [2, 2]]
    assert history.tolist() == [[1, 3], [3, 1]]


def test_three_objective_nadir():
    front = np.array([[1, 2, 5], [2, 1, 3]], dtype=float)
    assert nadir(front).tolist() == [2, 2, 5]


@pytest.mark.parametrize("values", [np.empty((0, 2)), np.array([[1, np.nan]])])
def test_invalid_fronts_are_rejected(values):
    with pytest.raises(ValueError):
        nondominated(values)


def test_reference_box_is_validated():
    with pytest.raises(ValueError, match="weakly dominate"):
        hypervolume(np.array([[2, 3]], dtype=float), np.array([1, 4], dtype=float))


def test_hypervolume_rejects_empty_or_non_finite_inputs():
    with pytest.raises(ValueError):
        hypervolume(np.empty((0, 2)), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        hypervolume(np.array([[1.0, np.nan]]), np.array([2.0, 2.0]))
