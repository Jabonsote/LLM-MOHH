"""Equivalence proofs for the optimized nondominated filter and archive.

Each optimized helper is compared against an independent naive reference
implementation, both element-wise and in row order, on seeded random and
hand-picked degenerate inputs.
"""

import numpy as np
import pytest

from mohh.core.fronts import nondominated, update_front
from mohh.ranking import ArchiveState, add_front, empty_archive
from mohh.ranking._archive_arrays import consolidate

# --------------------------------------------------------------------------
# Naive references (written independently of the production implementations)
# --------------------------------------------------------------------------


def _reference_nondominated(values):
    """Literal O(n^2) definition: keep first occurrences that nobody dominates."""
    points = np.asarray(values, dtype=np.float64)
    kept = []
    for index, point in enumerate(points):
        dominated = any(
            bool(np.all(other <= point)) and bool(np.any(other < point))
            for other in points
        )
        duplicate = any(np.array_equal(point, earlier) for earlier in points[:index])
        if not dominated and not duplicate:
            kept.append(point)
    return np.asarray(kept, dtype=np.float64)


def _reference_consolidate(fronts):
    combined = np.vstack(list(fronts))
    if len(combined) == 1:
        return combined
    return _reference_nondominated(combined)


def _random_front(rng, rows, columns):
    return rng.random((rows, columns)) * 10.0


def _front_cases():
    """Seeded fronts covering duplicates, dominated points, ties and degenerates."""
    rng = np.random.default_rng(20240517)
    cases = {}
    for index, (rows, columns) in enumerate(
        [(1, 2), (1, 5), (2, 2), (15, 2), (40, 3), (60, 4), (7, 6)]
    ):
        cases[f"random-{index}-{rows}x{columns}"] = _random_front(rng, rows, columns)
    # Every row duplicated, several times over.
    base = _random_front(rng, 4, 2)
    cases["duplicated"] = np.repeat(base, 4, axis=0)
    # A staircase front plus points that dominate / are dominated by it.
    staircase = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 3.0], [4.0, 2.0], [5.0, 1.0]])
    cases["dominated-mix"] = np.vstack(
        (staircase, staircase + 1.0, staircase[[0, 2, 4]], [[0.5, 6.0]])
    )
    # Ties on a single coordinate (weak dominance must not remove them).
    cases["ties"] = np.array(
        [[1.0, 3.0], [1.0, 2.0], [2.0, 2.0], [1.0, 2.0], [3.0, 3.0], [2.0, 2.0]]
    )
    # Small integer grid: many exact ties and duplicates.
    cases["integer-grid"] = rng.integers(0, 3, size=(25, 2)).astype(np.float64)
    cases["integer-grid-3d"] = rng.integers(0, 2, size=(20, 3)).astype(np.float64)
    # Single point, and a single point repeated.
    cases["single"] = np.array([[2.0, 1.0]])
    cases["single-repeated"] = np.array([[2.0, 1.0]] * 3)
    # All mutually nondominated (nothing must be dropped).
    grid = np.linspace(0.0, 1.0, 12)
    cases["all-nondominated"] = np.column_stack((grid, 1.0 - grid))
    # Everything dominated by one point, which appears last.
    cases["one-dominator-last"] = np.vstack(
        (np.array([[3.0, 3.0], [4.0, 4.0]]), np.array([[1.0, 1.0]]))
    )
    return cases


# --------------------------------------------------------------------------
# nondominated: equivalence
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(_front_cases()))
def test_nondominated_matches_reference_element_wise_and_in_order(name):
    points = _front_cases()[name]
    expected = _reference_nondominated(points)
    actual = nondominated(points)

    assert actual.dtype == np.float64
    assert actual.shape == expected.shape
    assert np.array_equal(actual, expected)
    # Row order matters for the hashed archive snapshot.
    assert [row.tolist() for row in actual] == [row.tolist() for row in expected]


@pytest.mark.parametrize("seed", range(30))
def test_nondominated_matches_reference_on_seeded_random_fronts(seed):
    rng = np.random.default_rng(seed)
    rows, columns = int(rng.integers(1, 20)), int(rng.integers(2, 5))
    if seed % 3 == 0:
        points = rng.integers(0, 4, size=(rows, columns)).astype(np.float64)
    elif seed % 3 == 1:
        points = np.repeat(_random_front(rng, 1, columns), rows, axis=0)
    else:
        points = _random_front(rng, rows, columns)

    expected = _reference_nondominated(points)
    actual = nondominated(points)
    assert np.array_equal(actual, expected)
    assert [row.tolist() for row in actual] == [row.tolist() for row in expected]


def test_nondominated_keeps_first_occurrence_of_duplicates():
    points = np.array([[3.0, 1.0], [1.0, 3.0], [3.0, 1.0], [2.0, 2.0], [1.0, 3.0]])
    assert nondominated(points).tolist() == [[3.0, 1.0], [1.0, 3.0], [2.0, 2.0]]


def test_nondominated_preserves_row_order_of_the_input():
    points = np.array([[5.0, 1.0], [4.0, 2.0], [3.0, 3.0], [2.0, 4.0], [1.0, 5.0]])
    assert nondominated(points).tolist() == points.tolist()


def test_nondominated_single_point_and_repeated_single_point():
    assert nondominated(np.array([[2.0, 1.0]])).tolist() == [[2.0, 1.0]]
    assert nondominated(np.array([[2.0, 1.0]] * 3)).tolist() == [[2.0, 1.0]]


def test_nondominated_returns_float64_for_integer_input():
    result = nondominated(np.array([[1, 2], [2, 1]]))
    assert result.dtype == np.float64
    assert result.tolist() == [[1.0, 2.0], [2.0, 1.0]]


@pytest.mark.parametrize(
    "values",
    [np.empty((0, 2)), np.empty((3, 0)), np.array([[1.0, np.nan]]), np.array([1.0])],
)
def test_nondominated_keeps_its_validation(values):
    with pytest.raises(ValueError):
        nondominated(values)


def test_nondominated_does_not_modify_its_input():
    points = np.array([[1.0, 3.0], [3.0, 1.0], [2.0, 2.0], [1.0, 3.0]])
    before = points.copy()
    nondominated(points)
    assert np.array_equal(points, before)


def test_update_front_matches_reference_on_seeded_pairs():
    rng = np.random.default_rng(7)
    for _ in range(15):
        left = _random_front(rng, int(rng.integers(1, 8)), 3)
        right = _random_front(rng, int(rng.integers(1, 8)), 3)
        expected = _reference_nondominated(np.vstack((left, right)))
        assert np.array_equal(update_front(left, right), expected)


# --------------------------------------------------------------------------
# consolidate: equivalence
# --------------------------------------------------------------------------


def _front_mapping_cases():
    rng = np.random.default_rng(99)
    return {
        "single-front": {"a": np.array([[1.0, 2.0], [2.0, 1.0]])},
        "single-front-with-internal-duplicates": {
            "a": np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 3.0]])
        },
        "two-fronts": {
            "a": np.array([[1.0, 4.0], [4.0, 1.0]]),
            "b": np.array([[2.0, 2.0], [4.0, 4.0]]),
        },
        "duplicates-across-fronts": {
            "a": np.array([[1.0, 4.0], [2.0, 2.0]]),
            "b": np.array([[2.0, 2.0], [3.0, 3.0]]),
            "c": np.array([[1.0, 4.0]]),
        },
        "random-mixed-widths": {
            f"candidate-{index}": _random_front(rng, int(rng.integers(1, 6)), 2)
            for index in range(6)
        },
        "dominance-chain": {
            "worst": np.array([[5.0, 5.0]]),
            "middle": np.array([[3.0, 3.0]]),
            "best": np.array([[1.0, 1.0]]),
        },
    }


@pytest.mark.parametrize("name", list(_front_mapping_cases()))
def test_consolidate_matches_reference_element_wise_and_in_order(name):
    fronts = _front_mapping_cases()[name]
    expected = _reference_consolidate(fronts.values())
    actual = consolidate(fronts.values())
    assert np.array_equal(actual, expected)
    assert [row.tolist() for row in actual] == [row.tolist() for row in expected]


def test_consolidate_rejects_an_empty_mapping():
    with pytest.raises(ValueError, match="at least one front"):
        consolidate([])


def test_consolidate_single_row_is_returned_verbatim():
    front = np.array([[3.0, 3.0]])
    assert np.array_equal(consolidate([front]), front)


def test_consolidate_single_front_filters_its_own_rows():
    # Matches the historical behaviour: one multi-row front is still filtered.
    front = np.array([[3.0, 3.0], [1.0, 2.0], [1.0, 2.0]])
    assert consolidate([front]).tolist() == [[1.0, 2.0]]


# --------------------------------------------------------------------------
# Archive: add_front equals a naive full recompute, payloads stay stable
# --------------------------------------------------------------------------


def _naive_archive(context_id, fronts):
    consolidated = _reference_consolidate(fronts.values())
    reference = np.max(consolidated, axis=0) if len(consolidated) else np.empty((0,))
    return ArchiveState(context_id, dict(fronts), consolidated, reference)


def test_add_front_equals_naive_full_recompute():
    rng = np.random.default_rng(1234)
    archive = empty_archive("ctx")
    fronts = {}
    for step in range(8):
        candidate = f"candidate-{step}"
        front = _random_front(rng, int(rng.integers(1, 5)), 2)
        fronts[candidate] = front
        archive = add_front(archive, candidate, front)

        naive = _naive_archive("ctx", fronts)
        assert np.array_equal(archive.consolidated, naive.consolidated)
        assert [row.tolist() for row in archive.consolidated] == [
            row.tolist() for row in naive.consolidated
        ]
        assert np.array_equal(archive.nadir, naive.nadir)
        assert archive.to_payload() == naive.to_payload()


def test_add_front_replacing_a_candidate_equals_naive_recompute():
    archive = empty_archive("ctx")
    fronts = {}
    for candidate, front in (
        ("a", np.array([[1.0, 4.0]])),
        ("b", np.array([[2.0, 2.0]])),
        ("a", np.array([[5.0, 5.0]])),
    ):
        fronts[candidate] = front
        archive = add_front(archive, candidate, front)
        naive = _naive_archive("ctx", fronts)
        assert np.array_equal(archive.consolidated, naive.consolidated)
        assert np.array_equal(archive.nadir, naive.nadir)


def test_add_front_keeps_duplicates_across_candidates_and_order():
    archive = add_front(empty_archive("ctx"), "b", np.array([[2.0, 2.0]]))
    archive = add_front(archive, "a", np.array([[2.0, 2.0], [1.0, 3.0]]))
    # Insertion order of the mapping defines the row order of the snapshot.
    assert archive.consolidated.tolist() == [[2.0, 2.0], [1.0, 3.0]]
    assert archive.nadir.tolist() == [2.0, 3.0]


@pytest.mark.parametrize(
    ("steps", "expected_payload"),
    [
        (
            [("a", [[1.0, 4.0], [4.0, 1.0]])],
            {
                "context_id": "ctx",
                "fronts": {"a": [[1.0, 4.0], [4.0, 1.0]]},
                "consolidated": [[1.0, 4.0], [4.0, 1.0]],
                "nadir": [4.0, 4.0],
            },
        ),
        (
            [("a", [[1.0, 4.0], [4.0, 1.0]]), ("b", [[2.0, 2.0]])],
            {
                "context_id": "ctx",
                "fronts": {
                    "a": [[1.0, 4.0], [4.0, 1.0]],
                    "b": [[2.0, 2.0]],
                },
                "consolidated": [[1.0, 4.0], [4.0, 1.0], [2.0, 2.0]],
                "nadir": [4.0, 4.0],
            },
        ),
        (
            [("a", [[1.0, 4.0]]), ("b", [[2.0, 2.0]]), ("a", [[5.0, 5.0]])],
            {
                "context_id": "ctx",
                "fronts": {"a": [[5.0, 5.0]], "b": [[2.0, 2.0]]},
                "consolidated": [[2.0, 2.0]],
                "nadir": [2.0, 2.0],
            },
        ),
        (
            [("a", [[3.0, 3.0], [1.0, 2.0], [1.0, 2.0]])],
            {
                "context_id": "ctx",
                "fronts": {"a": [[3.0, 3.0], [1.0, 2.0], [1.0, 2.0]]},
                "consolidated": [[1.0, 2.0]],
                "nadir": [1.0, 2.0],
            },
        ),
    ],
)
def test_to_payload_is_unchanged_for_known_inputs(steps, expected_payload):
    archive = empty_archive("ctx")
    for candidate, front in steps:
        archive = add_front(archive, candidate, np.array(front, dtype=np.float64))
    assert archive.to_payload() == expected_payload


def test_public_constructor_still_validates_derived_values():
    fronts = {"a": np.array([[1.0, 2.0]])}
    with pytest.raises(ValueError, match="consolidated front"):
        ArchiveState("ctx", fronts, np.array([[9.0, 9.0]]), np.array([9.0, 9.0]))
    with pytest.raises(ValueError, match="nadir"):
        ArchiveState("ctx", fronts, np.array([[1.0, 2.0]]), np.array([9.0, 9.0]))


def test_from_payload_still_validates_derived_values():
    archive = add_front(empty_archive("ctx"), "a", np.array([[1.0, 2.0], [2.0, 1.0]]))
    payload = archive.to_payload()
    payload["consolidated"] = [[1.0, 2.0]]
    with pytest.raises(ValueError, match="consolidated front"):
        ArchiveState.from_payload(payload)


def test_add_front_returns_immutable_snapshot():
    archive = add_front(empty_archive("ctx"), "a", np.array([[1.0, 2.0]]))
    assert archive.consolidated.flags.writeable is False
    assert archive.nadir.flags.writeable is False
    assert archive.fronts["a"].flags.writeable is False
    with pytest.raises(TypeError):
        archive.fronts["b"] = np.array([[1.0, 1.0]])
