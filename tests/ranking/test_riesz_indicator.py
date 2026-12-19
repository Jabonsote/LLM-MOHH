"""Tests for the Riesz indicators and indicator-driven ranking."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from mohh.analysis.pof.indicators import evaluate_front
from mohh.analysis.pof.io import PofFile
from mohh.core.pof_format import PofMetadata
from mohh.indicators import RIESZ_DISTANCES, potential_energy, riesz_energy
from mohh.ranking.original import rank_cohort
from mohh.ranking.positions import ascending_positions, descending_positions


def _reference_potential_energy(pfa: np.ndarray) -> float:
    """Direct pairwise Riesz reference used to check the vectorized kernel."""

    def riesz_kernel(x, y, s):
        if np.all(x == y):
            return 0
        return 1 / np.power(np.linalg.norm(x - y), s)

    m = pfa.shape[1]
    pairwise_kernels = pdist(pfa, lambda u, v: riesz_kernel(u, v, m + 1))
    matrix = squareform(pairwise_kernels)
    return float(np.log(1 + np.sum(matrix)))


def test_riesz_energy_penalizes_clustered_points():
    uniform = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    clustered = np.array([[0.0, 1.0], [0.01, 0.99], [1.0, 0.0]])

    assert riesz_energy(uniform) < riesz_energy(clustered)


def test_riesz_energy_is_zero_for_a_single_point():
    assert riesz_energy(np.array([[0.5, 0.5]])) == 0.0


def test_riesz_energy_rejects_invalid_fronts_and_parameters():
    with pytest.raises(ValueError, match="nonempty finite"):
        riesz_energy(np.empty((0, 2)))
    with pytest.raises(ValueError, match="distance"):
        riesz_energy(np.array([[0.0, 0.0], [1.0, 1.0]]), distance="unknown")
    with pytest.raises(ValueError, match="minkowski"):
        riesz_energy(np.array([[0.0, 0.0], [1.0, 1.0]]), distance="minkowski")


def test_riesz_energy_supports_every_declared_distance():
    front = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]])
    for distance in RIESZ_DISTANCES:
        if distance == "minkowski":
            value = riesz_energy(front, distance=distance, p_minkowski=2)
        else:
            value = riesz_energy(front, distance=distance)
        assert np.isfinite(value)


def test_rank_cohort_ranks_riesz_in_ascending_order():
    fronts = {
        "clustered": np.array([[0.0, 1.0], [0.01, 0.99], [1.0, 0.0]]),
        "uniform": np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
    }

    snapshot = rank_cohort(fronts, indicator="riesz")

    assert snapshot.indicator == "riesz"
    assert snapshot.ranks["uniform"] < snapshot.ranks["clustered"]


def test_rank_cohort_defaults_to_hypervolume():
    snapshot = rank_cohort({"a": np.array([[0.0, 1.0], [1.0, 0.0]])})

    assert snapshot.indicator == "hypervolume"


def test_rank_cohort_rejects_unknown_indicator():
    with pytest.raises(ValueError, match="indicator"):
        rank_cohort({"a": np.array([[0.0, 1.0]])}, indicator="igd")


def test_potential_energy_matches_reference_definition_exactly():
    fronts = [
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]]),
        np.array([[100.0, 900.0], [500.0, 500.0], [900.0, 100.0]]),
        np.array([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [1.0, 0.0, 1.0]]),
    ]
    for front in fronts:
        assert potential_energy(front) == pytest.approx(
            _reference_potential_energy(front), rel=1e-12, abs=1e-12
        )


def test_potential_energy_treats_duplicates_as_zero_kernel():
    front = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]])
    assert potential_energy(front) == pytest.approx(
        _reference_potential_energy(front), rel=1e-12, abs=1e-12
    )
    # The generic s-energy instead turns a zero distance into an epsilon one.
    assert riesz_energy(front, s=3.0, normalize=False) > 1e40


def test_potential_energy_is_zero_below_two_points():
    assert potential_energy(np.array([[1.0, 2.0]])) == 0.0
    assert potential_energy(np.empty((0, 2))) == 0.0


def test_evaluate_front_uses_normalized_potential_energy_by_default():
    # Raw mQAP-scale objectives: the unnormalized potential collapses to ~0,
    # while the Morales-normalized potential is informative.
    points = np.array(
        [
            [4_000_000.0, 2_000_000.0],
            [3_000_000.0, 3_000_000.0],
            [2_000_000.0, 4_000_000.0],
        ]
    )
    pof = PofFile(
        Path("front.pof"),
        3,
        2,
        points,
        PofMetadata("P1", 2, 105, "moead", "0", "all", "budget", "candidate"),
    )
    result = evaluate_front(pof, filter_nondominated=False)
    assert result.riesz_definition == "potential_energy_normalized"
    assert result.riesz_s == 3.0
    assert potential_energy(points) < 1e-9  # raw collapses at this scale
    low = points.min(axis=0)
    high = points.max(axis=0)
    normalized = (points - low) / (high - low)
    assert result.riesz_energy == pytest.approx(potential_energy(normalized))
    assert result.riesz_bounds == (tuple(low.tolist()), tuple(high.tolist()))


def test_evaluate_front_accepts_explicit_consolidated_bounds():
    points = np.array([[100.0, 900.0], [500.0, 500.0], [900.0, 100.0]])
    pof = PofFile(Path("front.pof"), 3, 2, points)
    bounds = ((0.0, 0.0), (1000.0, 1000.0))
    result = evaluate_front(pof, filter_nondominated=False, riesz_bounds=bounds)
    assert result.riesz_bounds == bounds
    assert result.riesz_energy == pytest.approx(potential_energy(points / 1000.0))


def test_average_positions_keep_ties_and_orientation():
    assert descending_positions((3.0, 1.0, 3.0)) == (1.5, 3.0, 1.5)
    assert ascending_positions((1.0, 3.0, 1.0)) == (1.5, 3.0, 1.5)
