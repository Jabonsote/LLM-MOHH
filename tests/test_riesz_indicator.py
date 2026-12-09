"""Tests for the Riesz s-energy indicator and indicator-driven ranking."""

import numpy as np
import pytest

from mohh.indicators import RIESZ_DISTANCES, riesz_energy
from mohh.ranking.original import rank_cohort
from mohh.ranking.positions import ascending_positions, descending_positions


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


def test_average_positions_keep_ties_and_orientation():
    assert descending_positions((3.0, 1.0, 3.0)) == (1.5, 3.0, 1.5)
    assert ascending_positions((1.0, 3.0, 1.0)) == (1.5, 3.0, 1.5)
