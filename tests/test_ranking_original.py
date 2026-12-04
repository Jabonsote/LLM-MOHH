"""Tests for the shared ranking snapshot pipeline."""

import numpy as np
import pytest

from mohh.ranking import rank_cohort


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
