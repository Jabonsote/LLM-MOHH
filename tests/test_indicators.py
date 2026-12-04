"""Contract tests for explicit indicator profiles."""

import numpy as np
import pytest

from mohh.indicators import morales_hypervolume


def test_morales_hypervolume_delegates_without_normalization():
    front = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]])
    assert morales_hypervolume(front, np.array([4.0, 4.0])) == pytest.approx(6.0)


def test_morales_hypervolume_rejects_incompatible_dimensions():
    with pytest.raises(ValueError):
        morales_hypervolume(np.ones((2, 2)), np.ones(3))
