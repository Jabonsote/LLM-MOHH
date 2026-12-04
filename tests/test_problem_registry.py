"""Tests for explicit problem composition."""

import numpy as np
import pytest

from mohh.problems import MQAP, ProblemRegistry


def test_problem_registry_builds_injected_problem():
    registry = ProblemRegistry().register("mqap", MQAP)
    problem = registry.build(
        "mqap",
        distance=np.array([[0, 1], [1, 0]]),
        flows=np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    assert problem.n_obj == 2
    assert registry.names() == ("mqap",)


def test_problem_registry_rejects_duplicates_and_unknowns():
    registry = ProblemRegistry().register("mqap", MQAP)
    with pytest.raises(ValueError, match="already"):
        registry.register("mqap", MQAP)
    with pytest.raises(ValueError, match="unknown"):
        registry.build("missing")
