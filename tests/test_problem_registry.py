"""Tests for explicit problem composition."""

import numpy as np
import pytest

from mohh.problems import MQAP, ProblemRegistry, default_problem_registry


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


def test_problem_registry_rejects_whitespace_names():
    with pytest.raises(ValueError, match="name"):
        ProblemRegistry().register(" ", MQAP)


def test_problem_registry_validates_registration_and_preserves_builder_errors():
    with pytest.raises(ValueError, match="name"):
        ProblemRegistry().register("", MQAP)
    with pytest.raises(TypeError, match="callable"):
        ProblemRegistry().register("invalid", object())

    def failing(**_parameters):
        raise KeyError("builder parameter")

    with pytest.raises(KeyError, match="builder parameter"):
        ProblemRegistry().register("failing", failing).build("failing")


def test_default_problem_registry_isolated_and_explicit():
    first = default_problem_registry()
    second = default_problem_registry()
    assert first.names() == ("mqap",)
    assert first.names() == second.names()


def test_problem_registry_rejects_invalid_initial_values_and_build_results():
    with pytest.raises(ValueError, match="names"):
        ProblemRegistry({1: MQAP})
    with pytest.raises(TypeError, match="callable"):
        ProblemRegistry({"invalid": object()})
    with pytest.raises(TypeError, match="incompatible"):
        ProblemRegistry().register("invalid", lambda: object()).build("invalid")


def test_problem_registry_requires_declared_representation():
    class UnlabeledProblem:
        n_var = 2
        n_obj = 2

        def evaluate(self, solution):
            return np.asarray(solution)

    with pytest.raises(TypeError, match="incompatible"):
        ProblemRegistry().register("unlabeled", UnlabeledProblem).build("unlabeled")
