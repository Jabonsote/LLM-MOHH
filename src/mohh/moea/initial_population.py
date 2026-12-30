"""Capture pymoo's evaluated initial cohort without changing its decisions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]


@dataclass
class InitialPopulationRecorder:
    """Copy the first evaluated cohort and then delegate existing callbacks."""

    callback: Callable[[Any], None] | None = None
    solutions: NDArray[Any] | None = None
    objectives: NDArray[Any] | None = None
    capture_error: str | None = None

    def __call__(self, population: Any) -> None:
        if self.solutions is None and self.capture_error is None:
            self._capture(population)
        if self.callback is not None:
            self.callback(population)

    def _capture(self, population: Any) -> None:
        try:
            solutions = _copy_matrix(population.get("X"), "initial solutions")
            objectives = _copy_matrix(population.get("F"), "initial objective values")
            if len(solutions) != len(objectives):
                raise ValueError("initial cohort matrices must have matching rows")
            self.solutions = solutions
            self.objectives = objectives
        except Exception as error:
            self.capture_error = f"{type(error).__name__}: {error}"


def record_initial_evaluation(algorithm: Any) -> InitialPopulationRecorder:
    """Attach a passive evaluator observer while retaining its existing callback."""
    evaluator = getattr(algorithm, "evaluator", None)
    if evaluator is None:
        raise TypeError("pymoo algorithm must expose an evaluator callback")
    recorder = InitialPopulationRecorder(getattr(evaluator, "callback", None))
    evaluator.callback = recorder
    return recorder


class FixedPopulationSampling(Sampling):  # type: ignore[misc]
    """Supply the same immutable decision cohort to any compatible MOEA."""

    def __init__(self, population: NDArray[Any]) -> None:
        super().__init__()
        cohort = np.array(population, copy=True)
        if cohort.ndim != 2 or not len(cohort):
            raise ValueError("fixed initial population must be a nonempty matrix")
        if not np.issubdtype(cohort.dtype, np.integer):
            raise ValueError("fixed permutation population must contain integers")
        cohort.setflags(write=False)
        self._population = cohort
        self._validated_n_var: int | None = None

    def _do(self, problem: Any, n_samples: int, *args: Any, **kwargs: Any) -> Any:
        if n_samples != len(self._population):
            raise ValueError(
                "evaluator requested a different initial population size "
                f"(requested={n_samples}, supplied={len(self._population)})"
            )
        if self._population.shape[1] != problem.n_var:
            raise ValueError("fixed initial population width does not match problem")
        if self._validated_n_var != problem.n_var:
            if np.any(self._population < 0) or np.any(
                self._population >= problem.n_var
            ):
                raise ValueError("fixed initial population contains invalid decisions")
            if any(len(np.unique(row)) != problem.n_var for row in self._population):
                raise ValueError(
                    "fixed initial population contains invalid permutations"
                )
            self._validated_n_var = int(problem.n_var)
        return np.array(self._population, copy=True)


def fixed_population_sampling(population: NDArray[Any]) -> Sampling:
    """Build a reusable sampler from a persisted initial decision matrix."""
    return FixedPopulationSampling(population)


def _copy_matrix(values: Any, name: str) -> NDArray[Any]:
    matrix = np.array(values, copy=True)
    if matrix.ndim != 2 or not len(matrix):
        raise ValueError(f"{name} must be a nonempty matrix")
    return matrix
