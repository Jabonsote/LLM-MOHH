"""Capture pymoo's evaluated initial cohort without changing its decisions."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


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


def _copy_matrix(values: Any, name: str) -> NDArray[Any]:
    matrix = np.array(values, copy=True)
    if matrix.ndim != 2 or not len(matrix):
        raise ValueError(f"{name} must be a nonempty matrix")
    return matrix
