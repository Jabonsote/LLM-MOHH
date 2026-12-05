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

    def __call__(self, population: Any) -> None:
        if self.solutions is None:
            self.solutions = _copy_matrix(population.get("X"), "initial solutions")
            self.objectives = _copy_matrix(
                population.get("F"), "initial objective values"
            )
            if len(self.solutions) != len(self.objectives):
                raise ValueError(
                    "initial solutions and objectives must have matching rows"
                )
        if self.callback is not None:
            self.callback(population)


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
    if matrix.ndim != 2 or not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return matrix
