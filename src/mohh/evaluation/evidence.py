"""Per-instance evidence captured while evaluating a candidate."""

import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy

__all__ = ["CandidateInstanceResult", "InitialPopulationSnapshot"]


@dataclass(frozen=True)
class InitialPopulationSnapshot:
    """Immutable initial MOEA decisions and objectives for one instance."""

    population: NDArray[np.generic]
    objectives: NDArray[np.float64]
    content_sha256: str = ""

    def __post_init__(self) -> None:
        population = immutable_copy(self.population)
        objectives = immutable_copy(self.objectives, dtype=np.float64)
        if (
            population.ndim != 2
            or not len(population)
            or objectives.ndim != 2
            or objectives.shape[0] != population.shape[0]
            or not objectives.shape[1]
            or not np.issubdtype(population.dtype, np.number)
            or not np.isfinite(population).all()
            or not np.isfinite(objectives).all()
        ):
            raise ValueError(
                "initial population and objectives must be finite matrices"
            )
        digest = _initial_population_digest(population, objectives)
        if self.content_sha256 and self.content_sha256 != digest:
            raise ValueError("initial population content identity does not match")
        object.__setattr__(self, "population", population)
        object.__setattr__(self, "objectives", objectives)
        object.__setattr__(self, "content_sha256", digest)


def _initial_population_digest(
    population: NDArray[np.generic], objectives: NDArray[np.float64]
) -> str:
    digest = hashlib.sha256()
    for array in (population, objectives):
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class CandidateInstanceResult:
    """Unrounded decision set and reference counts for one candidate/instance."""

    solutions: NDArray[np.generic]
    weak_non_dominated: int
    unique_solutions: int
    strong_non_dominated: int

    def __post_init__(self) -> None:
        solutions = np.array(self.solutions, copy=True)
        if solutions.ndim != 2 or not len(solutions):
            raise ValueError("candidate solutions must be a nonempty matrix")
        if (
            not np.issubdtype(solutions.dtype, np.number)
            or not np.isfinite(solutions).all()
        ):
            raise ValueError("candidate solutions must contain finite numeric values")
        counts = (
            self.weak_non_dominated,
            self.unique_solutions,
            self.strong_non_dominated,
        )
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("candidate solution counts must be positive integers")
        if self.weak_non_dominated != len(solutions):
            raise ValueError("weak count must match the stored decision set")
        if self.unique_solutions != len(np.unique(solutions, axis=0)):
            raise ValueError("unique count must match the stored decision set")
        solutions.setflags(write=False)
        object.__setattr__(self, "solutions", solutions)
