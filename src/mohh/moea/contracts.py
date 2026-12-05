"""Shared contracts for multiobjective evolutionary algorithm adapters."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class MoeaResult:
    """Common scientific result independent of the selected MOEA."""

    front: NDArray[np.float64]
    solutions: NDArray[Any]
    evaluations: int
    generations: int
    requested_generations: int
    completed_generations: int
    population_size: int
    seed: int
    status: str
    initial_population: NDArray[Any] | None = None
    initial_objectives: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        """Protect numerical results from mutation after publication."""
        front = np.array(self.front, dtype=np.float64, copy=True)
        solutions = np.array(self.solutions, copy=True)
        initial = _copy_initial_population(self.initial_population)
        initial_objectives = _copy_initial_objectives(
            self.initial_objectives, initial, front.shape[1]
        )
        if (
            front.ndim != 2
            or front.shape[0] == 0
            or front.shape[1] == 0
            or not np.isfinite(front).all()
        ):
            raise ValueError("front must be a nonempty finite matrix")
        if solutions.ndim == 0 or len(solutions) != len(front):
            raise ValueError("solutions and front must have matching rows")
        _validate_solutions(solutions)
        counters = (
            self.evaluations,
            self.generations,
            self.requested_generations,
            self.completed_generations,
            self.population_size,
            self.seed,
        )
        if any(type(value) is not int for value in counters):
            raise ValueError("MOEA counters and seed must be integers")
        if self.evaluations < 0 or self.population_size < 1:
            raise ValueError("evaluations and population size must be non-negative")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.requested_generations < 1:
            raise ValueError("requested generations must be positive")
        if not 0 <= self.completed_generations <= self.requested_generations:
            raise ValueError("completed generations must fit the requested budget")
        if self.generations < self.completed_generations:
            raise ValueError(
                "internal generations cannot precede completed generations"
            )
        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("result status is required")
        front.setflags(write=False)
        solutions.setflags(write=False)
        object.__setattr__(self, "front", front)
        object.__setattr__(self, "solutions", solutions)
        object.__setattr__(self, "initial_population", initial)
        object.__setattr__(self, "initial_objectives", initial_objectives)


def _validate_solutions(solutions: NDArray[Any]) -> None:
    if not np.issubdtype(solutions.dtype, np.number):
        raise ValueError("solutions must contain numeric decision values")
    if not np.isfinite(solutions).all():
        raise ValueError("solutions must contain finite decision values")


def _copy_initial_population(values: NDArray[Any] | None) -> NDArray[Any] | None:
    if values is None:
        return None
    initial = np.array(values, copy=True)
    if initial.ndim != 2 or not len(initial):
        raise ValueError("initial population must be a nonempty matrix")
    _validate_solutions(initial)
    initial.setflags(write=False)
    return initial


def _copy_initial_objectives(
    values: NDArray[np.float64] | None,
    initial: NDArray[Any] | None,
    objective_count: int,
) -> NDArray[np.float64] | None:
    if values is None:
        return None
    objectives = np.array(values, dtype=np.float64, copy=True)
    if (
        initial is None
        or objectives.ndim != 2
        or objectives.shape != (len(initial), objective_count)
        or not np.isfinite(objectives).all()
    ):
        raise ValueError(
            "initial objectives must match initial solutions and objectives"
        )
    objectives.setflags(write=False)
    return objectives


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""


def validate_seed(seed: object) -> None:
    """Reject ambiguous seeds before they reach an algorithm or RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
