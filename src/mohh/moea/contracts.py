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

    def __post_init__(self) -> None:
        """Protect numerical results from mutation after publication."""
        front = np.array(self.front, dtype=np.float64, copy=True)
        solutions = np.array(self.solutions, copy=True)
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


def _validate_solutions(solutions: NDArray[Any]) -> None:
    if not np.issubdtype(solutions.dtype, np.number):
        raise ValueError("solutions must contain numeric decision values")
    if not np.isfinite(solutions).all():
        raise ValueError("solutions must contain finite decision values")


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""


def validate_seed(seed: object) -> None:
    """Reject ambiguous seeds before they reach an algorithm or RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
