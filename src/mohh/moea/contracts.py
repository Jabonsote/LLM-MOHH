"""Shared contracts for multiobjective evolutionary algorithm adapters."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import immutable_copy
from mohh.moea._result_validation import (
    copy_initial_cohort,
    validate_checkpoints,
    validate_solutions,
    validate_timings,
)
from mohh.moea.checkpoints import MoeaCheckpoint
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
    adapter_setup_ns: int | None = None
    pymoo_run_ns: int | None = None
    checkpoints: tuple[MoeaCheckpoint, ...] = ()
    final_population: NDArray[Any] | None = None

    def __post_init__(self) -> None:  # noqa: C901 - contract validation is intentionally centralized
        """Protect numerical results from mutation after publication."""
        front = immutable_copy(self.front, dtype=np.float64)
        solutions = immutable_copy(self.solutions)
        if (
            front.ndim != 2
            or front.shape[0] == 0
            or front.shape[1] == 0
            or not np.isfinite(front).all()
        ):
            raise ValueError("front must be a nonempty finite matrix")
        if solutions.ndim != 2 or len(solutions) != len(front):
            raise ValueError("solutions must be a matrix with matching rows")
        validate_solutions(solutions)
        validate_timings(self.adapter_setup_ns, self.pymoo_run_ns)
        validate_checkpoints(
            self.checkpoints,
            front.shape[1],
            solutions.shape[1],
            self.evaluations,
        )
        initial, initial_objectives = copy_initial_cohort(
            self.initial_population,
            self.initial_objectives,
            front.shape[1],
            solutions.shape[1],
        )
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
        object.__setattr__(self, "front", front)
        object.__setattr__(self, "solutions", solutions)
        object.__setattr__(self, "initial_population", initial)
        object.__setattr__(self, "initial_objectives", initial_objectives)
        final_population = _copy_final_population(
            self.final_population, self.population_size
        )
        if final_population is not None:
            object.__setattr__(self, "final_population", final_population)


def _copy_final_population(
    population: NDArray[Any] | None, population_size: int
) -> NDArray[Any] | None:
    if population is None:
        return None
    final_population = immutable_copy(population)
    if final_population.ndim != 2 or len(final_population) != population_size:
        raise ValueError("final population must match the configured population size")
    validate_solutions(final_population)
    return final_population


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int, initial_population=None) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""


def validate_seed(seed: object) -> None:
    """Reject ambiguous seeds before they reach an algorithm or RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
