"""Shared contracts for multiobjective evolutionary algorithm adapters."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from mohh.arrays import immutable_copy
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

    def __post_init__(self) -> None:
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
        _validate_solutions(solutions)
        _validate_timings(self.adapter_setup_ns, self.pymoo_run_ns)
        _validate_checkpoints(
            self.checkpoints,
            front.shape[1],
            solutions.shape[1],
            self.evaluations,
        )
        initial, initial_objectives = _copy_initial_cohort(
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


def _validate_solutions(solutions: NDArray[Any]) -> None:
    if not np.issubdtype(solutions.dtype, np.number):
        raise ValueError("solutions must contain numeric decision values")
    if not np.isfinite(solutions).all():
        raise ValueError("solutions must contain finite decision values")


def _validate_checkpoints(
    checkpoints: tuple[MoeaCheckpoint, ...],
    objective_count: int,
    decision_width: int,
    final_evaluations: int,
) -> None:
    budgets = tuple(item.requested_evaluations for item in checkpoints)
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("MOEA checkpoints must be ordered by unique budgets")
    previous_evaluations = 0
    for item in checkpoints:
        if not item.captured:
            continue
        if (
            item.front is None
            or item.solutions is None
            or item.actual_evaluations is None
        ):
            raise ValueError("captured checkpoints require result data")
        if item.actual_evaluations < previous_evaluations:
            raise ValueError("checkpoint evaluations must be non-decreasing")
        previous_evaluations = item.actual_evaluations
        if (
            item.front.shape[1] != objective_count
            or item.solutions.shape[1] != decision_width
            or item.actual_evaluations > final_evaluations
        ):
            raise ValueError("checkpoint arrays or counters are incompatible")


def _validate_timings(*values: int | None) -> None:
    if any(
        value is not None and (type(value) is not int or value < 0) for value in values
    ):
        raise ValueError("MOEA phase timings must be non-negative integers")


def _copy_initial_cohort(
    solutions: NDArray[Any] | None,
    values: NDArray[np.float64] | None,
    objective_count: int,
    solution_width: int | None,
) -> tuple[NDArray[Any] | None, NDArray[np.float64] | None]:
    if solutions is None and values is None:
        return None, None
    if solutions is None or values is None:
        raise ValueError("initial solutions and objectives must be provided together")
    initial = np.array(solutions, copy=True)
    objectives = np.array(values, dtype=np.float64, copy=True)
    if (
        initial.ndim != 2
        or not len(initial)
        or solution_width is None
        or initial.shape[1] != solution_width
        or objectives.ndim != 2
        or objectives.shape != (len(initial), objective_count)
        or not np.isfinite(objectives).all()
    ):
        raise ValueError(
            "initial objectives must match initial solutions and objectives"
        )
    _validate_solutions(initial)
    return immutable_copy(initial), immutable_copy(objectives)


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""


def validate_seed(seed: object) -> None:
    """Reject ambiguous seeds before they reach an algorithm or RNG."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
