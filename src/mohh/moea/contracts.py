"""Shared contracts for multiobjective evolutionary algorithm adapters."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class MoeaResult:
    """Common scientific result independent of the selected MOEA."""

    front: NDArray[np.float64]
    solutions: NDArray[np.int64]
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
        solutions = np.array(self.solutions, dtype=np.int64, copy=True)
        front.setflags(write=False)
        solutions.setflags(write=False)
        object.__setattr__(self, "front", front)
        object.__setattr__(self, "solutions", solutions)


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""
