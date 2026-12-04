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


class Moea(Protocol):
    """Minimal execution contract shared by MOEA adapters."""

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        """Execute the algorithm and return a typed scientific result."""
