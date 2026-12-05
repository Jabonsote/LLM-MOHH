"""Generation-boundary snapshots for objective-evaluation budgets."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymoo.core.callback import Callback  # type: ignore[import-untyped]

from mohh.arrays import immutable_copy


@dataclass(frozen=True)
class MoeaCheckpoint:
    """Observed front at, or unavailable for, one requested evaluation budget."""

    requested_evaluations: int
    actual_evaluations: int | None
    generation: int | None
    completed_generations: int | None
    population_size: int | None
    front: NDArray[np.float64] | None
    solutions: NDArray[Any] | None

    def __post_init__(self) -> None:
        if (
            type(self.requested_evaluations) is not int
            or self.requested_evaluations < 1
        ):
            raise ValueError("checkpoint budget must be a positive integer")
        counters = (
            self.actual_evaluations,
            self.generation,
            self.completed_generations,
            self.population_size,
        )
        if self.actual_evaluations is None:
            if any(value is not None for value in counters[1:]) or any(
                value is not None for value in (self.front, self.solutions)
            ):
                raise ValueError("uncaptured checkpoints cannot contain result data")
            return
        if any(type(value) is not int or value < 0 for value in counters):
            raise ValueError(
                "captured checkpoint counters must be non-negative integers"
            )
        if self.population_size == 0 or self.generation == 0:
            raise ValueError("captured checkpoints require a generation and population")
        if self.actual_evaluations == 0:
            raise ValueError("captured checkpoints require an evaluation")
        generation = self.generation
        completed_generations = self.completed_generations
        if generation is None or completed_generations is None:
            raise ValueError("captured checkpoints require generation counters")
        if completed_generations != generation - 1:
            raise ValueError("checkpoint generation counters are inconsistent")
        front = immutable_copy(self.front, dtype=np.float64)
        solutions = immutable_copy(self.solutions)
        if (
            front.ndim != 2
            or not front.shape[0]
            or not np.isfinite(front).all()
            or solutions.ndim != 2
            or len(front) != len(solutions)
        ):
            raise ValueError("checkpoint front and solutions must be compatible")
        object.__setattr__(self, "front", front)
        object.__setattr__(self, "solutions", solutions)

    @property
    def captured(self) -> bool:
        """Whether the legacy generation boundary produced a snapshot.

        ``requested_evaluations`` is a nominal budget used to derive a
        generation boundary. ``actual_evaluations`` is authoritative because
        algorithms can evaluate a different number of solutions per generation.
        """
        return self.actual_evaluations is not None


class EvaluationBudgetRecorder(Callback):  # type: ignore[misc]
    """Capture pymoo state at legacy generation-rounded budget boundaries.

    The historical schedule maps a nominal evaluation budget to
    ``max(1, budget // population_size)``. It does not guarantee that the
    algorithm's actual evaluation counter equals or exceeds that label.
    """

    def __init__(self, budgets: tuple[int, ...], population_size: int) -> None:
        super().__init__()
        if not budgets or any(type(value) is not int or value < 1 for value in budgets):
            raise ValueError("evaluation budgets must be positive integers")
        if tuple(sorted(set(budgets))) != budgets:
            raise ValueError("evaluation budgets must be sorted and unique")
        if type(population_size) is not int or population_size < 1:
            raise ValueError("population size must be a positive integer")
        self._budgets_by_generation: dict[int, list[int]] = {}
        self._captured: dict[int, MoeaCheckpoint] = {}
        self._budgets = budgets
        for budget in budgets:
            generation = max(1, budget // population_size)
            self._budgets_by_generation.setdefault(generation, []).append(budget)

    def notify(self, algorithm: Any) -> None:
        generation = int(algorithm.n_gen)
        budgets = self._budgets_by_generation.get(generation, ())
        if not budgets:
            return
        result = algorithm.result()
        front, solutions = _unique_front(result.F, result.X)
        evaluations = int(algorithm.evaluator.n_eval)
        completed_generations = max(0, generation - 1)
        population_size = int(len(algorithm.pop))
        for budget in budgets:
            self._captured[budget] = MoeaCheckpoint(
                budget,
                evaluations,
                generation,
                completed_generations,
                population_size,
                front,
                solutions,
            )

    def results(self) -> tuple[MoeaCheckpoint, ...]:
        """Return every requested budget, marking unobserved budgets explicitly."""
        return tuple(
            self._captured.get(
                budget, MoeaCheckpoint(budget, None, None, None, None, None, None)
            )
            for budget in self._budgets
        )


def _unique_front(
    front: Any, solutions: Any
) -> tuple[NDArray[np.float64], NDArray[Any]]:
    values = np.asarray(front, dtype=np.float64)
    decisions = np.asarray(solutions)
    seen: set[tuple[float, ...]] = set()
    indices = []
    for index, row in enumerate(values):
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            indices.append(index)
    return values[indices], decisions[indices]
