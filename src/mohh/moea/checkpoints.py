"""Generation-boundary snapshots for objective-evaluation budgets."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pymoo.core.callback import Callback  # type: ignore[import-untyped]

from mohh.moea._checkpoint_front import unique_front
from mohh.moea._checkpoint_validation import (
    normalized_arrays,
    validate_budgets,
    validate_counters,
    validate_requested,
    validate_uncaptured,
)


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
        validate_requested(self.requested_evaluations)
        if self.actual_evaluations is None:
            validate_uncaptured(
                (
                    self.generation,
                    self.completed_generations,
                    self.population_size,
                    self.front,
                    self.solutions,
                )
            )
            return
        validate_counters(
            self.actual_evaluations,
            self.generation,
            self.completed_generations,
            self.population_size,
        )
        front, solutions = normalized_arrays(self.front, self.solutions)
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
        validate_budgets(budgets)
        if type(population_size) is not int or population_size < 1:
            raise ValueError("population size must be a positive integer")
        self._budgets_by_generation: dict[int, list[int]] = {}
        self._captured: dict[int, MoeaCheckpoint] = {}
        self._budgets = budgets
        for budget in budgets:
            generation = max(1, budget // population_size)
            self._budgets_by_generation.setdefault(generation, []).append(budget)

    def notify(self, algorithm: Any) -> None:
        """Record the front when the current generation reaches a budget boundary.

        Called by pymoo once per generation; budgets mapped to the same
        generation share one snapshot.
        """
        generation = int(algorithm.n_gen)
        budgets = self._budgets_by_generation.get(generation, ())
        if not budgets:
            return
        result = algorithm.result()
        front, solutions = unique_front(result.F, result.X)
        counters = _algorithm_counters(algorithm, generation)
        for budget in budgets:
            self._captured[budget] = MoeaCheckpoint(budget, *counters, front, solutions)

    def results(self) -> tuple[MoeaCheckpoint, ...]:
        """Return every requested budget, marking unobserved budgets explicitly."""
        return tuple(
            self._captured.get(
                budget, MoeaCheckpoint(budget, None, None, None, None, None, None)
            )
            for budget in self._budgets
        )


def _algorithm_counters(algorithm: Any, generation: int) -> tuple[int, int, int, int]:
    """Read the authoritative evaluation and generation counters from pymoo."""
    return (
        int(algorithm.evaluator.n_eval),
        generation,
        max(0, generation - 1),
        int(len(algorithm.pop)),
    )
