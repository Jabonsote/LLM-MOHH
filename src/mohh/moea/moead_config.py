"""Validation and shape configuration for profile-aware MOEA/D runs."""

from dataclasses import dataclass

import numpy as np

from mohh.moea.profile import MOEAD_POPULATION_SIZE


@dataclass(frozen=True)
class MoeadConfig:
    """Validated shape settings for a MOEA/D run.

    Exactly one of ``partitions`` or ``population_size`` is kept after
    validation, depending on the resolved direction method: Das-Dennis
    directions derive the population from the partitions, while energy
    directions use an explicit population.
    """

    partitions: int | None = 3
    population_size: int | None = None
    direction_method: str | None = None
    neighbors: int = 2
    generations: int = 3
    prob_neighbor_mating: float = 0.9
    evaluation_budgets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.partitions is not None and self.population_size is not None:
            raise ValueError(
                "MOEA/D accepts either partitions or population_size, not both"
            )
        _validate_shape_fields(
            self.partitions, self.population_size, self.neighbors, self.generations
        )
        _validate_probability(self.prob_neighbor_mating, "prob_neighbor_mating")
        object.__setattr__(
            self, "evaluation_budgets", _validate_budgets(self.evaluation_budgets)
        )
        method = _resolved_method(self.direction_method, self.partitions)
        if method == "energy":
            if self.partitions is not None:
                raise ValueError("energy MOEA/D uses population_size, not partitions")
            if self.population_size is None:
                object.__setattr__(self, "population_size", MOEAD_POPULATION_SIZE)
        else:
            if self.partitions is None:
                object.__setattr__(self, "partitions", 3)
            if self.population_size is not None:
                raise ValueError(
                    "MOEA/D population_size is derived from reference directions; "
                    "configure partitions or use energy directions"
                )
        object.__setattr__(self, "direction_method", method)


def _validate_shape_fields(
    partitions: int | None,
    population_size: int | None,
    neighbors: int,
    generations: int,
) -> None:
    if (
        partitions is not None
        and not _is_int(partitions)
        or population_size is not None
        and not _is_int(population_size)
        or not _is_int(neighbors)
        or not _is_int(generations)
    ):
        raise ValueError("MOEA/D configuration values must be integers")
    if partitions is not None and partitions < 1:
        raise ValueError("partitions must be positive")
    if population_size is not None and population_size < 1:
        raise ValueError("population_size must be positive")
    if neighbors < 2:
        raise ValueError("neighbors must be at least 2")
    if generations < 1:
        raise ValueError("generations must be positive")


def _validate_budgets(values: object) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError("evaluation budgets must be a sequence")
    budgets = tuple(values)
    if any(type(value) is not int or value < 1 for value in budgets):
        raise ValueError("evaluation budgets must be positive integers")
    if tuple(sorted(set(budgets))) != budgets:
        raise ValueError("evaluation budgets must be sorted and unique")
    return budgets


def _validate_probability(value: object, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number between 0 and 1")
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{label} must be a finite number between 0 and 1")


def _resolved_method(method: str | None, partitions: int | None) -> str:
    if method is None:
        return "das-dennis" if partitions is not None else "energy"
    if method not in {"das-dennis", "energy"}:
        raise ValueError("MOEA/D direction_method must be das-dennis or energy")
    return method


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
