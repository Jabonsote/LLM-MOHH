"""Shared configuration and capability contracts for pymoo adapters."""

from dataclasses import dataclass
from typing import Any, Protocol

from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class PymooRunConfig:
    """Common budget and population settings accepted by the adapter."""

    population_size: int = 100
    generations: int = 3
    eliminate_duplicates: bool = True

    def __post_init__(self) -> None:
        if not _is_integer(self.population_size) or not _is_integer(self.generations):
            raise ValueError("population_size and generations must be integers")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if type(self.eliminate_duplicates) is not bool:
            raise ValueError("eliminate_duplicates must be a boolean")


@dataclass(frozen=True)
class MoeaCapabilities:
    """Declared limits of an adapter, checked before an experiment starts."""

    name: str
    representations: tuple[str, ...]
    min_objectives: int = 2
    max_objectives: int | None = None
    supports_constraints: bool = False
    supports_checkpoints: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MOEA capability name is required")
        if not self.representations or any(
            not isinstance(value, str) or not value.strip()
            for value in self.representations
        ):
            raise ValueError("MOEA representations must contain non-empty names")
        if len(set(self.representations)) != len(self.representations):
            raise ValueError("MOEA representations must be unique")
        if not _is_positive_integer(self.min_objectives):
            raise ValueError("min_objectives must be a positive integer")
        if self.max_objectives is not None and (
            not _is_integer(self.max_objectives)
            or self.max_objectives < self.min_objectives
        ):
            raise ValueError(
                "max_objectives must be an integer at least min_objectives"
            )
        if not isinstance(self.supports_constraints, bool) or not isinstance(
            self.supports_checkpoints, bool
        ):
            raise ValueError("capability flags must be booleans")

    def validate(self, problem: Problem) -> None:
        if not _is_positive_integer(problem.n_obj):
            raise ValueError("problem objective count must be a positive integer")
        representation = getattr(problem, "representation", None)
        if not isinstance(representation, str) or not representation.strip():
            raise ValueError("problem representation must be declared")
        if representation not in self.representations:
            supported = ", ".join(self.representations)
            raise ValueError(
                f"{self.name} does not support representation "
                f"{representation!r}; supported: {supported}"
            )
        if problem.n_obj < self.min_objectives:
            raise ValueError(
                f"{self.name} requires at least {self.min_objectives} objectives"
            )
        if self.max_objectives is not None and problem.n_obj > self.max_objectives:
            raise ValueError(
                f"{self.name} supports at most {self.max_objectives} objectives"
            )
        constraints = getattr(problem, "n_constr", 0)
        if not _is_non_negative_integer(constraints):
            raise ValueError("problem constraint count must be a non-negative integer")
        if constraints and not self.supports_constraints:
            raise ValueError(f"{self.name} does not support constrained problems")


class AlgorithmFactory(Protocol):
    def __call__(
        self,
        config: PymooRunConfig,
        sampling: Sampling,
        crossover: Crossover,
        mutation: Mutation,
    ) -> Any: ...


class PymooResult(Protocol):
    """Minimum result shape consumed from pymoo."""

    F: Any
    X: Any
    algorithm: Any


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_positive_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0
