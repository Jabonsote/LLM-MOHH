"""Generic adapter for compatible pymoo algorithms."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]
from pymoo.optimize import minimize  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.moea.contracts import MoeaResult
from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class PymooRunConfig:
    """Common budget and population settings accepted by the adapter."""

    population_size: int = 100
    generations: int = 3
    eliminate_duplicates: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.population_size, int)
            or isinstance(self.population_size, bool)
            or not isinstance(self.generations, int)
            or isinstance(self.generations, bool)
        ):
            raise ValueError("population_size and generations must be integers")
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.generations < 1:
            raise ValueError("generations must be positive")
        if not isinstance(self.eliminate_duplicates, bool):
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
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("MOEA capability name is required")
        if not self.representations or any(
            not isinstance(value, str) or not value for value in self.representations
        ):
            raise ValueError("MOEA representations must contain non-empty names")
        if type(self.min_objectives) is not int or self.min_objectives < 1:
            raise ValueError("min_objectives must be a positive integer")
        if self.max_objectives is not None and (
            type(self.max_objectives) is not int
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
        representation = getattr(problem, "representation", "permutation")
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


class AlgorithmFactory(Protocol):
    def __call__(
        self,
        config: PymooRunConfig,
        sampling: Sampling,
        crossover: Crossover,
        mutation: Mutation,
    ) -> Any: ...


class PymooMoeaAdapter:
    """Compose a pymoo algorithm without exposing pymoo to the domain."""

    def __init__(
        self,
        capabilities: MoeaCapabilities,
        config: PymooRunConfig,
        factory: AlgorithmFactory,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling,
    ) -> None:
        self.capabilities = capabilities
        self.config = config
        self.factory = factory
        self.crossover = crossover
        self.mutation = mutation
        self.sampling = sampling

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        self.capabilities.validate(problem)
        pymoo_problem = PymooProblem(problem)
        algorithm = self.factory(
            self.config, self.sampling, self.crossover, self.mutation
        )
        result = minimize(
            pymoo_problem,
            algorithm,
            ("n_gen", self.config.generations),
            seed=seed,
            verbose=False,
        )
        return _translate_result(result, self.config, seed)


def _translate_result(result: Any, config: PymooRunConfig, seed: int) -> MoeaResult:
    if result.F is None or result.X is None:
        raise RuntimeError("pymoo returned no final solutions")
    internal_generations = int(result.algorithm.n_gen)
    return MoeaResult(
        front=np.asarray(result.F, dtype=np.float64),
        solutions=np.asarray(result.X),
        evaluations=int(result.algorithm.evaluator.n_eval),
        generations=internal_generations,
        requested_generations=config.generations,
        completed_generations=max(0, internal_generations - 1),
        population_size=int(len(result.algorithm.pop)),
        seed=seed,
        status="completed",
    )
