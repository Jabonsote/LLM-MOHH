"""Common-contract adapter for profile-aware MOEA/D runs."""

from dataclasses import dataclass

import numpy as np
from pymoo.algorithms.moo.moead import (  # type: ignore[import-untyped]
    MOEAD,
    ParallelMOEAD,
)
from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import BatchMQAP, PymooProblem
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.profile import (
    MOEAD_GENERATIONS,
    MOEAD_NEIGHBORS,
    MOEAD_PROB_NEIGHBOR_MATING,
)
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.moea.reference_directions import direction_count
from mohh.problems.contracts import Problem
from mohh.problems.mqap import MQAP


@dataclass(frozen=True)
class MoeadRunConfig(PymooRunConfig):
    population_size: int | None = None
    generations: int = MOEAD_GENERATIONS
    eliminate_duplicates: None = None  # type: ignore[assignment]
    partitions: int | None = None
    neighbors: int = MOEAD_NEIGHBORS
    direction_method: str | None = None
    prob_neighbor_mating: float = MOEAD_PROB_NEIGHBOR_MATING
    mutation_enabled: bool = False
    mutation_probability: float = 0.0
    ranking_indicator: str = "hypervolume"

    def __post_init__(self) -> None:
        if self.eliminate_duplicates is not None:
            raise ValueError("MOEA/D does not expose eliminate_duplicates")
        normalized = MoeadConfig(
            partitions=self.partitions,
            population_size=self.population_size,
            direction_method=self.direction_method,
            neighbors=self.neighbors,
            generations=self.generations,
            prob_neighbor_mating=self.prob_neighbor_mating,
            evaluation_budgets=self.evaluation_budgets,
        )
        object.__setattr__(self, "partitions", normalized.partitions)
        object.__setattr__(self, "population_size", normalized.population_size)
        object.__setattr__(self, "direction_method", normalized.direction_method)
        object.__setattr__(self, "evaluation_budgets", normalized.evaluation_budgets)
        _validate_mutation_profile(self.mutation_enabled, self.mutation_probability)
        if self.ranking_indicator not in ("hypervolume", "riesz"):
            raise ValueError("ranking_indicator must be hypervolume or riesz")

    def validate_problem(self, problem: Problem) -> None:
        """Check neighbor count against the effective reference cardinality."""
        count = direction_count(problem.n_obj, self.partitions, self.population_size)
        if self.neighbors > count:
            raise ValueError(
                f"neighbors cannot exceed the number of reference directions ({count})"
            )


@dataclass(frozen=True)
class ParallelMoeadRunConfig(MoeadRunConfig):
    """MOEA/D profile plus opt-in worker processes for pymoo's batch variant."""

    parallel_processes: int = 1

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            isinstance(self.parallel_processes, bool)
            or not isinstance(self.parallel_processes, int)
            or self.parallel_processes < 1
        ):
            raise ValueError("parallel_processes must be a positive integer")


class MoeadContractAdapter:
    """Expose MOEA/D through the same execution contract as other adapters."""

    def __init__(
        self,
        config: MoeadRunConfig,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling | None = None,
        algorithm_class: type[MOEAD] = MOEAD,
        parallel_processes: int = 1,
    ) -> None:
        self.config = config
        self._adapter = MoeadAdapter(
            crossover,
            mutation,
            sampling,
            algorithm_class=algorithm_class,
            parallel_processes=parallel_processes,
        )

    def run(self, problem: Problem, seed: int, initial_population=None) -> MoeaResult:
        config = MoeadConfig(
            partitions=self.config.partitions,
            population_size=self.config.population_size,
            direction_method=self.config.direction_method,
            neighbors=self.config.neighbors,
            generations=self.config.generations,
            prob_neighbor_mating=self.config.prob_neighbor_mating,
            evaluation_budgets=self.config.evaluation_budgets,
        )
        if (
            isinstance(problem, MQAP)
            and self._adapter.algorithm_class is ParallelMOEAD
            and self._adapter.parallel_processes == 1
        ):
            return self._adapter.run(
                BatchMQAP(problem), config, seed, initial_population
            )
        return self._adapter.run(
            PymooProblem(problem), config, seed, initial_population
        )


def moead_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> MoeadContractAdapter:
    """Build MOEA/D through the shared registry contract."""
    if not isinstance(config, MoeadRunConfig):
        raise TypeError("MOEA/D requires MoeadRunConfig")
    return MoeadContractAdapter(config, crossover, mutation, sampling)


def parallel_moead_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: Sampling | None = None,
) -> MoeadContractAdapter:
    """Build pymoo's batch-update ParallelMOEAD with the canonical profile."""
    if not isinstance(config, ParallelMoeadRunConfig):
        raise TypeError("parallel MOEA/D requires ParallelMoeadRunConfig")
    return MoeadContractAdapter(
        config,
        crossover,
        mutation,
        sampling,
        algorithm_class=ParallelMOEAD,
        parallel_processes=config.parallel_processes,
    )


def _validate_mutation_profile(enabled: object, probability: object) -> None:
    if type(enabled) is not bool:
        raise ValueError("mutation_enabled must be a boolean")
    if isinstance(probability, bool) or not isinstance(probability, (int, float)):
        raise ValueError("mutation_probability must be between 0 and 1")
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("mutation_probability must be between 0 and 1")
    if not enabled and probability != 0:
        raise ValueError("disabled mutation probability must be 0")
