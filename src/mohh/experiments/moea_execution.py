"""Execute one configured MOEA run and verify planned sampling decisions."""

import numpy as np
from numpy.typing import NDArray
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.configuration.models import ComponentConfig
from mohh.moea.contracts import MoeaResult
from mohh.moea.mutation import profile_mutation
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem


class BoundMoeaRunner:
    """Run a single instance while checking its planned initial decisions."""

    def __init__(
        self,
        config: ComponentConfig,
        registry: MoeaRegistry,
        sampling: Sampling,
        expected_population: NDArray[np.generic],
    ) -> None:
        self._config = config
        self._registry = registry
        self._sampling = sampling
        self._expected_population = expected_population

    def __call__(
        self,
        operator: PairOperator,
        problem: Problem,
        seed: int,
        initial_population=None,
    ) -> MoeaResult:
        result = execute_moea(
            self._config,
            self._registry,
            self._sampling,
            operator,
            problem,
            seed,
            initial_population,
        )
        observed = result.initial_population
        if observed is None or not np.array_equal(observed, self._expected_population):
            raise ValueError("MOEA did not use the planned initial population")
        return result


def execute_moea(
    config: ComponentConfig,
    registry: MoeaRegistry,
    sampling: Sampling | None,
    operator: PairOperator,
    problem: Problem,
    seed: int,
    initial_population=None,
) -> MoeaResult:
    """Build the configured adapter and execute one problem instance."""
    parameters = config.parameters or {}
    mutation = profile_mutation(
        parameters.get("mutation_enabled", False),
        parameters.get("mutation_probability", 0.0),
    )
    adapter = registry.build_from_parameters(
        config.name,
        parameters,
        PermutationCrossover(operator),
        mutation,
        sampling,
    )
    return (
        adapter.run(problem, seed)
        if initial_population is None
        else adapter.run(problem, seed, initial_population)
    )
