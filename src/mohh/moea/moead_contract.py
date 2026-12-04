"""Common-contract adapter for the existing MOEA/D implementation."""

from dataclasses import dataclass

from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class MoeadRunConfig(PymooRunConfig):
    population_size: int = 4
    partitions: int = 3
    neighbors: int = 2


class MoeadContractAdapter:
    """Expose MOEA/D through the same execution contract as other adapters."""

    def __init__(
        self, config: MoeadRunConfig, crossover: Crossover, mutation: Mutation
    ) -> None:
        self.config = config
        self._adapter = MoeadAdapter(crossover, mutation)

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        config = MoeadConfig(
            partitions=self.config.partitions,
            neighbors=self.config.neighbors,
            generations=self.config.generations,
        )
        return self._adapter.run(PymooProblem(problem), config, seed)


def moead_adapter(
    config: PymooRunConfig,
    crossover: Crossover,
    mutation: Mutation,
    sampling: object | None = None,
) -> MoeadContractAdapter:
    """Build MOEA/D through the shared registry contract."""
    if not isinstance(config, MoeadRunConfig):
        raise TypeError("MOEA/D requires MoeadRunConfig")
    return MoeadContractAdapter(config, crossover, mutation)
