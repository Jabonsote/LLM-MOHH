"""Common-contract adapter for the existing MOEA/D implementation."""

from dataclasses import dataclass
from math import comb

from pymoo.core.crossover import Crossover  # type: ignore[import-untyped]
from pymoo.core.mutation import Mutation  # type: ignore[import-untyped]
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_problem import PymooProblem
from mohh.moea.contracts import MoeaResult
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.problems.contracts import Problem


@dataclass(frozen=True)
class MoeadRunConfig(PymooRunConfig):
    population_size: None = None  # type: ignore[assignment]
    eliminate_duplicates: None = None  # type: ignore[assignment]
    partitions: int = 3
    neighbors: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.evaluation_budgets, (list, tuple)):
            raise ValueError("evaluation budgets must be a sequence")
        budgets = tuple(self.evaluation_budgets)
        object.__setattr__(self, "evaluation_budgets", budgets)
        if self.population_size is not None:
            raise ValueError(
                "MOEA/D population_size is derived from reference directions; "
                "configure partitions instead"
            )
        if self.eliminate_duplicates is not None:
            raise ValueError("MOEA/D does not expose eliminate_duplicates")
        PymooRunConfig(
            population_size=2,
            generations=self.generations,
            evaluation_budgets=budgets,
        )
        MoeadConfig(
            self.partitions,
            self.neighbors,
            self.generations,
            budgets,
        )

    def validate_problem(self, problem: Problem) -> None:
        """Check neighbor count against Das-Dennis directions for this K."""
        direction_count = comb(self.partitions + problem.n_obj - 1, problem.n_obj - 1)
        if self.neighbors > direction_count:
            raise ValueError(
                "neighbors cannot exceed the number of reference directions "
                f"({direction_count})"
            )


class MoeadContractAdapter:
    """Expose MOEA/D through the same execution contract as other adapters."""

    def __init__(
        self,
        config: MoeadRunConfig,
        crossover: Crossover,
        mutation: Mutation,
        sampling: Sampling | None = None,
    ) -> None:
        self.config = config
        self._adapter = MoeadAdapter(crossover, mutation, sampling)

    def run(self, problem: Problem, seed: int) -> MoeaResult:
        config = MoeadConfig(
            partitions=self.config.partitions,
            neighbors=self.config.neighbors,
            generations=self.config.generations,
            evaluation_budgets=self.config.evaluation_budgets,
        )
        return self._adapter.run(PymooProblem(problem), config, seed)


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
