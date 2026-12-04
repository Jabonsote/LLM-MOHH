"""Configured GE search composition over shared evaluation and ranking."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.configuration_models import ComponentConfig
from mohh.evaluation.contracts import EvaluationContext
from mohh.grammar import Grammar
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import MoeaResult
from mohh.moea.mutation import NoMutation
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.ranking import RankingSnapshot
from mohh.search.ge import (
    GEGenerationSnapshot,
    GESearchConfig,
    GESearchResult,
    HistoricalPermutationEvaluator,
    run_ge,
)


@dataclass(frozen=True)
class GESearchExperimentResult:
    """Search output and the cohort snapshot used for its final replacement."""

    search: GESearchResult
    selection_ranking: RankingSnapshot


def run_configured_ge(
    grammar: Grammar,
    search: GESearchConfig,
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    *,
    seed: int,
    registry: MoeaRegistry | None = None,
    primitives: PrimitiveRegistry | None = None,
    on_generation: Callable[[GEGenerationSnapshot], None] | None = None,
) -> GESearchExperimentResult:
    """Run GE using configured MOEA adapters and the historical rank ledger."""
    selected_registry = registry or default_moea_registry()
    _validate_composition(instances, context, moea, seed, selected_registry)
    run_moea = _ConfiguredMoeaRunner(moea, selected_registry)
    evaluator = HistoricalPermutationEvaluator(instances, context, run_moea, primitives)
    result = run_ge(
        grammar,
        search,
        seed=seed,
        evaluate=evaluator,
        on_generation=on_generation,
    )
    ranking = evaluator.ranking_snapshot
    if ranking is None:
        raise RuntimeError("GE completed without a ranking snapshot")
    return GESearchExperimentResult(result, ranking)


class _ConfiguredMoeaRunner:
    def __init__(self, config: ComponentConfig, registry: MoeaRegistry) -> None:
        self._config = config
        self._registry = registry

    def __call__(
        self, operator: PairOperator, problem: Problem, seed: int
    ) -> MoeaResult:
        adapter = self._registry.build_from_parameters(
            self._config.name,
            self._config.parameters or {},
            PermutationCrossover(operator),
            NoMutation(),
        )
        return adapter.run(problem, seed)


def _validate_composition(
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    seed: int,
    registry: MoeaRegistry,
) -> None:
    if set(instances) != set(context.instance_ids):
        raise ValueError("instances must match the evaluation context")
    if context.moea_id != moea.name:
        raise ValueError("MOEA component must match the evaluation context")
    if context.seed != seed:
        raise ValueError("search seed must match the evaluation context")
    capabilities = registry.capabilities(moea.name)
    for problem in instances.values():
        capabilities.validate(problem)
