"""Configured GE search composition over shared evaluation and ranking."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass

from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.configuration_models import ComponentConfig
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    InitialPopulationSnapshot,
)
from mohh.grammar import Grammar
from mohh.identity import config_id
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
    resume_ge,
    run_ge,
)
from mohh.search.ge.candidate_validation import is_functionally_valid


@dataclass(frozen=True)
class GESearchExperimentResult:
    """Search output and the cohort snapshot used for its final replacement."""

    search: GESearchResult
    selection_ranking: RankingSnapshot
    candidate_instance_results: Mapping[str, Mapping[str, CandidateInstanceResult]]
    initial_populations: Mapping[str, InitialPopulationSnapshot]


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
    sampling: Sampling | None = None,
    on_generation: Callable[[GEGenerationSnapshot], None] | None = None,
) -> GESearchExperimentResult:
    """Run GE using configured MOEA adapters and the historical rank ledger."""
    selected_registry = registry or default_moea_registry()
    _validate_composition(instances, context, moea, seed, selected_registry)
    run_moea = _ConfiguredMoeaRunner(moea, selected_registry, sampling)
    evaluator = HistoricalPermutationEvaluator(instances, context, run_moea, primitives)
    result = run_ge(
        grammar,
        search,
        seed=seed,
        evaluate=evaluator,
        on_generation=on_generation,
        candidate_validator=lambda phenotype: is_functionally_valid(
            phenotype, primitives
        ),
    )
    ranking = evaluator.ranking_snapshot
    if ranking is None:
        raise RuntimeError("GE completed without a ranking snapshot")
    return GESearchExperimentResult(
        result,
        ranking,
        evaluator.candidate_instance_results,
        evaluator.initial_populations,
    )


def resume_configured_ge(
    grammar: Grammar,
    search: GESearchConfig,
    snapshot: GEGenerationSnapshot,
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    *,
    seed: int,
    registry: MoeaRegistry | None = None,
    primitives: PrimitiveRegistry | None = None,
    sampling: Sampling | None = None,
    on_generation: Callable[[GEGenerationSnapshot], None] | None = None,
) -> GESearchExperimentResult:
    """Resume persisted GE state through the same configured evaluator."""
    selected_registry = registry or default_moea_registry()
    _validate_composition(instances, context, moea, seed, selected_registry)
    evaluator = HistoricalPermutationEvaluator(
        instances,
        context,
        _ConfiguredMoeaRunner(moea, selected_registry, sampling),
        primitives,
    )
    result = resume_ge(
        grammar,
        search,
        snapshot,
        seed=seed,
        evaluate=evaluator,
        on_generation=on_generation,
        candidate_validator=lambda phenotype: is_functionally_valid(
            phenotype, primitives
        ),
    )
    ranking = evaluator.ranking_snapshot
    if ranking is None:
        raise RuntimeError("resumed GE completed without a ranking snapshot")
    return GESearchExperimentResult(
        result,
        ranking,
        evaluator.candidate_instance_results,
        evaluator.initial_populations,
    )


class _ConfiguredMoeaRunner:
    def __init__(
        self,
        config: ComponentConfig,
        registry: MoeaRegistry,
        sampling: Sampling | None,
    ) -> None:
        self._config = config
        self._registry = registry
        self._sampling = sampling

    def __call__(
        self, operator: PairOperator, problem: Problem, seed: int
    ) -> MoeaResult:
        adapter = self._registry.build_from_parameters(
            self._config.name,
            self._config.parameters or {},
            PermutationCrossover(operator),
            NoMutation(),
            self._sampling,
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
    if context.budget_id != moea_budget_id(moea, registry):
        raise ValueError("MOEA parameters must match the evaluation budget identity")
    capabilities = registry.capabilities(moea.name)
    for problem in instances.values():
        capabilities.validate(problem)


def moea_budget_id(moea: ComponentConfig, registry: MoeaRegistry | None = None) -> str:
    """Identify all effective MOEA parameters used for a ranking archive."""
    selected_registry = registry or default_moea_registry()
    effective = selected_registry.resolve_config(moea.name, moea.parameters or {})
    return config_id({"moea": moea.name, "parameters": asdict(effective)})
