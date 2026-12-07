"""Configured GE search composition over shared evaluation and ranking."""

__all__ = [
    "GESearchExperimentResult",
    "moea_budget_id",
    "run_configured_ge",
    "resume_configured_ge",
]

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.configuration_models import ComponentConfig
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    InitialPopulationSnapshot,
)
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.experiments.ge_composition import moea_budget_id, validate_ge_composition
from mohh.experiments.moea_runner import (
    ConfiguredMoeaRunner,
    build_configured_moea_runner,
)
from mohh.grammar import Grammar
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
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
    initial_population_plan_id: str | None = None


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
    population_plan: InitialPopulationPlan | None = None,
    search_split: str | None = None,
    repetition: int | None = None,
    on_generation: Callable[[GEGenerationSnapshot], None] | None = None,
) -> GESearchExperimentResult:
    """Run GE using configured MOEA adapters and the historical rank ledger."""
    run_moea, evaluator = _prepared_evaluator(
        instances,
        context,
        moea,
        seed=seed,
        registry=registry,
        primitives=primitives,
        sampling=sampling,
        population_plan=population_plan,
        search_split=search_split,
        repetition=repetition,
    )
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
    return _experiment_result(result, evaluator, run_moea)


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
    population_plan: InitialPopulationPlan | None = None,
    search_split: str | None = None,
    repetition: int | None = None,
    on_generation: Callable[[GEGenerationSnapshot], None] | None = None,
) -> GESearchExperimentResult:
    """Resume persisted GE state through the same configured evaluator."""
    run_moea, evaluator = _prepared_evaluator(
        instances,
        context,
        moea,
        seed=seed,
        registry=registry,
        primitives=primitives,
        sampling=sampling,
        population_plan=population_plan,
        search_split=search_split,
        repetition=repetition,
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
    return _experiment_result(result, evaluator, run_moea, resumed=True)


def _prepared_evaluator(
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    *,
    seed: int,
    registry: MoeaRegistry | None,
    primitives: PrimitiveRegistry | None,
    sampling: Sampling | None,
    population_plan: InitialPopulationPlan | None,
    search_split: str | None,
    repetition: int | None,
) -> tuple[ConfiguredMoeaRunner, HistoricalPermutationEvaluator]:
    selected_registry = registry or default_moea_registry()
    run_moea = build_configured_moea_runner(
        moea,
        registry=selected_registry,
        sampling=sampling,
        population_plan=population_plan,
        search_split=search_split,
        experiment_seed=seed,
        repetition=repetition,
    )
    if population_plan is not None and set(population_plan.cohorts) != set(instances):
        raise ValueError("population plan instances must match the GE context")
    validate_ge_composition(instances, context, moea, seed, selected_registry)
    evaluator = HistoricalPermutationEvaluator(instances, context, run_moea, primitives)
    return run_moea, evaluator


def _experiment_result(
    result: GESearchResult,
    evaluator: HistoricalPermutationEvaluator,
    run_moea: ConfiguredMoeaRunner,
    *,
    resumed: bool = False,
) -> GESearchExperimentResult:
    ranking = evaluator.ranking_snapshot
    if ranking is None:
        message = (
            "resumed GE completed without a ranking snapshot"
            if resumed
            else "GE completed without a ranking snapshot"
        )
        raise RuntimeError(message)
    return GESearchExperimentResult(
        result,
        ranking,
        evaluator.candidate_instance_results,
        evaluator.initial_populations,
        run_moea.population_plan_id,
    )
