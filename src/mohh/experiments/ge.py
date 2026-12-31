"""Configured GE search composition over shared evaluation and ranking."""

__all__ = [
    "GESearchExperimentResult",
    "moea_budget_id",
    "run_configured_ge",
    "resume_configured_ge",
]

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.experiments.ge_composition import moea_budget_id
from mohh.experiments.ge_evaluator import (
    _prepared_evaluator,
    _prepared_rotating_evaluator,
)
from mohh.experiments.ge_result import GESearchExperimentResult, _experiment_result
from mohh.grammar import Grammar
from mohh.grammar.observability import MappingEvent
from mohh.moea.registry import MoeaRegistry
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.search.ge import (
    GEGenerationSnapshot,
    GESearchConfig,
    resume_ge,
    run_ge,
)
from mohh.search.ge.candidate_validation import is_functionally_valid
from mohh.search.ge.core import Individual
from mohh.search.ge.historical_evaluator import HistoricalPermutationEvaluator
from mohh.search.ge.rotating_evaluator import RotatingHistoricalPermutationEvaluator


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
    on_cohort: Callable[
        [int, tuple[Individual, ...], HistoricalPermutationEvaluator], None
    ]
    | None = None,
    on_candidate: Callable[[object, EvaluationResult, float | None], None]
    | None = None,
    progress_path: str | Path | None = None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
    moea_strategy: MoeaStrategyConfig | None = None,
) -> GESearchExperimentResult:
    """Run GE using configured MOEA adapters and the historical rank ledger."""
    prepared = (
        _prepared_rotating_evaluator(
            instances,
            context,
            moea_strategy,
            seed=seed,
            registry=registry,
            primitives=primitives,
            sampling=sampling,
            population_plan=population_plan,
            search_split=search_split,
            repetition=repetition,
            workers=search.workers,
            on_candidate=on_candidate,
            progress_path=progress_path,
        )
        if moea_strategy is not None
        else _prepared_evaluator(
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
            workers=search.workers,
            on_candidate=on_candidate,
            progress_path=progress_path,
        )
    )
    run_moea, evaluator = prepared

    def generation_observer(snapshot: GEGenerationSnapshot) -> None:
        if on_generation is not None:
            on_generation(snapshot)
        evaluator.refresh_progress_snapshot()

    result = run_ge(
        grammar,
        search,
        seed=seed,
        evaluate=evaluator,
        on_generation=generation_observer,
        on_cohort=(
            (
                lambda generation, cohort: on_cohort(
                    generation,
                    cohort,
                    cast(HistoricalPermutationEvaluator, evaluator),
                )
            )
            if on_cohort is not None
            else None
        ),
        candidate_validator=lambda phenotype: is_functionally_valid(
            phenotype, primitives
        ),
        mapping_observer=mapping_observer,
    )
    report = None
    if moea_strategy is not None:
        if not isinstance(evaluator, RotatingHistoricalPermutationEvaluator):
            raise TypeError("rotating GE strategy requires rotating evaluator")
        population, ranking = evaluator.finalize_robust(result.population)
        result = replace(result, population=population)
        report = evaluator.strategy_report
        experiment = _experiment_result(result, evaluator, run_moea)
        return replace(
            experiment,
            selection_ranking=ranking,
            historical_selection_ranking=None,
            historical_representatives=None,
            moea_strategy_report=report,
        )
    if not isinstance(evaluator, HistoricalPermutationEvaluator):
        raise TypeError("fixed GE strategy requires historical evaluator")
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
    on_cohort: Callable[
        [int, tuple[Individual, ...], HistoricalPermutationEvaluator], None
    ]
    | None = None,
    on_candidate: Callable[[object, EvaluationResult, float | None], None]
    | None = None,
    progress_path: str | Path | None = None,
    mapping_observer: Callable[[MappingEvent], None] | None = None,
    moea_strategy: MoeaStrategyConfig | None = None,
) -> GESearchExperimentResult:
    """Resume persisted GE state through the same configured evaluator."""
    prepared = (
        _prepared_rotating_evaluator(
            instances, context, moea_strategy, seed=seed, registry=registry,
            primitives=primitives, sampling=sampling, population_plan=population_plan,
            search_split=search_split, repetition=repetition, workers=search.workers,
            on_candidate=on_candidate, progress_path=progress_path,
        )
        if moea_strategy is not None
        else _prepared_evaluator(
            instances, context, moea, seed=seed, registry=registry,
            primitives=primitives, sampling=sampling, population_plan=population_plan,
            search_split=search_split, repetition=repetition, workers=search.workers,
            on_candidate=on_candidate, progress_path=progress_path,
        )
    )
    run_moea, evaluator = prepared

    def resume_generation_observer(snapshot: GEGenerationSnapshot) -> None:
        if on_generation is not None:
            on_generation(snapshot)
        evaluator.refresh_progress_snapshot()

    result = resume_ge(
        grammar,
        search,
        snapshot,
        seed=seed,
        evaluate=evaluator,
        on_generation=resume_generation_observer,
        on_cohort=(
            (
                lambda generation, cohort: on_cohort(
                    generation,
                    cohort,
                    cast(HistoricalPermutationEvaluator, evaluator),
                )
            )
            if on_cohort is not None
            else None
        ),
        candidate_validator=lambda phenotype: is_functionally_valid(
            phenotype, primitives
        ),
        mapping_observer=mapping_observer,
    )
    if moea_strategy is not None:
        if not isinstance(evaluator, RotatingHistoricalPermutationEvaluator):
            raise TypeError("rotating GE strategy requires rotating evaluator")
        population, ranking = evaluator.finalize_robust(result.population)
        result = replace(result, population=population)
        experiment = _experiment_result(result, evaluator, run_moea, resumed=True)
        return replace(
            experiment,
            selection_ranking=ranking,
            historical_selection_ranking=None,
            historical_representatives=None,
            moea_strategy_report=evaluator.strategy_report,
        )
    if not isinstance(evaluator, HistoricalPermutationEvaluator):
        raise TypeError("fixed GE strategy requires historical evaluator")
    return _experiment_result(result, evaluator, run_moea, resumed=True)
