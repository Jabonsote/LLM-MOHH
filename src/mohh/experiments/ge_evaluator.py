"""Prepare the configured historical evaluator for a GE search."""

from collections.abc import Callable, Mapping
from pathlib import Path

from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.experiments.ge_composition import validate_ge_composition
from mohh.experiments.moea_runner import (
    ConfiguredMoeaRunner,
    build_configured_moea_runner,
)
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.search.ge import HistoricalPermutationEvaluator
from mohh.search.ge.random_block_runner import RandomBlockMoeaRunner
from mohh.search.ge.rotating_evaluator import RotatingHistoricalPermutationEvaluator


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
    workers: int = 0,
    on_candidate: Callable[[object, EvaluationResult, float | None], None]
    | None = None,
    progress_path: str | Path | None = None,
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
    evaluator = HistoricalPermutationEvaluator(
        instances,
        context,
        run_moea,
        primitives,
        workers,
        on_candidate=on_candidate,
        progress_path=progress_path,
    )
    return run_moea, evaluator


def _prepared_rotating_evaluator(
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    strategy: MoeaStrategyConfig,
    *,
    seed: int,
    registry: MoeaRegistry | None,
    primitives: PrimitiveRegistry | None,
    sampling: Sampling | None,
    population_plan: InitialPopulationPlan | None,
    search_split: str | None,
    repetition: int | None,
    workers: int = 0,
    on_candidate: Callable[[object, EvaluationResult, float | None], None]
    | None = None,
    progress_path: str | Path | None = None,
) -> tuple[
    ConfiguredMoeaRunner | RandomBlockMoeaRunner,
    RotatingHistoricalPermutationEvaluator,
]:
    selected_registry = registry or default_moea_registry()
    runners = {}
    for component in strategy.cycle:
        runners[component.name] = build_configured_moea_runner(
            component,
            registry=selected_registry,
            sampling=sampling,
            population_plan=population_plan,
            search_split=search_split,
            experiment_seed=seed,
            repetition=repetition,
        )
        for problem in instances.values():
            selected_registry.capabilities(component.name).validate(problem)
    block_runner = (
        RandomBlockMoeaRunner(
            strategy,
            registry=selected_registry,
            population_plan=population_plan,
            search_split=search_split,
            experiment_seed=seed,
            repetition=repetition,
        )
        if strategy.name == "random_moea_blocks_robust"
        else None
    )
    evaluator = RotatingHistoricalPermutationEvaluator(
        instances,
        context,
        runners,
        registry=primitives,
        workers=workers,
        on_candidate=on_candidate,
        progress_path=progress_path,
        strategy=strategy,
        block_runner=block_runner,
    )
    return block_runner or next(iter(runners.values())), evaluator
