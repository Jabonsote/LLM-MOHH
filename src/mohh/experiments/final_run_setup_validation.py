"""Preflight budget and paired-population constraints for final runs."""

from __future__ import annotations

from math import comb

from pymoo.operators.crossover.ox import OrderCrossover  # type: ignore[import-untyped]
from pymoo.operators.mutation.inversion import InversionMutation  # type: ignore[import-untyped]

from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.moea.pymoo_contracts import PymooRunConfig
from mohh.problems.contracts import Problem


def validate_execution_budgets(
    config: FinalRunConfig,
    evaluators: tuple[ResolvedFinalEvaluator, ...],
    instances: dict[str, tuple[Problem, str]],
) -> None:
    """Reject budgets that exceed an evaluator's configured generations."""
    for evaluator in evaluators:
        for problem, _ in instances.values():
            population_size = evaluator_population_size(
                evaluator.algorithm, problem.n_obj
            )
            required_generations = max(
                1,
                max(item.evaluations // population_size for item in config.budgets),
            )
            if evaluator.algorithm.generations < required_generations:
                raise ValueError(
                    f"{evaluator.definition.evaluator_moea_id} needs at least "
                    f"{required_generations} generations for requested budgets"
                )


def validate_paired_populations(
    config: FinalRunConfig,
    evaluators: tuple[ResolvedFinalEvaluator, ...],
    instances: dict[str, tuple[Problem, str]],
) -> None:
    """Validate pairing policy while permitting distinct MOEA population sizes."""
    if config.dataset_split == "test" and not config.paired_initial_population:
        raise ValueError("test evaluation requires paired initial populations")
    if not config.paired_initial_population:
        return
    for problem, _ in instances.values():
        sizes = tuple(
            evaluator_population_size(item.algorithm, problem.n_obj)
            for item in evaluators
        )
        # Cohort identity is enforced separately for each compatible size.
        if any(size < 1 for size in sizes):
            raise ValueError("paired population sizes must be positive")


def evaluator_population_size(config: PymooRunConfig, objective_count: int) -> int:
    """Return the declared population or the evaluator's own default size."""
    size = config.population_size
    if size is not None:
        return size
    partitions = getattr(config, "partitions", None)
    if type(partitions) is int:
        return comb(partitions + objective_count - 1, objective_count - 1)
    reference_directions = getattr(config, "reference_directions", ())
    if reference_directions:
        return len(reference_directions)
    if hasattr(config, "reference_directions"):
        from mohh.moea.profile import MOEAD_POPULATION_SIZE

        return MOEAD_POPULATION_SIZE
    return _default_population(_registered_adapter(config), objective_count)


def _registered_adapter(config: PymooRunConfig) -> object:
    from mohh.moea.composition import default_moea_registry

    registry = default_moea_registry()
    for name in registry.names():
        try:
            return registry.build(name, config, OrderCrossover(), InversionMutation())
        except TypeError:
            continue
    raise ValueError("cannot determine evaluator population size")


def _default_population(algorithm: object, objective_count: int) -> int:
    builder = getattr(algorithm, "_build_algorithm", None)
    if not callable(builder):
        raise ValueError("cannot determine evaluator population size")
    resolved = builder()
    size = getattr(resolved, "pop_size", None)
    if type(size) is not int or size < 1:
        raise ValueError("cannot determine evaluator population size")
    return size
