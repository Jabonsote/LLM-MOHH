"""Preflight budget and paired-population constraints for final runs."""

from __future__ import annotations

from math import comb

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
    """Ensure paired comparisons can share one same-sized initial cohort."""
    if config.dataset_split == "test" and not config.paired_initial_population:
        raise ValueError("test evaluation requires paired initial populations")
    if not config.paired_initial_population:
        return
    for problem, _ in instances.values():
        sizes = {
            evaluator_population_size(item.algorithm, problem.n_obj)
            for item in evaluators
        }
        if len(sizes) > 1:
            raise ValueError("paired initial populations require equal evaluator sizes")


def evaluator_population_size(config: PymooRunConfig, objective_count: int) -> int:
    """Return explicit or reference-direction-derived population size."""
    size = config.population_size
    if size is not None:
        return size
    partitions = getattr(config, "partitions", None)
    if type(partitions) is not int:
        raise ValueError("cannot determine evaluator population size")
    return comb(partitions + objective_count - 1, objective_count - 1)
