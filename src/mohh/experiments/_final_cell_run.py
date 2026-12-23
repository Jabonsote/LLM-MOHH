"""Execute one final-evaluation cell and build its observation template."""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.experiments._final_cell_tasks import _CellOutcome, _CellTask
from mohh.experiments.final_operator_resolver import resolve_final_operator_spec
from mohh.experiments.final_run_observation import observation_template
from mohh.experiments.final_run_sampling import (
    fixed_population_sampling,
    make_mutation,
)
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import Moea


def _adapter(task: _CellTask) -> Moea:
    """MOEA adapter of the cell, built from its evaluator and registry."""
    definition = task.evaluator.definition
    registry = task.registry or _default_registry()
    operator = task.operator
    if operator is None and task.operator_spec is not None:
        operator = resolve_final_operator_spec(task.operator_spec)
    if operator is None:
        raise ValueError("final cell has no resolved operator")
    return registry.build(
        definition.evaluator_moea_id,
        task.evaluator.algorithm,
        PermutationCrossover(operator, prob=definition.crossover_probability),
        make_mutation(definition),
        fixed_population_sampling(task.sample),
    )


@lru_cache(maxsize=1)
def _default_registry():
    """Reuse the immutable default registry inside each worker process."""
    return default_moea_registry()


def run_cell(task: _CellTask) -> _CellOutcome:
    """Execute one independent cell; every input determines its result."""
    from mohh.search.llamea.evaluation_progress import record_progress_event

    started_progress = __import__("time").perf_counter()
    record_progress_event(
        task.progress_path,
        candidate_id=task.candidate.candidate_id,
        instance_id=task.instance_id,
        evaluator_id=task.evaluator.configuration_id,
        repetition=task.repetition.repetition,
        budget_id=task.budget_id,
        status="started",
    )
    started = perf_counter_ns()
    try:
        adapter = _adapter(task)
        result = adapter.run(task.problem, task.repetition.seed)
    except Exception as error:
        record_progress_event(
            task.progress_path,
            candidate_id=task.candidate.candidate_id,
            instance_id=task.instance_id,
            evaluator_id=task.evaluator.configuration_id,
            repetition=task.repetition.repetition,
            budget_id=task.budget_id,
            status="failed",
            elapsed_seconds=__import__("time").perf_counter() - started_progress,
            error=type(error).__name__,
        )
        raise
    elapsed = perf_counter_ns() - started
    template = observation_template(
        task.candidate,
        task.evaluator,
        task.instance_id,
        task.digest,
        task.dataset_split,
        task.budget_id,
        task.sampling_configuration_id,
        task.paired_initial_population,
        task.repetition,
        result,
        elapsed,
        task.group_id,
        task.sampling_seed,
    )
    record_progress_event(
        task.progress_path,
        candidate_id=task.candidate.candidate_id,
        instance_id=task.instance_id,
        evaluator_id=task.evaluator.configuration_id,
        repetition=task.repetition.repetition,
        budget_id=task.budget_id,
        status="completed",
        objective_evaluations=result.evaluations,
        elapsed_seconds=__import__("time").perf_counter() - started_progress,
    )
    return _CellOutcome(task, result, template, elapsed)


__all__ = ["run_cell"]


__all__ = ["run_cell"]
