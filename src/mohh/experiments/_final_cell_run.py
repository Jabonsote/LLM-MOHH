"""Execute one final-evaluation cell and build its observation template."""

from __future__ import annotations

import resource
from functools import lru_cache
from time import perf_counter, perf_counter_ns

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
from mohh.moea.registry import MoeaRegistry
from mohh.search.llamea.evaluation_progress import record_progress_events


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
def _default_registry() -> MoeaRegistry:
    """Reuse the immutable default registry inside each worker process."""
    return default_moea_registry()


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def run_cell(task: _CellTask) -> _CellOutcome:
    """Execute one independent cell; every input determines its result."""
    started_progress = perf_counter()
    record_cell_progress(task, "started")
    started = perf_counter_ns()
    started_cpu = _cpu_seconds()
    progress_fields = {
        "operator_id": task.candidate.operator_id,
        "operator_artifact_id": task.candidate.operator_artifact_id,
        "seed": task.repetition.seed,
        "sampling_seed": task.sampling_seed,
        "group_id": task.group_id,
    }
    try:
        adapter = _adapter(task)
        result = adapter.run(task.problem, task.repetition.seed)
    except Exception as error:
        record_cell_progress(
            task,
            "failed",
            elapsed_seconds=perf_counter() - started_progress,
            error=type(error).__name__,
            cpu_seconds=_cpu_seconds() - started_cpu,
            **progress_fields,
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
    record_cell_progress(
        task,
        "completed",
        objective_evaluations=result.evaluations,
        elapsed_seconds=perf_counter() - started_progress,
        cpu_seconds=_cpu_seconds() - started_cpu,
        **progress_fields,
    )
    return _CellOutcome(result, template, elapsed)


def record_cell_progress(task: _CellTask, status: str, **fields: object) -> None:
    event = {
        "candidate_id": task.candidate.candidate_id,
        "instance_id": task.instance_id,
        "evaluator_id": task.evaluator.configuration_id,
        "repetition": task.repetition.repetition,
        "budget_id": task.budget_id,
        "status": status,
        **fields,
    }
    record_progress_events(task.progress_path, (event,))
