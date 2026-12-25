"""Execute one final-evaluation cell and build its observation template."""

from __future__ import annotations

import resource
from functools import lru_cache
from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.experiments._final_cell_tasks import _CellGroup, _CellOutcome, _CellTask
from mohh.experiments.final_operator_resolver import resolve_final_operator_spec
from mohh.experiments.final_run_observation import observation_template
from mohh.experiments.final_run_sampling import (
    fixed_population_sampling,
    make_mutation,
)
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import Moea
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
def _default_registry():
    """Reuse the immutable default registry inside each worker process."""
    return default_moea_registry()


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def run_cell(task: _CellTask, *, emit_progress: bool = True) -> _CellOutcome:
    """Execute one independent cell; every input determines its result."""
    started_progress = __import__("time").perf_counter()
    _record_cell_progress(
        task.progress_path,
        emit_progress=emit_progress,
        candidate_id=task.candidate.candidate_id,
        instance_id=task.instance_id,
        evaluator_id=task.evaluator.configuration_id,
        repetition=task.repetition.repetition,
        budget_id=task.budget_id,
        status="started",
    )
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
        _record_cell_progress(
            task.progress_path,
            emit_progress=emit_progress,
            candidate_id=task.candidate.candidate_id,
            instance_id=task.instance_id,
            evaluator_id=task.evaluator.configuration_id,
            repetition=task.repetition.repetition,
            budget_id=task.budget_id,
            status="failed",
            elapsed_seconds=__import__("time").perf_counter() - started_progress,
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
    _record_cell_progress(
        task.progress_path,
        emit_progress=emit_progress,
        candidate_id=task.candidate.candidate_id,
        instance_id=task.instance_id,
        evaluator_id=task.evaluator.configuration_id,
        repetition=task.repetition.repetition,
        budget_id=task.budget_id,
        status="completed",
        objective_evaluations=result.evaluations,
        elapsed_seconds=__import__("time").perf_counter() - started_progress,
        cpu_seconds=_cpu_seconds() - started_cpu,
        **progress_fields,
    )
    return _CellOutcome(result, template, elapsed)


def run_cell_group(group: _CellGroup) -> tuple[_CellOutcome, ...]:
    """Run grouped repetitions sequentially inside one worker process."""
    tasks = group.tasks()
    _record_group_progress(tasks, "started")
    outcomes: list[_CellOutcome] = []
    try:
        for task in tasks:
            outcomes.append(run_cell(task, emit_progress=False))
    except Exception as error:
        _record_group_progress(tasks[: len(outcomes)], "completed", outcomes=outcomes)
        _record_group_progress(
            tasks[len(outcomes) :], "failed", error=type(error).__name__
        )
        raise
    _record_group_progress(tasks, "completed", outcomes=outcomes)
    return tuple(outcomes)


def _record_cell_progress(
    path: str | None, *, emit_progress: bool, **fields: object
) -> None:
    if emit_progress:
        record_progress_events(path, (fields,))


def _record_group_progress(
    tasks: tuple[_CellTask, ...],
    status: str,
    *,
    error: str | None = None,
    outcomes: list[_CellOutcome] | None = None,
) -> None:
    if not tasks:
        return
    events: list[dict[str, object]] = []
    for index, task in enumerate(tasks):
        event: dict[str, object] = {
            "candidate_id": task.candidate.candidate_id,
            "instance_id": task.instance_id,
            "evaluator_id": task.evaluator.configuration_id,
            "repetition": task.repetition.repetition,
            "budget_id": task.budget_id,
            "status": status,
            "error": error,
        }
        if outcomes is not None:
            outcome = outcomes[index]
            event["objective_evaluations"] = outcome.result.evaluations
            event["elapsed_seconds"] = outcome.elapsed / 1_000_000_000
        events.append(event)
    record_progress_events(tasks[0].progress_path, events)


__all__ = ["run_cell", "run_cell_group"]
