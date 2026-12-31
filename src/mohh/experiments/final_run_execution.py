"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from mohh.core.parallel import limit_blas_threads, resolve_workers
from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    missing_checkpoint_record,
)
from mohh.experiments._final_cell_run import record_cell_progress, run_cell
from mohh.experiments._final_cell_tasks import (
    _CellOutcome,
    _CellPlan,
    _CellTask,
    _PendingCell,
    build_task,
    pending_cells,
)
from mohh.experiments._final_progress import FinalProgress
from mohh.experiments.final_checkpoints import checkpoint_batch_from_results
from mohh.experiments.final_observation_reader import observations_from_payload
from mohh.experiments.final_operator_resolver import FinalOperatorSpec
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_setup import ResolvedFinalDesign, execution_id
from mohh.experiments.store import ExperimentRun
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.search.llamea.evaluation_progress import write_progress_snapshot

__all__ = ["FinalCellKey", "FinalCellBatch", "evaluate_final_cells", "final_cell_key"]


def _task_label(task: _CellTask) -> str:
    return (
        f"{task.candidate.candidate_id}/{task.instance_id}/"
        f"{task.evaluator.definition.evaluator_moea_id}/"
        f"rep-{task.repetition.repetition}"
    )


def _cell_shard_assignment() -> tuple[int, int] | None:
    """Return the optional Slurm cell partition, or ``None`` locally."""
    raw_index = os.environ.get("MOHH_FINAL_CELL_SHARD_INDEX", "").strip()
    raw_count = os.environ.get("MOHH_FINAL_CELL_SHARD_COUNT", "").strip()
    if not raw_index and not raw_count:
        return None
    if not (raw_index.isdigit() and raw_count.isdigit()):
        raise ValueError("final cell shard variables must be non-negative integers")
    index, count = int(raw_index), int(raw_count)
    if count < 1 or index >= count:
        raise ValueError("final cell shard index must be less than its count")
    return index, count


def _claim_cell(ordinal: int) -> bool:
    """Atomically claim a cell when the cluster queue is enabled."""
    queue = os.environ.get("MOHH_FINAL_CELL_QUEUE", "").strip()
    if not queue:
        return True
    try:
        Path(queue, str(ordinal)).mkdir()
    except FileExistsError:
        return False
    return True


@dataclass(frozen=True)
class FinalCellBatch:
    """Available observations and explicit missing-budget evidence."""

    observations: tuple[FinalObservation, ...]
    missing_checkpoints: tuple[dict[str, object], ...]


def _record_outcome(
    run: ExperimentRun,
    budget_ids: Mapping[int, str],
    missing_checkpoints: list[dict[str, object]],
    task: _CellTask,
    outcome: _CellOutcome,
) -> float:
    """Persist a cell and return the cost of serialization and artifact writes."""
    batch = checkpoint_batch_from_results(
        outcome.template, budget_ids, outcome.result.checkpoints
    )
    serialization_seconds, artifact_write_seconds = record_moea_execution(
        run,
        outcome.template,
        outcome.elapsed,
        outcome.result.checkpoints,
        attempt_number=task.attempt_number,
        observations=batch.observations,
    )
    missing_checkpoints.extend(
        missing_checkpoint_record(
            task.candidate,
            task.evaluator,
            task.instance_id,
            task.repetition,
            item.budget_id,
            item.requested_evaluations,
        )
        for item in batch.missing
    )
    elapsed = outcome.elapsed / 1_000_000_000
    record_cell_progress(
        task,
        "persisted",
        elapsed_seconds=elapsed,
        serialization_seconds=serialization_seconds,
        artifact_write_seconds=artifact_write_seconds,
        total_cell_seconds=elapsed + serialization_seconds + artifact_write_seconds,
    )
    return serialization_seconds + artifact_write_seconds


def _iter_tasks(
    pending: Iterable[_PendingCell], plan: _CellPlan, shard: tuple[int, int] | None
) -> Iterator[_CellTask]:
    completed_path = os.environ.get("MOHH_FINAL_COMPLETED_CELL_IDS", "").strip()
    completed_ids = (
        set(Path(completed_path).read_text(encoding="ascii").splitlines())
        if completed_path
        else set()
    )
    queue = os.environ.get("MOHH_FINAL_CELL_QUEUE", "").strip()
    # Ordinals belong to the original matrix, even after a partial resume.
    ordinal = -1
    for cell in pending:
        for repetition in plan.config.repetitions:
            ordinal += 1
            if not queue and shard is not None and ordinal % shard[1] != shard[0]:
                continue
            key = final_cell_key(
                cell.candidate, cell.evaluator, cell.instance_id, repetition
            )
            if key in plan.completed_cell_keys:
                continue
            if completed_ids and execution_id(*key) in completed_ids:
                continue
            if not queue or _claim_cell(ordinal):
                yield build_task(plan, cell, repetition, key)


def _run_tasks(
    pool: Executor,
    tasks: Iterator[_CellTask],
    capacity: int,
    progress: FinalProgress,
    on_task: Callable[[_CellTask, _CellOutcome], float],
) -> None:
    futures: dict[Future[_CellOutcome], _CellTask] = {}

    def submit_next() -> None:
        task = next(tasks, None)
        if task is not None:
            futures[pool.submit(run_cell, task)] = task

    # One cell per worker leaves the shared queue available for work stealing.
    for _ in range(capacity):
        submit_next()
    while futures:
        completed, _ = wait(futures, timeout=10.0, return_when=FIRST_COMPLETED)
        if not completed:
            active = next(iter(futures.values()))
            progress.heartbeat(len(futures), _task_label(active))
            continue
        for future in completed:
            task = futures.pop(future)
            evaluator_id = task.evaluator.definition.evaluator_moea_id
            try:
                outcome = future.result()
                persistence = on_task(task, outcome)
            except BaseException as error:
                progress.record(
                    failed=True,
                    error=f"{type(error).__name__}: {error}",
                    instance_id=task.instance_id,
                    evaluator_id=evaluator_id,
                )
                for other in futures:
                    other.cancel()
                raise
            progress.record(
                active=len(futures),
                instance_id=task.instance_id,
                evaluator_id=evaluator_id,
                completed_task=_task_label(task),
                elapsed_seconds=outcome.elapsed / 1_000_000_000,
                persistence_seconds=persistence,
            )
            submit_next()


def _execute(
    pending: Iterable[_PendingCell],
    plan: _CellPlan,
    run: ExperimentRun,
    total: int,
    on_task: Callable[[_CellTask, _CellOutcome], float],
) -> None:
    workers = resolve_workers(plan.config.workers)
    reused = len(plan.completed_cell_keys)
    if not os.environ.get("MOHH_FINAL_PROGRESS_PATH"):
        reused += int(os.environ.get("MOHH_FINAL_PROGRESS_REUSED", "0"))
    remaining = max(0, total - reused)
    progress = FinalProgress(run.directory, remaining, reused, workers)
    if not remaining:
        progress.publish("COMPLETE")
        return

    use_processes = workers > 1 and plan.registry is None
    pool_type = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    shard = _cell_shard_assignment()
    capacity = min(workers, remaining)
    try:
        if use_processes:
            limit_blas_threads()
        with pool_type(max_workers=capacity) as pool:
            tasks = _iter_tasks(pending, plan, shard)
            _run_tasks(pool, tasks, capacity, progress, on_task)
    except BaseException:
        progress.publish("FAILED")
        raise
    progress.publish("COMPLETE")


def evaluate_final_cells(
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    run: ExperimentRun,
    *,
    completed_cell_keys: frozenset[FinalCellKey] = frozenset(),
    completed_observations: tuple[FinalObservation, ...] = (),
    next_attempt_numbers: Mapping[FinalCellKey, int] | None = None,
    operator_specs: tuple[object, ...] = (),
) -> FinalCellBatch:
    """Execute pending cells and preserve each requested checkpoint status."""
    specs = tuple(
        item if isinstance(item, FinalOperatorSpec) else None for item in operator_specs
    )
    plan = _CellPlan(
        config,
        {},
        None if specs and all(item is not None for item in specs) else registry,
        completed_cell_keys,
        next_attempt_numbers,
        str(run.directory / "evaluation-progress.jsonl"),
    )
    budget_ids = {item.evaluations: item.budget_id for item in config.budgets}
    evaluator_totals = {
        item.definition.evaluator_moea_id: len(candidates)
        * sum(item.definition.applies_to(instance) for instance in design.instances)
        * len(config.repetitions)
        for item in design.evaluators
    }
    os.environ["MOHH_FINAL_PROGRESS_EVALUATOR_TOTALS"] = ";".join(
        f"{name}={total}" for name, total in evaluator_totals.items()
    )
    missing_checkpoints: list[dict[str, object]] = []
    pending = pending_cells(design, candidates, specs or (None,) * len(candidates))
    _execute(
        pending,
        plan,
        run,
        sum(evaluator_totals.values()),
        partial(_record_outcome, run, budget_ids, missing_checkpoints),
    )
    persisted: dict[tuple[str, str], FinalObservation] = {}
    for path in sorted((run.directory / "events").glob("final-observations-*.json")):
        for observation in observations_from_payload(
            json.loads(path.read_text(encoding="utf-8"))
        ):
            persisted[(observation.run_id, observation.budget_id)] = observation
    candidate_order = {
        candidate.candidate_id: index
        for index, (candidate, _) in enumerate(candidates)
    }
    evaluator_order = {
        evaluator.definition.evaluator_moea_id: index
        for index, evaluator in enumerate(design.evaluators)
    }
    instance_order = {
        instance_id: index
        for index, instance_id in enumerate(design.instances)
    }
    budget_order = {
        budget.budget_id: index
        for index, budget in enumerate(config.budgets)
    }
    observations = sorted(
        persisted.values(),
        key=lambda item: (
            candidate_order[item.candidate_id],
            evaluator_order[item.evaluator_moea_id],
            instance_order[item.instance_id],
            item.repetition,
            budget_order[item.budget_id],
        ),
    )
    if not observations:
        observations = list(completed_observations)

    write_progress_snapshot(run.directory / "evaluation-progress.jsonl")
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))
