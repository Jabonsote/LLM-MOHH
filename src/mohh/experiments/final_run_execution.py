"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass
from pathlib import Path

from mohh.core.parallel import limit_blas_threads, resolve_workers
from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    missing_checkpoint_record,
)
from mohh.experiments._final_cell_run import run_cell
from mohh.experiments._final_cell_tasks import (
    _CellOutcome,
    _CellPlan,
    _CellTask,
    build_task,
)
from mohh.experiments._final_progress import FinalProgress
from mohh.experiments.final_checkpoints import checkpoint_batch_from_results
from mohh.experiments.final_observation_reader import observations_from_payload
from mohh.experiments.final_operator_resolver import FinalOperatorSpec
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_setup import ResolvedFinalDesign, execution_id
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.experiments.store import ExperimentRun
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.search.llamea.evaluation_progress import record_progress_events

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
    outcome: _CellOutcome,
    task: _CellTask,
    run: ExperimentRun,
    budget_ids: Mapping[int, str],
    missing_checkpoints: list[dict[str, object]],
) -> tuple[tuple[FinalObservation, ...], float, float]:
    """Persist one executed cell and collect its observations and misses."""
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
    return batch.observations, serialization_seconds, artifact_write_seconds


@dataclass(frozen=True)
class _PendingCell:
    """Cheap cell descriptor; population sampling is deliberately deferred."""

    candidate: FinalRunCandidate
    operator: PairOperator | None
    evaluator: ResolvedFinalEvaluator
    instance_id: str
    problem: Problem
    digest: str
    operator_spec: FinalOperatorSpec | None


def _pending_cells(
    plan: _CellPlan,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    operator_specs: tuple[FinalOperatorSpec | None, ...],
) -> Iterator[_PendingCell]:
    """Yield descriptors without sampling populations or building groups."""
    specs = {
        candidate.candidate_id: spec
        for (candidate, _), spec in zip(candidates, operator_specs, strict=True)
    }
    for candidate, operator in candidates:
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                if not evaluator.definition.applies_to(instance_id):
                    continue
                yield _PendingCell(
                    candidate,
                    None if specs[candidate.candidate_id] is not None else operator,
                    evaluator,
                    instance_id,
                    problem,
                    digest,
                    specs[candidate.candidate_id],
                )


def _execute(  # noqa: C901
    pending: Iterable[_PendingCell],
    plan: _CellPlan,
    config: FinalRunConfig,
    run: ExperimentRun,
    reused: int,
    pending_cells: int,
    use_processes: bool,
    on_task,
) -> None:
    workers = resolve_workers(config.workers)
    if not os.environ.get("MOHH_FINAL_PROGRESS_PATH"):
        resume_reused = int(os.environ.get("MOHH_FINAL_PROGRESS_REUSED", "0"))
        pending_cells = max(0, pending_cells - resume_reused)
        reused += resume_reused
    progress = FinalProgress(run.directory, pending_cells, reused, workers)
    if not pending_cells:
        progress.publish("COMPLETE")
        return ()

    if workers == 1:
        use_processes = False
    pool_type = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    cell_shard = _cell_shard_assignment()
    try:
        if use_processes:
            limit_blas_threads()
        with pool_type(max_workers=min(workers, pending_cells)) as pool:
            def iter_tasks():
                ordinal = 0
                completed_path = os.environ.get(
                    "MOHH_FINAL_COMPLETED_CELL_IDS", ""
                ).strip()
                completed_ids = (
                    set(Path(completed_path).read_text(encoding="ascii").splitlines())
                    if completed_path
                    else set()
                )
                for cell in pending:
                    for repetition in config.repetitions:
                        key = final_cell_key(
                            cell.candidate, cell.evaluator, cell.instance_id, repetition
                        )
                        cell_ordinal = ordinal
                        ordinal += 1
                        if key in plan.completed_cell_keys:
                            continue
                        run_id = execution_id(
                            cell.candidate.candidate_id,
                            cell.evaluator.configuration_id,
                            cell.instance_id,
                            repetition.repetition,
                            repetition.seed,
                        )
                        if run_id in completed_ids:
                            continue
                        queue = os.environ.get("MOHH_FINAL_CELL_QUEUE", "").strip()
                        assigned = (
                            bool(queue)
                            or cell_shard is None
                            or cell_ordinal % cell_shard[1] == cell_shard[0]
                        )
                        if assigned and _claim_cell(cell_ordinal):
                            task = build_task(
                                plan,
                                cell.candidate,
                                cell.operator,
                                cell.evaluator,
                                cell.instance_id,
                                cell.problem,
                                cell.digest,
                                repetition,
                                cell.operator_spec,
                            )
                            if task is not None:
                                yield cell, task

            task_iter = iter_tasks()
            futures = {}

            def submit_next() -> bool:
                try:
                    group, task = next(task_iter)
                except StopIteration:
                    return False
                futures[pool.submit(run_cell, task)] = (group, task)
                return True

            # One in-flight cell per worker keeps the shared queue available
            # for work stealing instead of reserving a second batch locally.
            for _ in range(min(workers, pending_cells)):
                submit_next()
            while futures:
                completed, _ = wait(
                    futures, timeout=10.0, return_when=FIRST_COMPLETED
                )
                if not completed:
                    active = next(iter(futures.values()))[1]
                    progress.heartbeat(len(futures), _task_label(active))
                    continue
                for future in completed:
                    group, task = futures.pop(future)
                    try:
                        outcome = future.result()
                        persistence = on_task(group, task, outcome)
                    except BaseException as error:
                        progress.record(
                            count=1,
                            failed=True,
                            error=f"{type(error).__name__}: {error}",
                            instance_id=task.instance_id,
                            evaluator_id=task.evaluator.definition.evaluator_moea_id,
                        )
                        for other in futures:
                            other.cancel()
                        raise
                    progress.record(
                        count=1,
                        active=len(futures),
                        instance_id=task.instance_id,
                        evaluator_id=task.evaluator.definition.evaluator_moea_id,
                        completed_task=_task_label(task),
                        elapsed_seconds=outcome.elapsed / 1_000_000_000,
                        persistence_seconds=(
                            persistence[1] + persistence[2]
                            if persistence is not None
                            else None
                        ),
                    )
                    submit_next()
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
    pending = _pending_cells(
        plan,
        design,
        candidates,
        specs if specs else (None,) * len(candidates),
    )
    def persist_task(
        _group: object, task: _CellTask, outcome: _CellOutcome
    ) -> tuple[tuple[FinalObservation, ...], float, float]:
        observations, serialization_seconds, artifact_write_seconds = _record_outcome(
            outcome, task, run, budget_ids, missing_checkpoints
        )
        record_progress_events(
            task.progress_path,
            (
                {
                    "candidate_id": task.candidate.candidate_id,
                    "instance_id": task.instance_id,
                    "evaluator_id": task.evaluator.configuration_id,
                    "repetition": task.repetition.repetition,
                    "budget_id": task.budget_id,
                    "status": "persisted",
                    "elapsed_seconds": outcome.elapsed / 1_000_000_000,
                    "serialization_seconds": serialization_seconds,
                    "artifact_write_seconds": artifact_write_seconds,
                    "total_cell_seconds": (
                        outcome.elapsed / 1_000_000_000
                        + serialization_seconds
                        + artifact_write_seconds
                    ),
                },
            ),
        )
        return observations, serialization_seconds, artifact_write_seconds

    _execute(
        pending,
        plan,
        config,
        run,
        len(completed_cell_keys),
        sum(evaluator_totals.values())
        - len(completed_cell_keys),
        bool(specs) and all(item is not None for item in specs),
        persist_task,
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
    from mohh.search.llamea.evaluation_progress import write_progress_snapshot

    write_progress_snapshot(run.directory / "evaluation-progress.jsonl")
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))
