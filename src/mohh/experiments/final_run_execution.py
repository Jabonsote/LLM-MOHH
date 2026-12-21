"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from mohh.core.parallel import parallel_map, resolve_workers
from mohh.evaluation.final import FinalObservation
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    missing_checkpoint_record,
)
from mohh.experiments._final_cell_run import run_cell  # noqa: F401
from mohh.experiments._final_cell_tasks import (
    _CellOutcome,
    _CellPlan,
    _CellTask,
    build_task,
)
from mohh.experiments._final_progress import FinalProgress
from mohh.experiments.final_checkpoints import checkpoint_batch_from_results
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_setup import ResolvedFinalDesign
from mohh.experiments.store import ExperimentRun
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator

__all__ = ["FinalCellKey", "FinalCellBatch", "evaluate_final_cells", "final_cell_key"]


@dataclass(frozen=True)
class FinalCellBatch:
    """Available observations and explicit missing-budget evidence."""

    observations: tuple[FinalObservation, ...]
    missing_checkpoints: tuple[dict[str, object], ...]


def _record_outcome(
    outcome: _CellOutcome,
    run: ExperimentRun,
    budget_ids: Mapping[int, str],
    observations: list[FinalObservation],
    missing_checkpoints: list[dict[str, object]],
) -> None:
    """Persist one executed cell and collect its observations and misses."""
    task = outcome.task
    record_moea_execution(
        run,
        outcome.template,
        outcome.elapsed,
        outcome.result.checkpoints,
        attempt_number=task.attempt_number,
    )
    batch = checkpoint_batch_from_results(
        outcome.template, budget_ids, outcome.result.checkpoints
    )
    observations.extend(batch.observations)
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


def _pending_tasks(
    plan: _CellPlan,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
) -> list[_CellTask]:
    """Tasks of every declared cell that is not already completed."""
    pending: list[_CellTask] = []
    for candidate, operator in candidates:
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                for repetition in plan.config.repetitions:
                    task = build_task(
                        plan,
                        candidate,
                        operator,
                        evaluator,
                        instance_id,
                        problem,
                        digest,
                        repetition,
                    )
                    if task is not None:
                        pending.append(task)
    return pending


def _execute(
    pending: list[_CellTask], config: FinalRunConfig, run: ExperimentRun, reused: int
) -> tuple[_CellOutcome, ...]:
    workers = resolve_workers(config.workers)
    progress = FinalProgress(run.directory, len(pending), reused, workers)

    def execute(task: _CellTask) -> _CellOutcome:
        try:
            result = run_cell(task)
        except Exception:
            progress.record(failed=True)
            raise
        progress.record()
        return result

    try:
        results = parallel_map(execute, pending, workers=workers, threads=True)
    except BaseException:
        progress.publish("FAILED")
        raise
    progress.publish("COMPLETE")
    return results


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
) -> FinalCellBatch:
    """Execute pending cells and preserve each requested checkpoint status."""
    plan = _CellPlan(
        config,
        {},
        registry,
        completed_cell_keys,
        next_attempt_numbers,
        str(run.directory / "evaluation-progress.jsonl"),
    )
    outcomes = _execute(
        _pending_tasks(plan, design, candidates), config, run, len(completed_cell_keys)
    )
    budget_ids = {item.evaluations: item.budget_id for item in config.budgets}
    observations: list[FinalObservation] = list(completed_observations)
    missing_checkpoints: list[dict[str, object]] = []
    for outcome in outcomes:
        _record_outcome(outcome, run, budget_ids, observations, missing_checkpoints)
    from mohh.search.llamea.evaluation_progress import write_progress_snapshot

    write_progress_snapshot(run.directory / "evaluation-progress.jsonl")
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))
