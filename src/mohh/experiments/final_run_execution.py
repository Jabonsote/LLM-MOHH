"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

import json
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from mohh.core.parallel import limit_blas_threads, resolve_workers
from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_observation_reader import observations_from_payload
from mohh.experiments._final_cell_evidence import (
    FinalCellKey,
    final_cell_key,
    missing_checkpoint_record,
)
from mohh.experiments._final_cell_run import run_cell_group  # noqa: F401
from mohh.experiments._final_cell_tasks import (
    _CellGroup,
    _CellOutcome,
    _CellPlan,
    _CellTask,
    build_group,
)
from mohh.experiments._final_progress import FinalProgress
from mohh.experiments.final_checkpoints import checkpoint_batch_from_results
from mohh.experiments.final_operator_resolver import FinalOperatorSpec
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
    task: _CellTask,
    run: ExperimentRun,
    budget_ids: Mapping[int, str],
    missing_checkpoints: list[dict[str, object]],
) -> None:
    """Persist one executed cell and collect its observations and misses."""
    batch = checkpoint_batch_from_results(
        outcome.template, budget_ids, outcome.result.checkpoints
    )
    record_moea_execution(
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


def _pending_groups(
    plan: _CellPlan,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    operator_specs: tuple[FinalOperatorSpec | None, ...],
) -> list[_CellGroup]:
    """One transport group per candidate/evaluator/instance."""
    pending: list[_CellGroup] = []
    specs = {
        candidate.candidate_id: spec
        for (candidate, _), spec in zip(candidates, operator_specs, strict=True)
    }
    for candidate, operator in candidates:
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                group = build_group(
                    plan,
                    candidate,
                    None if specs[candidate.candidate_id] is not None else operator,
                    evaluator,
                    instance_id,
                    problem,
                    digest,
                    specs[candidate.candidate_id],
                )
                if group is not None:
                    pending.append(group)
    return pending


def _execute(
    pending: list[_CellGroup],
    config: FinalRunConfig,
    run: ExperimentRun,
    reused: int,
    on_group,
) -> None:
    workers = resolve_workers(config.workers)
    pending_cells = sum(len(group.repetitions) for group in pending)
    progress = FinalProgress(run.directory, pending_cells, reused, workers)
    if not pending:
        progress.publish("COMPLETE")
        return ()

    use_processes = all(group.operator_spec is not None for group in pending)
    if workers == 1:
        use_processes = False
    pool_type = ProcessPoolExecutor if use_processes else ThreadPoolExecutor
    try:
        if use_processes:
            limit_blas_threads()
        with pool_type(max_workers=min(workers, len(pending))) as pool:
            futures = {
                pool.submit(run_cell_group, group): index
                for index, group in enumerate(pending)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    group_outcomes = future.result()
                    on_group(pending[index], group_outcomes)
                except BaseException as error:
                    progress.record(
                        count=len(pending[index].repetitions),
                        failed=True,
                        error=f"{type(error).__name__}: {error}",
                    )
                    for other in futures:
                        other.cancel()
                    raise
                progress.record(count=len(pending[index].repetitions))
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
    missing_checkpoints: list[dict[str, object]] = []
    pending = _pending_groups(
        plan,
        design,
        candidates,
        specs if specs else (None,) * len(candidates),
    )
    def persist_group(
        group: _CellGroup, group_outcomes: tuple[_CellOutcome, ...]
    ) -> None:
        for task, outcome in zip(group.tasks(), group_outcomes, strict=True):
            _record_outcome(
                outcome, task, run, budget_ids, missing_checkpoints
            )

    _execute(
        pending,
        config,
        run,
        len(completed_cell_keys),
        persist_group,
    )
    persisted: dict[tuple[str, str], FinalObservation] = {}
    for path in sorted((run.directory / "events").glob("final-observations-*.json")):
        for observation in observations_from_payload(
            json.loads(path.read_text(encoding="utf-8"))
        ):
            persisted[(observation.run_id, observation.budget_id)] = observation
    observations = list(persisted.values())
    if not observations:
        observations = list(completed_observations)
    from mohh.search.llamea.evaluation_progress import write_progress_snapshot

    write_progress_snapshot(run.directory / "evaluation-progress.jsonl")
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))
