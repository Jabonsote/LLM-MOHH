"""Validation and preparation of GE evaluator results before publication."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationResult,
    InitialPopulationSnapshot,
)

PreparedResults = tuple[
    dict[str, dict[str, CandidateInstanceResult]],
    dict[str, InitialPopulationSnapshot],
]


def prepare_published_results(
    pending: list[EvaluationResult],
    context: EvaluationContext,
    stored_initial: Mapping[str, InitialPopulationSnapshot],
) -> PreparedResults:
    """Validate results and detach the data to be stored by the evaluator."""
    prepared_results: dict[str, dict[str, CandidateInstanceResult]] = {}
    prepared_initial: dict[str, InitialPopulationSnapshot] = {}
    for result in pending:
        instance_results = result.instance_results
        if instance_results is None:
            raise ValueError("GE evaluations must retain per-instance results")
        if set(instance_results) != set(context.instance_ids):
            raise ValueError("GE evaluation instance results are incomplete")
        initial = result.initial_populations
        if initial is None or set(initial) != set(context.instance_ids):
            raise ValueError("GE initial populations are incomplete")
        prepared_results[result.candidate_id] = dict(instance_results)
        for instance, snapshot in initial.items():
            _check_snapshot(instance, snapshot, stored_initial, prepared_initial)
    if set(prepared_initial) != set(context.instance_ids):
        raise ValueError("GE initial populations are incomplete")
    return prepared_results, prepared_initial


def _check_snapshot(
    instance: str,
    snapshot: InitialPopulationSnapshot,
    stored_initial: Mapping[str, InitialPopulationSnapshot],
    prepared_initial: dict[str, InitialPopulationSnapshot],
) -> None:
    existing = stored_initial.get(instance)
    pending_snapshot = prepared_initial.setdefault(instance, snapshot)
    if existing is not None and existing.content_sha256 != snapshot.content_sha256:
        raise ValueError(f"initial population changed for instance {instance!r}")
    if pending_snapshot.content_sha256 != snapshot.content_sha256:
        raise ValueError(
            f"candidates disagree on initial population for {instance!r}"
        )
