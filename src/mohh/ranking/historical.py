"""Historical ranking against accumulated per-instance archives."""

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.indicators import morales_hypervolume
from mohh.ranking.archive import ArchiveState, add_front
from mohh.ranking.original import RankingSnapshot, _readonly
from mohh.ranking.positions import descending_positions


def rank_historical(
    results: tuple[EvaluationResult, ...],
    archives: Mapping[str, ArchiveState],
) -> RankingSnapshot:
    """Rank current and archived candidates under each instance's new nadir."""
    context = _validate_inputs(results, archives)
    updated = {
        instance: _add_results(archives[instance], results, instance)
        for instance in context.instance_ids
    }
    if len({frozenset(archive.fronts) for archive in updated.values()}) != 1:
        raise ValueError("archives must contain the same candidate cohort")
    candidates = _candidate_ids(updated, results)
    ranks, hypervolumes, nadirs = _per_instance_values(updated)
    fitness = {
        candidate: sum(ranks[instance][candidate] for instance in context.instance_ids)
        / len(context.instance_ids)
        for candidate in candidates
    }
    global_ranks = descending_positions(
        tuple(-fitness[candidate] for candidate in candidates)
    )
    return RankingSnapshot(
        candidates,
        _readonly(np.empty((0, 0), dtype=np.float64)),
        _readonly(np.empty((0,), dtype=np.float64)),
        MappingProxyType({}),
        MappingProxyType(dict(zip(candidates, global_ranks, strict=True))),
        MappingProxyType(fitness),
        instance_ranks=_freeze_nested(ranks),
        evaluation_context=context,
        instance_hypervolumes=_freeze_nested(hypervolumes),
        instance_nadirs=MappingProxyType(nadirs),
    )


def _validate_inputs(
    results: tuple[EvaluationResult, ...], archives: Mapping[str, ArchiveState]
) -> EvaluationContext:
    if not results or not archives:
        raise ValueError("historical ranking requires results and archives")
    for result in results:
        validate_result(result)
    context = results[0].context
    if any(result.context != context for result in results):
        raise ValueError("ranking requires one shared evaluation context")
    if set(archives) != set(context.instance_ids):
        raise ValueError("archives must match the evaluation instances")
    return context


def _add_results(
    archive: ArchiveState, results: tuple[EvaluationResult, ...], instance: str
) -> ArchiveState:
    for result in results:
        archive = add_front(archive, result.candidate_id, result.fronts[instance])
    return archive


def _candidate_ids(
    archives: Mapping[str, ArchiveState], results: tuple[EvaluationResult, ...]
) -> tuple[str, ...]:
    current = [result.candidate_id for result in results]
    historical = [
        candidate for archive in archives.values() for candidate in archive.fronts
    ]
    return tuple(dict.fromkeys(current + historical))


def _per_instance_values(
    archives: Mapping[str, ArchiveState],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, NDArray[np.float64]],
]:
    ranks, hypervolumes, nadirs = {}, {}, {}
    for instance, archive in archives.items():
        values = {
            candidate: morales_hypervolume(front, archive.nadir)
            for candidate, front in archive.fronts.items()
        }
        hypervolumes[instance] = values
        ranks[instance] = dict(
            zip(values, descending_positions(tuple(values.values())), strict=True)
        )
        nadirs[instance] = archive.nadir
    return ranks, hypervolumes, nadirs


def _freeze_nested(
    values: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType(
        {key: MappingProxyType(dict(value)) for key, value in values.items()}
    )
