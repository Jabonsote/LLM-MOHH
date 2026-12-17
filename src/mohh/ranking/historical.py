"""Historical ranking against accumulated per-instance archives."""

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.identity import config_id
from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.indicators import hypervolume, riesz_energy
from mohh.ranking.archive import ArchiveState, add_front
from mohh.ranking.models import RankingSnapshot, freeze_nested, readonly
from mohh.ranking.positions import ascending_positions, descending_positions


def rank_historical(
    results: tuple[EvaluationResult, ...],
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
    indicator: str = "hypervolume",
) -> RankingSnapshot:
    """Rank an explicit active cohort against updated historical archives."""
    context = _validate_inputs(results, archives)
    updated = {
        instance: _add_results(archives[instance], results, instance)
        for instance in context.instance_ids
    }
    return rank_archives(context, updated, cohort_ids, indicator)


def rank_archives(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
    indicator: str = "hypervolume",
) -> RankingSnapshot:
    """Rank active candidates while all archived fronts define each nadir."""
    _validate_archives(context, archives, cohort_ids)
    if indicator not in ("hypervolume", "riesz"):
        raise ValueError(f"unsupported ranking indicator: {indicator!r}")
    candidates = cohort_ids
    ranks, indicator_values, nadirs = _per_instance_values(
        archives, candidates, indicator
    )
    fitness = {
        candidate: sum(ranks[instance][candidate] for instance in context.instance_ids)
        / len(context.instance_ids)
        for candidate in candidates
    }
    global_ranks = (
        ascending_positions(tuple(fitness[candidate] for candidate in candidates))
        if indicator == "riesz"
        else descending_positions(
            tuple(-fitness[candidate] for candidate in candidates)
        )
    )
    return RankingSnapshot(
        candidates,
        readonly(np.empty((0, 0), dtype=np.float64)),
        readonly(np.empty((0,), dtype=np.float64)),
        MappingProxyType({}),
        MappingProxyType(dict(zip(candidates, global_ranks, strict=True))),
        MappingProxyType(fitness),
        instance_ranks=freeze_nested(ranks),
        evaluation_context=context,
        instance_hypervolumes=freeze_nested(indicator_values),
        instance_nadirs=MappingProxyType(nadirs),
        instance_archive_ids=MappingProxyType(
            {instance: _archive_id(archive) for instance, archive in archives.items()}
        ),
        indicator=indicator,
        indicator_values=MappingProxyType(fitness),
        instance_indicator_values=freeze_nested(indicator_values),
    )


def _archive_id(archive: ArchiveState) -> str:
    return "historical-archive-v1:" + config_id(archive.to_payload())


def _validate_archives(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
) -> None:
    if not archives or set(archives) != set(context.instance_ids):
        raise ValueError("archives must match the evaluation instances")
    archived_cohorts = {frozenset(archive.fronts) for archive in archives.values()}
    if len(archived_cohorts) != 1:
        raise ValueError("archives must contain the same candidate cohort")
    if not cohort_ids or len(set(cohort_ids)) != len(cohort_ids):
        raise ValueError("active cohort IDs must be nonempty and unique")
    for instance, archive in archives.items():
        if archive.context_id != context.archive_id(instance):
            raise ValueError("archive context does not match evaluation context")
        if not set(cohort_ids).issubset(archive.fronts):
            raise ValueError("active cohort candidates must exist in every archive")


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


def _per_instance_values(
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
    indicator: str = "hypervolume",
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, NDArray[np.float64]],
]:
    ranks, indicator_values, nadirs = {}, {}, {}
    for instance, archive in archives.items():
        if indicator == "riesz":
            values = {
                candidate: riesz_energy(archive.fronts[candidate])
                for candidate in cohort_ids
            }
            positions = ascending_positions(tuple(values.values()))
        else:
            # The archive nadir is derived from its consolidated nondominated
            # front.  That is not a safe HV reference: a candidate can have a
            # point outside that front's box and pymoo silently clips it to
            # zero.  Use one strict, common reference built from every stored
            # candidate front, including dominated points, for this ranking.
            reference = _strict_hypervolume_reference(archive)
            values = {
                candidate: hypervolume(archive.fronts[candidate], reference)
                for candidate in cohort_ids
            }
            positions = descending_positions(tuple(values.values()))
        indicator_values[instance] = values
        ranks[instance] = dict(zip(values, positions, strict=True))
        nadirs[instance] = archive.nadir
    return ranks, indicator_values, nadirs


def _strict_hypervolume_reference(archive: ArchiveState) -> NDArray[np.float64]:
    """Return a finite minimization HV reference strictly worse than all points."""
    points = np.vstack(tuple(archive.fronts.values()))
    worst = np.max(points, axis=0)
    return np.nextafter(worst, np.full_like(worst, np.inf))
