"""Generational ranking with archived fronts retained for audit."""

from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.fronts import nadir, nondominated
from mohh.core.identity import canonical_config
from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.indicators import hypervolume, riesz_energy
from mohh.ranking.archive import ArchiveState, add_fronts
from mohh.ranking.models import RankingSnapshot, freeze_nested, readonly
from mohh.ranking.positions import ascending_positions, descending_positions
from mohh.ranking.reference import morales_reference


def rank_historical(
    results: tuple[EvaluationResult, ...],
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
    indicator: str = "hypervolume",
) -> RankingSnapshot:
    """Rank the active cohort using a fresh CNDF for each instance."""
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
    """Rank the active cohort; archives are retained only for audit lineage."""
    _validate_archives(context, archives, cohort_ids)
    if indicator not in ("hypervolume", "riesz"):
        raise ValueError(f"unsupported ranking indicator: {indicator!r}")
    candidates = tuple(cohort_ids)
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
    # Preserve the exact v1 JCS envelope, including UTF-16 property ordering.
    shell = canonical_config(
        {
            "context_id": archive.context_id,
            "fronts": {},
            "consolidated": archive.consolidated.tolist(),
            "nadir": archive.nadir.tolist(),
        }
    )
    prefix, marker, suffix = shell.partition(b'"fronts":{}')
    if not marker:
        raise ValueError("missing archive identity field")
    digest = sha256(prefix + b'"fronts":{')
    entries = archive.encoded_fronts
    for i, key in enumerate(sorted(entries, key=lambda k: k.encode("utf-16-be"))):
        if i:
            digest.update(b",")
        digest.update(entries[key])
    digest.update(b"}" + suffix)
    return "historical-archive-v1:" + digest.hexdigest()


def _validate_archives(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    cohort_ids: tuple[str, ...],
) -> None:
    if not archives or set(archives) != set(context.instance_ids):
        raise ValueError("archives must match the evaluation instances")
    first = next(iter(archives.values())).fronts.keys()
    if any(archive.fronts.keys() != first for archive in archives.values()):
        raise ValueError("archives must contain the same candidate cohort")
    if not cohort_ids or len(set(cohort_ids)) != len(cohort_ids):
        raise ValueError("active cohort IDs must be nonempty and unique")
    for instance, archive in archives.items():
        if archive.context_id != context.archive_id(instance):
            raise ValueError("archive context does not match evaluation context")
        if any(candidate not in archive.fronts for candidate in cohort_ids):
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
    return add_fronts(
        archive,
        {result.candidate_id: result.fronts[instance] for result in results},
    )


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
        active_fronts = {
            candidate: archive.fronts[candidate] for candidate in cohort_ids
        }
        active_cndf = nondominated(np.vstack(tuple(active_fronts.values())))
        active_nadir = nadir(active_cndf)
        if indicator == "riesz":
            values = {
                candidate: riesz_energy(active_fronts[candidate])
                for candidate in cohort_ids
            }
            positions = ascending_positions(tuple(values.values()))
        else:
            values = {
                candidate: hypervolume(
                    active_fronts[candidate], morales_reference(active_nadir)
                )
                for candidate in cohort_ids
            }
            positions = descending_positions(tuple(values.values()))
        indicator_values[instance] = values
        ranks[instance] = dict(zip(values, positions, strict=True))
        nadirs[instance] = active_nadir
    return ranks, indicator_values, nadirs
