"""Field readers for the LLaMEA cohort-evaluator checkpoint codec."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.ranking import ArchiveState


def _read_archives(raw: object, context: EvaluationContext) -> dict[str, ArchiveState]:
    if not isinstance(raw, Mapping):
        raise ValueError("historical ranking ledger archives are invalid")
    archives = {
        key: ArchiveState.from_payload(value)
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, Mapping)
    }
    if len(archives) != len(raw) or set(archives) != set(context.instance_ids):
        raise ValueError("historical ranking ledger instances are inconsistent")
    return archives


def _read_fingerprints(
    raw: object, archives: Mapping[str, ArchiveState]
) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise ValueError("historical ranking ledger fingerprints are invalid")
    fingerprints = {
        candidate_id: value
        for candidate_id, value in raw.items()
        if isinstance(candidate_id, str) and isinstance(value, str) and value.strip()
    }
    archive_ids = set(next(iter(archives.values())).fronts)
    if len(fingerprints) != len(raw) or set(fingerprints) != archive_ids:
        raise ValueError("historical ranking ledger identities are inconsistent")
    return fingerprints


def _read_active_cohort(
    raw: object, archives: Mapping[str, ArchiveState]
) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or any(
        not isinstance(candidate_id, str) for candidate_id in raw
    ):
        raise ValueError("historical ranking ledger active cohort is invalid")
    cohort = tuple(raw)
    archive_ids = set(next(iter(archives.values())).fronts)
    if len(set(cohort)) != len(cohort) or not set(cohort) <= archive_ids:
        raise ValueError("historical ranking ledger active cohort is unknown")
    if archive_ids and not cohort:
        raise ValueError("historical ranking ledger active cohort is missing")
    return cohort


def _read_evaluations(
    raw: object, archives: Mapping[str, ArchiveState]
) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        raise ValueError("historical ranking ledger evaluations are invalid")
    evaluations = {
        candidate_id: value
        for candidate_id, value in raw.items()
        if isinstance(candidate_id, str) and type(value) is int and value > 0
    }
    archive_ids = set(next(iter(archives.values())).fronts)
    if len(evaluations) != len(raw) or set(evaluations) != archive_ids:
        raise ValueError("historical ranking ledger evaluation counts are inconsistent")
    return evaluations


def _context_payload(context: EvaluationContext) -> dict[str, object]:
    return {
        "context_id": context.context_id,
        "instance_ids": context.instance_ids,
        "moea_id": context.moea_id,
        "seed": context.seed,
        "budget_id": context.budget_id,
    }
