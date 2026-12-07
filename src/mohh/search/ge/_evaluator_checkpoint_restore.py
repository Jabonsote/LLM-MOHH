"""Validation and restoration helpers for historical GE evaluator state."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.ranking import ArchiveState


def _restore_active_cohort(
    raw: list[object] | tuple[object, ...], genomes: Mapping[str, tuple[int, ...]]
) -> tuple[str, ...]:
    cohort = tuple(candidate for candidate in raw if isinstance(candidate, str))
    if len(cohort) != len(raw):
        raise ValueError("historical evaluator active cohort is invalid")
    if len(set(cohort)) != len(cohort) or not set(cohort).issubset(genomes):
        raise ValueError("historical evaluator active cohort is inconsistent")
    return cohort


def _restore_archives(
    raw: Mapping[object, object], context: EvaluationContext
) -> dict[str, ArchiveState]:
    archives = {
        key: ArchiveState.from_payload(value)
        for key, value in raw.items()
        if isinstance(key, str) and isinstance(value, Mapping)
    }
    if set(archives) != set(context.instance_ids) or len(archives) != len(raw):
        raise ValueError("historical evaluator archives are invalid")
    if any(
        archive.context_id != context.archive_id(instance)
        for instance, archive in archives.items()
    ):
        raise ValueError("historical evaluator archive context does not match")
    return archives


def _restore_genomes(raw: Mapping[object, object]) -> dict[str, tuple[int, ...]]:
    genomes: dict[str, tuple[int, ...]] = {}
    for candidate_id, values in raw.items():
        if not isinstance(candidate_id, str) or not isinstance(values, (list, tuple)):
            raise ValueError("historical evaluator genome entry is invalid")
        if not values or any(type(value) is not int or value < 0 for value in values):
            raise ValueError("historical evaluator genome codons are invalid")
        genomes[candidate_id] = tuple(values)
    return genomes


def _restore_evaluations(raw: Mapping[object, object]) -> dict[str, int]:
    evaluations = {}
    for candidate_id, count in raw.items():
        if not isinstance(candidate_id, str) or type(count) is not int or count < 1:
            raise ValueError("historical evaluator candidate count is invalid")
        evaluations[candidate_id] = count
    return evaluations


def _matches_context(value: object, context: EvaluationContext) -> bool:
    if not isinstance(value, Mapping):
        return False
    instances = value.get("instance_ids")
    return (
        value.get("context_id") == context.context_id
        and isinstance(instances, (list, tuple))
        and tuple(instances) == context.instance_ids
        and value.get("moea_id") == context.moea_id
        and value.get("seed") == context.seed
        and value.get("budget_id") == context.budget_id
    )
