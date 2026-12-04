"""JSON-compatible state codec for the historical GE evaluator."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.ranking import ArchiveState, RankingSnapshot, rank_archives

_SCHEMA = "ge-historical-evaluator-3"


def encode_state(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    genomes: Mapping[str, tuple[int, ...]],
    evaluations_by_candidate: Mapping[str, int],
    evaluation_count: int,
    active_cohort: tuple[str, ...],
) -> Mapping[str, object]:
    """Return a detached state document suitable for checkpoint serialization."""
    return {
        "schema": _SCHEMA,
        "context": {
            "context_id": context.context_id,
            "instance_ids": list(context.instance_ids),
            "moea_id": context.moea_id,
            "seed": context.seed,
            "budget_id": context.budget_id,
        },
        "archives": {key: value.to_payload() for key, value in archives.items()},
        "genomes": {key: list(value) for key, value in genomes.items()},
        "evaluations_by_candidate": dict(evaluations_by_candidate),
        "evaluation_count": evaluation_count,
        "active_cohort": list(active_cohort),
    }


def decode_state(
    state: Mapping[str, object], context: EvaluationContext
) -> tuple[
    dict[str, ArchiveState],
    dict[str, tuple[int, ...]],
    dict[str, int],
    tuple[str, ...],
    RankingSnapshot | None,
]:
    """Validate a state document and reconstruct its ranking snapshot."""
    if state.get("schema") != _SCHEMA:
        raise ValueError("unsupported historical evaluator state")
    if not _matches_context(state.get("context"), context):
        raise ValueError("historical evaluator context does not match")
    raw_archives = state.get("archives")
    raw_genomes = state.get("genomes")
    raw_evaluations = state.get("evaluations_by_candidate")
    count = state.get("evaluation_count")
    raw_cohort = state.get("active_cohort")
    if (
        not isinstance(raw_archives, Mapping)
        or not isinstance(raw_genomes, Mapping)
        or not isinstance(raw_evaluations, Mapping)
        or not isinstance(raw_cohort, (list, tuple))
    ):
        raise ValueError("historical evaluator state is incomplete")
    if type(count) is not int or count < 0:
        raise ValueError("historical evaluator evaluation count is invalid")
    archives = _restore_archives(raw_archives, context)
    genomes = _restore_genomes(raw_genomes)
    evaluations = _restore_evaluations(raw_evaluations)
    active_cohort = _restore_active_cohort(raw_cohort, genomes)
    cohorts = {frozenset(archive.fronts) for archive in archives.values()}
    if len(cohorts) != 1 or next(iter(cohorts)) != set(genomes):
        raise ValueError("historical evaluator archives and genomes disagree")
    if set(evaluations) != set(genomes) or sum(evaluations.values()) != count:
        raise ValueError("historical evaluator counts and candidates disagree")
    ranking = rank_archives(context, archives, active_cohort) if active_cohort else None
    return archives, genomes, evaluations, active_cohort, ranking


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
        archive.context_id != f"{context.context_id}/{context.moea_id}/{instance}"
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
