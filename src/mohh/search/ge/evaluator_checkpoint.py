"""JSON-compatible state codec for the historical GE evaluator."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.initial_population_codec import (
    encode_initial_populations,
    restore_initial_populations,
)
from mohh.ranking import ArchiveState, RankingSnapshot, rank_archives
from mohh.search.ge._evaluator_checkpoint_candidates import (
    _encode_instance_results,
    _restore_instance_results,
    _validate_instance_results,
)

_SCHEMA = "ge-historical-evaluator-8"
_PREVIOUS_SCHEMA = "ge-historical-evaluator-7"


def encode_state(
    context: EvaluationContext,
    archives: Mapping[str, ArchiveState],
    genomes: Mapping[str, tuple[int, ...]],
    evaluations_by_candidate: Mapping[str, int],
    evaluation_count: int,
    active_cohort: tuple[str, ...],
    instance_results_by_candidate: Mapping[str, Mapping[str, CandidateInstanceResult]],
    initial_populations: Mapping[str, InitialPopulationSnapshot],
    population_plan_id: str | None,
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
        "initial_populations": encode_initial_populations(initial_populations),
        "population_plan_id": population_plan_id,
        "candidate_instance_results": _encode_instance_results(
            instance_results_by_candidate
        ),
    }


def decode_state(
    state: Mapping[str, object],
    context: EvaluationContext,
    *,
    allow_legacy_verification: bool = False,
) -> tuple[
    dict[str, ArchiveState],
    dict[str, tuple[int, ...]],
    dict[str, int],
    dict[str, dict[str, CandidateInstanceResult]],
    dict[str, InitialPopulationSnapshot],
    tuple[str, ...],
    RankingSnapshot | None,
]:
    """Validate a state document and reconstruct its ranking snapshot."""
    schema = state.get("schema")
    legacy_verification = (
        allow_legacy_verification and schema == "ge-historical-evaluator-5"
    )
    legacy_v6 = allow_legacy_verification and schema == "ge-historical-evaluator-6"
    if (
        schema not in {_SCHEMA, _PREVIOUS_SCHEMA}
        and not legacy_verification
        and not legacy_v6
    ):
        raise ValueError("unsupported historical evaluator state")
    if schema == _SCHEMA:
        plan_id = state.get("population_plan_id")
        if plan_id is not None and (
            not isinstance(plan_id, str) or not plan_id.strip()
        ):
            raise ValueError("historical evaluator population plan identity is invalid")
    if not _matches_context(state.get("context"), context):
        raise ValueError("historical evaluator context does not match")
    raw_archives = state.get("archives")
    raw_genomes = state.get("genomes")
    raw_evaluations = state.get("evaluations_by_candidate")
    count = state.get("evaluation_count")
    raw_cohort = state.get("active_cohort")
    raw_instance_results = state.get("candidate_instance_results", {})
    raw_initial_populations = state.get("initial_populations", {})
    if (
        not isinstance(raw_archives, Mapping)
        or not isinstance(raw_genomes, Mapping)
        or not isinstance(raw_evaluations, Mapping)
        or not isinstance(raw_instance_results, Mapping)
        or not isinstance(raw_initial_populations, Mapping)
        or not isinstance(raw_cohort, (list, tuple))
    ):
        raise ValueError("historical evaluator state is incomplete")
    if type(count) is not int or count < 0:
        raise ValueError("historical evaluator evaluation count is invalid")
    archives = _restore_archives(raw_archives, context)
    genomes = _restore_genomes(raw_genomes)
    evaluations = _restore_evaluations(raw_evaluations)
    instance_results = _restore_instance_results(raw_instance_results, context)
    initial_populations = restore_initial_populations(raw_initial_populations, context)
    active_cohort = _restore_active_cohort(raw_cohort, genomes)
    cohorts = {frozenset(archive.fronts) for archive in archives.values()}
    if len(cohorts) != 1 or next(iter(cohorts)) != set(genomes):
        raise ValueError("historical evaluator archives and genomes disagree")
    if set(evaluations) != set(genomes) or sum(evaluations.values()) != count:
        raise ValueError("historical evaluator counts and candidates disagree")
    _validate_instance_results(instance_results, genomes, archives, legacy_verification)
    if (
        not legacy_verification
        and not legacy_v6
        and genomes
        and set(initial_populations) != set(context.instance_ids)
    ):
        raise ValueError("initial population snapshots are incomplete")
    ranking = rank_archives(context, archives, active_cohort) if active_cohort else None
    return (
        archives,
        genomes,
        evaluations,
        instance_results,
        initial_populations,
        active_cohort,
        ranking,
    )


def resolve_candidate_instance_result(
    state: Mapping[str, object],
    context: EvaluationContext,
    candidate_id: str,
    instance_id: str,
) -> CandidateInstanceResult:
    """Resolve one exact decision set and its counts from persisted GE state."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate identity is required")
    if instance_id not in context.instance_ids:
        raise ValueError("instance identity is outside the evaluator context")
    _, _, _, results, _, _, _ = decode_state(state, context)
    try:
        return results[candidate_id][instance_id]
    except KeyError as error:
        raise ValueError("candidate-instance result is unavailable") from error


def resolve_initial_population(
    state: Mapping[str, object], context: EvaluationContext, instance_id: str
) -> InitialPopulationSnapshot:
    """Resolve the single shared initial MOEA population for an instance."""
    if instance_id not in context.instance_ids:
        raise ValueError("instance identity is outside the evaluator context")
    *_, initial_populations, _, _ = decode_state(state, context)
    try:
        return initial_populations[instance_id]
    except KeyError as error:
        raise ValueError("initial population snapshot is unavailable") from error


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
