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
from mohh.search.ge._evaluator_checkpoint_payload import SCHEMA, read_payload
from mohh.search.ge._evaluator_checkpoint_restore import (
    _restore_active_cohort,
    _restore_archives,
    _restore_evaluations,
    _restore_genomes,
)

_SCHEMA = SCHEMA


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
    ranking_indicator: str,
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
        "ranking_indicator": ranking_indicator,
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
    payload = read_payload(state, context, allow_legacy_verification)
    archives = _restore_archives(payload.archives, context)
    genomes = _restore_genomes(payload.genomes)
    evaluations = _restore_evaluations(payload.evaluations)
    instance_results = _restore_instance_results(payload.instance_results, context)
    initial_populations = restore_initial_populations(
        payload.initial_populations, context
    )
    active_cohort = _restore_active_cohort(payload.active_cohort, genomes)
    _require_archive_agreement(archives, genomes)
    _require_count_agreement(evaluations, genomes, payload.evaluation_count)
    _validate_instance_results(
        instance_results, genomes, archives, payload.legacy_verification
    )
    if (
        not payload.legacy_verification
        and not payload.legacy_compact
        and genomes
        and set(initial_populations) != set(context.instance_ids)
    ):
        raise ValueError("initial population snapshots are incomplete")
    ranking = (
        rank_archives(context, archives, active_cohort, payload.ranking_indicator)
        if active_cohort
        else None
    )
    return (
        archives,
        genomes,
        evaluations,
        instance_results,
        initial_populations,
        active_cohort,
        ranking,
    )


def _require_archive_agreement(
    archives: Mapping[str, ArchiveState], genomes: Mapping[str, tuple[int, ...]]
) -> None:
    cohorts = {frozenset(archive.fronts) for archive in archives.values()}
    if len(cohorts) != 1 or next(iter(cohorts)) != set(genomes):
        raise ValueError("historical evaluator archives and genomes disagree")


def _require_count_agreement(
    evaluations: Mapping[str, int], genomes: Mapping[str, tuple[int, ...]], count: int
) -> None:
    if set(evaluations) != set(genomes) or sum(evaluations.values()) != count:
        raise ValueError("historical evaluator counts and candidates disagree")
