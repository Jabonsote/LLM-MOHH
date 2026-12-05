"""Versioned checkpoint codec for the LLaMEA cohort evaluator."""

from collections.abc import Mapping
from dataclasses import dataclass

from mohh.evaluation import (
    EvaluationContext,
    HistoricalRankingLedger,
    InitialPopulationSnapshot,
)
from mohh.evaluation.initial_population_codec import (
    encode_initial_populations,
    restore_initial_populations,
)
from mohh.ranking import ArchiveState, RankingSnapshot

_SCHEMA = "historical-ranking-ledger-7"
_PREVIOUS_SCHEMA = "historical-ranking-ledger-6"
_LEGACY_SCHEMA = "historical-ranking-ledger-5"


@dataclass(frozen=True)
class RestoredEvaluationState:
    ledger: HistoricalRankingLedger
    fingerprints: dict[str, str]
    active_cohort: tuple[str, ...]
    ranking_snapshot: RankingSnapshot | None
    evaluations_by_candidate: dict[str, int]
    initial_populations: dict[str, InitialPopulationSnapshot]
    legacy_initial_population_evidence_unavailable: bool
    population_plan_id: str | None


def snapshot_evaluator_state(
    context: EvaluationContext,
    ledger: HistoricalRankingLedger,
    fingerprints: Mapping[str, str],
    active_cohort: tuple[str, ...],
    evaluations_by_candidate: Mapping[str, int],
    initial_populations: Mapping[str, InitialPopulationSnapshot],
    legacy_initial_population_evidence_unavailable: bool,
    population_plan_id: str | None,
) -> dict[str, object]:
    return {
        "schema": _SCHEMA,
        "context": _context_payload(context),
        "archives": {
            instance: archive.to_payload()
            for instance, archive in ledger.archives.items()
        },
        "candidate_fingerprints": dict(fingerprints),
        "active_cohort": list(active_cohort),
        "evaluations_by_candidate": dict(evaluations_by_candidate),
        "initial_populations": encode_initial_populations(initial_populations),
        "population_plan_id": population_plan_id,
        "legacy_initial_population_evidence_unavailable": (
            legacy_initial_population_evidence_unavailable
        ),
    }


def restore_evaluator_state(
    context: EvaluationContext, state: Mapping[str, object]
) -> RestoredEvaluationState:
    schema = state.get("schema")
    if schema not in {_SCHEMA, _PREVIOUS_SCHEMA, _LEGACY_SCHEMA}:
        raise ValueError("unsupported historical ranking ledger state")
    plan_id = state.get("population_plan_id") if schema == _SCHEMA else None
    if plan_id is not None and (not isinstance(plan_id, str) or not plan_id.strip()):
        raise ValueError("historical ranking ledger plan identity is invalid")
    if state.get("context") != _context_payload(context):
        raise ValueError("historical ranking ledger context does not match")
    archives = _read_archives(state.get("archives"), context)
    fingerprints = _read_fingerprints(state.get("candidate_fingerprints"), archives)
    evaluations = _read_evaluations(state.get("evaluations_by_candidate"), archives)
    active_cohort = _read_active_cohort(state.get("active_cohort"), archives)
    raw_initial = state.get("initial_populations", {})
    if not isinstance(raw_initial, Mapping):
        raise ValueError("historical ranking ledger initial populations are invalid")
    initial_populations = restore_initial_populations(raw_initial, context)
    legacy_unavailable = (
        schema == _LEGACY_SCHEMA
        or state.get("legacy_initial_population_evidence_unavailable") is True
    )
    if (
        schema == _SCHEMA
        and type(state.get("legacy_initial_population_evidence_unavailable"))
        is not bool
    ):
        raise ValueError("historical ranking ledger evidence status is invalid")
    if (
        schema == _SCHEMA
        and archives
        and next(iter(archives.values())).fronts
        and not legacy_unavailable
        and set(initial_populations) != set(context.instance_ids)
    ):
        raise ValueError("historical ranking ledger initial populations are incomplete")
    ledger = HistoricalRankingLedger(context)
    ledger.restore(archives)
    ranking = ledger.rank(active_cohort) if active_cohort else None
    return RestoredEvaluationState(
        ledger,
        fingerprints,
        active_cohort,
        ranking,
        evaluations,
        initial_populations,
        legacy_unavailable,
        plan_id,
    )


def validate_search_checkpoint(
    restored: RestoredEvaluationState,
    candidate_fingerprints: Mapping[str, str],
    active_cohort: tuple[str, ...],
    incumbent_id: str,
    incumbent_score: float,
) -> None:
    """Check that evaluator history agrees with the LLaMEA search boundary."""
    if restored.fingerprints != dict(candidate_fingerprints):
        raise ValueError("LLaMEA checkpoint evaluator fingerprints are inconsistent")
    if restored.active_cohort != active_cohort:
        raise ValueError("LLaMEA checkpoint evaluator cohort is inconsistent")
    ranking = restored.ranking_snapshot
    if ranking is None or ranking.candidate_ids != active_cohort:
        raise ValueError("LLaMEA checkpoint evaluator ranking is inconsistent")
    if ranking.fitness.get(incumbent_id) != incumbent_score:
        raise ValueError("LLaMEA checkpoint incumbent score is inconsistent")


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
