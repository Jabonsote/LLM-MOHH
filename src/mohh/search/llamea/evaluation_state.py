"""Versioned checkpoint codec for the LLaMEA cohort evaluator."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from mohh.evaluation import (
    EvaluationContext,
    HistoricalRankingLedger,
    InitialPopulationSnapshot,
)
from mohh.evaluation.initial_population_codec import (
    encode_initial_populations,
    restore_initial_populations,
)
from mohh.ranking import RankingSnapshot
from mohh.search.llamea.evaluation_state_readers import (
    _context_payload,
    _read_active_cohort,
    _read_archives,
    _read_evaluations,
    _read_fingerprints,
)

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


@dataclass(frozen=True, slots=True, eq=False)
class FrontView(Mapping[str, tuple[tuple[float, ...], ...]]):
    """Share the immutable ledger and materialize only requested front rows."""

    fronts: Mapping[str, Any]

    def __iter__(self) -> Iterator[str]:
        return iter(self.fronts)

    def __len__(self) -> int:
        return len(self.fronts)

    def __contains__(self, key: object) -> bool:
        return key in self.fronts

    def __getitem__(self, key: str) -> tuple[tuple[float, ...], ...]:
        return tuple(map(tuple, self.fronts[key].tolist()))


def snapshot_evaluator_state(
    context: EvaluationContext,
    ledger: HistoricalRankingLedger,
    fingerprints: Mapping[str, str],
    active_cohort: tuple[str, ...],
    evaluations_by_candidate: Mapping[str, int],
    initial_populations: Mapping[str, InitialPopulationSnapshot],
    legacy_initial_population_evidence_unavailable: bool,
    population_plan_id: str | None,
    *,
    incremental: bool = False,
) -> dict[str, object]:
    return {
        "schema": _SCHEMA,
        "context": _context_payload(context),
        "archives": {
            instance: (
                {
                    "context_id": archive.context_id,
                    "fronts": FrontView(archive.fronts),
                    "consolidated": archive.consolidated.tolist(),
                    "nadir": archive.nadir.tolist(),
                }
                if incremental
                else archive.to_payload()
            )
            for instance, archive in ledger.archives.items()
        },
        "candidate_fingerprints": fingerprints if incremental else dict(fingerprints),
        "active_cohort": list(active_cohort),
        "evaluations_by_candidate": evaluations_by_candidate
        if incremental
        else dict(evaluations_by_candidate),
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
    expected = dict(candidate_fingerprints)
    prior_ids = {
        candidate_id
        for candidate_id in restored.fingerprints
        if candidate_id.startswith("llamea:prior:")
    }
    if prior_ids:
        numbered_priors = {
            candidate_id
            for candidate_id in prior_ids
            if candidate_id.removeprefix("llamea:prior:").isdigit()
            and len(candidate_id.removeprefix("llamea:prior:")) == 4
        }
        expected_prior_ids = {
            "llamea:prior:initial",
            *(
                f"llamea:prior:{index:04}"
                for index in range(1, len(numbered_priors) + 1)
            ),
        }
        if prior_ids != expected_prior_ids or restored.fingerprints.get(
            "llamea:prior:initial"
        ) != expected.get("llamea:initial"):
            raise ValueError(
                "LLaMEA checkpoint evaluator prior fingerprints are inconsistent"
            )
        expected.update(
            {
                candidate_id: restored.fingerprints[candidate_id]
                for candidate_id in prior_ids
            }
        )
    if restored.fingerprints != expected:
        raise ValueError("LLaMEA checkpoint evaluator fingerprints are inconsistent")
    if restored.active_cohort != active_cohort:
        raise ValueError("LLaMEA checkpoint evaluator cohort is inconsistent")
    ranking = restored.ranking_snapshot
    if ranking is None or not set(active_cohort).issubset(ranking.candidate_ids):
        raise ValueError("LLaMEA checkpoint evaluator ranking is inconsistent")
    if ranking.fitness.get(incumbent_id) != incumbent_score:
        raise ValueError("LLaMEA checkpoint incumbent score is inconsistent")
