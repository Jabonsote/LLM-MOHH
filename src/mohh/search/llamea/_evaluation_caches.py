"""Mutable cohort caches for the LLaMEA permutation evaluator."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
    InitialPopulationSnapshot,
)
from mohh.search.llamea.evaluation_state import (
    RestoredEvaluationState,
    snapshot_evaluator_state,
)


@dataclass
class CohortCaches:
    fingerprints: dict[str, str] = field(default_factory=dict)
    active_cohort: tuple[str, ...] = ()
    evaluations: dict[str, int] = field(default_factory=dict)
    initial_populations: dict[str, InitialPopulationSnapshot] = field(
        default_factory=dict
    )
    legacy_evidence_unavailable: bool = False

    def validate_fingerprints(self, cohort: tuple[EvaluationSubject[Any], ...]) -> None:
        """Reject reused candidate identities that changed content."""
        for subject in cohort:
            previous = self.fingerprints.get(subject.candidate_id)
            if previous is not None and previous != subject.candidate_fingerprint:
                raise ValueError("candidate identity was reused for different content")

    def record_publish(
        self,
        cohort: tuple[EvaluationSubject[Any], ...],
        results: tuple[EvaluationResult, ...],
        active_cohort: tuple[str, ...],
    ) -> None:
        """Remember fingerprints and evaluation counters for one publish."""
        self.fingerprints.update(
            {subject.candidate_id: subject.candidate_fingerprint for subject in cohort}
        )
        self.evaluations.update(
            {result.candidate_id: result.evaluations for result in results}
        )
        self.active_cohort = active_cohort

    def apply_restored(self, restored: RestoredEvaluationState) -> None:
        """Replace cache contents with checkpointed values."""
        self.fingerprints = restored.fingerprints
        self.active_cohort = restored.active_cohort
        self.evaluations = restored.evaluations_by_candidate
        self.initial_populations = restored.initial_populations
        self.legacy_evidence_unavailable = (
            restored.legacy_initial_population_evidence_unavailable
        )

    def initial_views(self) -> Mapping[str, InitialPopulationSnapshot]:
        """Expose immutable snapshots without leaking mutable dictionaries."""
        return MappingProxyType(dict(self.initial_populations))


def snapshot_cohort_state(
    context: EvaluationContext,
    ledger: HistoricalRankingLedger,
    caches: CohortCaches,
    population_plan_id: str | None,
    *,
    incremental: bool = False,
) -> Mapping[str, object]:
    """Serialize archive fronts for checkpoint/replay without executable objects."""
    return snapshot_evaluator_state(
        context,
        ledger,
        caches.fingerprints,
        caches.active_cohort,
        caches.evaluations,
        caches.initial_populations,
        caches.legacy_evidence_unavailable,
        population_plan_id,
        incremental=incremental,
    )
