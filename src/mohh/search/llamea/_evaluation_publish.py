"""Publish one evaluated cohort and update evaluator caches."""

from typing import Any

from mohh.evaluation import (
    EvaluationContext,
    EvaluationResult,
    EvaluationSubject,
    HistoricalRankingLedger,
)
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.ranking import RankingSnapshot
from mohh.search.llamea._evaluation_caches import CohortCaches
from mohh.search.llamea.initial_population_validation import (
    validate_initial_populations,
)


def publish_cohort(
    ledger: HistoricalRankingLedger,
    cohort: tuple[EvaluationSubject[Any], ...],
    results: tuple[EvaluationResult, ...],
    candidate_ids: tuple[str, ...],
    context: EvaluationContext,
    population_plan: InitialPopulationPlan | None,
    caches: CohortCaches,
) -> RankingSnapshot:
    """Validate initial evidence, publish fronts, and record cohort counters."""
    prepared = validate_initial_populations(
        results,
        context.instance_ids,
        population_plan,
        caches.initial_populations,
        caches.legacy_evidence_unavailable,
    )
    snapshot = ledger.publish(results, candidate_ids)
    caches.record_publish(cohort, results, candidate_ids)
    caches.initial_populations.update(prepared)
    return snapshot
