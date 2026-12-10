"""Apply pending evaluation results to the evaluator's mutable caches."""

from collections.abc import Mapping

from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import EvaluationResult
from mohh.evaluation.history import HistoricalRankingLedger
from mohh.ranking import RankingSnapshot
from mohh.search.ge._evaluator_results import prepare_published_results
from mohh.search.ge._evaluator_state import EvaluatorCaches


def apply_publish(
    ledger: HistoricalRankingLedger,
    pending: list[EvaluationResult],
    identities: Mapping[str, tuple[int, ...]],
    active_cohort: tuple[str, ...],
    context: EvaluationContext,
    caches: EvaluatorCaches,
) -> RankingSnapshot:
    """Publish one cohort and update caches before returning its ranking."""
    prepared_results, prepared_initial = prepare_published_results(
        pending, context, caches.initial_populations
    )
    ranking = ledger.publish(tuple(pending), active_cohort)
    caches.genomes.update(identities)
    caches.evaluations.update(
        {result.candidate_id: result.evaluations for result in pending}
    )
    caches.instance_results.update(prepared_results)
    caches.initial_populations.update(prepared_initial)
    return ranking
