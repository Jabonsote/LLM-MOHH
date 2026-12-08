"""Cohort ranking and fitness lookups backed by the historical ledger."""

from collections.abc import Mapping

from mohh.evaluation.history import HistoricalRankingLedger
from mohh.ranking import RankingSnapshot
from mohh.search.ge.core import Individual


def rank_active_cohort(
    ledger: HistoricalRankingLedger,
    genomes: Mapping[str, tuple[int, ...]],
    candidate_ids: tuple[str, ...],
) -> RankingSnapshot:
    """Rank only candidates that were evaluated under known genomes."""
    if not ledger.archives or not candidate_ids:
        raise ValueError("historical evaluator requires an active cohort")
    if any(candidate not in genomes for candidate in candidate_ids):
        raise ValueError("active cohort contains an unevaluated candidate")
    return ledger.rank(candidate_ids)


def cohort_fitness(
    genomes: Mapping[str, tuple[int, ...]],
    ranking: RankingSnapshot | None,
    population: tuple[Individual, ...],
) -> tuple[float, ...]:
    """Return scores from the ranking already published for this cohort."""
    try:
        return tuple(fitness(genomes, ranking, item) for item in population)
    except KeyError as error:
        raise ValueError("population contains an unevaluated candidate") from error


def fitness(
    genomes: Mapping[str, tuple[int, ...]],
    ranking: RankingSnapshot | None,
    item: Individual,
) -> float:
    if genomes.get(item.candidate_id) != item.genome:
        raise ValueError("candidate identity was reused for another genome")
    if ranking is None:
        raise ValueError("historical evaluator has no ranked candidates")
    return ranking.fitness[item.candidate_id]
