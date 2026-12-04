"""Ranking primitives for candidate cohorts."""

from mohh.ranking.aggregation import aggregate_mean_ranks
from mohh.ranking.archive import ArchiveState, add_front, empty_archive
from mohh.ranking.fitness import average_fitness
from mohh.ranking.historical import rank_historical
from mohh.ranking.original import RankingSnapshot, rank_cohort
from mohh.ranking.positions import descending_positions

__all__ = [
    "RankingSnapshot",
    "ArchiveState",
    "add_front",
    "average_fitness",
    "descending_positions",
    "rank_cohort",
    "rank_historical",
    "empty_archive",
    "aggregate_mean_ranks",
]
