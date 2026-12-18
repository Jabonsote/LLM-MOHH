"""Ranking primitives for candidate cohorts."""

from mohh.ranking.aggregation import aggregate_mean_ranks
from mohh.ranking.archive import (
    ArchiveState as ArchiveState,
)
from mohh.ranking.archive import (
    add_front as add_front,
)
from mohh.ranking.archive import (
    add_fronts as add_fronts,
)
from mohh.ranking.archive import (
    empty_archive as empty_archive,
)
from mohh.ranking.fitness import average_fitness, fitness_from_indicator_rows
from mohh.ranking.historical import rank_archives, rank_historical
from mohh.ranking.models import RankingSnapshot
from mohh.ranking.original import rank_cohort
from mohh.ranking.positions import descending_positions

__all__ = [
    "RankingSnapshot",
    "ArchiveState",
    "add_front",
    "add_fronts",
    "average_fitness",
    "fitness_from_indicator_rows",
    "descending_positions",
    "rank_cohort",
    "rank_historical",
    "rank_archives",
    "empty_archive",
    "aggregate_mean_ranks",
]
