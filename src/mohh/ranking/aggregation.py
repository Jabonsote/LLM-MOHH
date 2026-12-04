"""Explicit ordinal aggregation for independent MOEA ranking snapshots."""

from collections.abc import Mapping

from mohh.ranking.original import RankingSnapshot


def aggregate_mean_ranks(
    snapshots: Mapping[str, RankingSnapshot],
) -> Mapping[str, float]:
    """Average ordinal fitness while keeping fronts and nadirs isolated."""
    if not snapshots:
        raise ValueError("at least one ranking snapshot is required")
    first = next(iter(snapshots.values()))
    candidate_ids = first.candidate_ids
    if not candidate_ids:
        raise ValueError("ranking snapshots must contain candidates")
    if any(snapshot.candidate_ids != candidate_ids for snapshot in snapshots.values()):
        raise ValueError("all snapshots must contain the same ordered cohort")
    return {
        candidate: sum(snapshot.fitness[candidate] for snapshot in snapshots.values())
        / len(snapshots)
        for candidate in candidate_ids
    }
