"""Explicit ordinal aggregation for independent MOEA ranking snapshots."""

from collections.abc import Mapping

from mohh.ranking.models import RankingSnapshot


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
    if any(snapshot.evaluation_context is None for snapshot in snapshots.values()):
        if any(
            snapshot.evaluation_context is not None for snapshot in snapshots.values()
        ):
            raise ValueError("snapshots must all declare an evaluation context")
    contexts = [
        snapshot.evaluation_context
        for snapshot in snapshots.values()
        if snapshot.evaluation_context is not None
    ]
    if contexts and any(
        context.instance_ids != contexts[0].instance_ids
        or context.seed != contexts[0].seed
        or context.budget_id != contexts[0].budget_id
        for context in contexts[1:]
    ):
        raise ValueError("snapshots must share instances, seed, and budget")
    if len({context.moea_id for context in contexts}) != len(contexts):
        raise ValueError("cooperative snapshots must use distinct MOEAs")
    return {
        candidate: sum(snapshot.fitness[candidate] for snapshot in snapshots.values())
        / len(snapshots)
        for candidate in candidate_ids
    }
