"""Ranking snapshot agreement for GE result summaries."""

import math
from typing import Any


def matches_ranking(result: Any, ranking: Any) -> bool:
    """Require result IDs, candidate order, ranks and fitness to match ranking."""
    if (
        not isinstance(result, dict)
        or result.get("ranking_snapshot_id") != ranking.snapshot_id
    ):
        return False
    candidates = result.get("candidate_ids")
    ranks = result.get("ranks")
    fitness = result.get("fitness")
    if not isinstance(candidates, list) or len(candidates) != len(set(candidates)):
        return False
    if not isinstance(ranks, dict) or not isinstance(fitness, dict):
        return False
    if set(candidates) != set(ranks) or set(candidates) != set(fitness):
        return False
    if tuple(candidates) != ranking.candidate_ids:
        return False
    if ranks != dict(ranking.ranks) or fitness != dict(ranking.fitness):
        return False
    return all(_finite_number(value) for value in (*ranks.values(), *fitness.values()))


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)
