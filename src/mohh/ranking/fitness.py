"""Fitness aggregation for compatible ranking snapshots."""

from collections.abc import Iterable, Sequence


def average_fitness(ranks: Sequence[Sequence[float]]) -> tuple[float, ...]:
    """Average each candidate's rank across equally sized instances."""
    if not ranks:
        raise ValueError("at least one instance is required")
    width = len(ranks[0])
    if width == 0 or any(len(instance) != width for instance in ranks):
        raise ValueError("all instances must rank the same nonempty cohort")
    return tuple(sum(values) / len(ranks) for values in zip(*ranks, strict=True))


def fitness_from_indicator_rows(rows: Iterable[Sequence[float]]) -> tuple[float, ...]:
    """Rank indicator rows per instance and average their resulting ranks."""
    ranked = []
    for row in rows:
        from mohh.ranking.positions import descending_positions

        ranked.append(descending_positions(row))
    return average_fitness(ranked)
