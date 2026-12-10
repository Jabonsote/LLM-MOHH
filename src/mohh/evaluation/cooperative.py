"""Cooperative evaluation over independently ranked MOEA contexts."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from mohh.evaluation.contracts import EvaluationContext
from mohh.evaluation.permutation import MoeaRunner, evaluate_permutation_cohort
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.ranking.aggregation import aggregate_mean_ranks
from mohh.ranking.models import RankingSnapshot

Aggregator = Callable[[Mapping[str, RankingSnapshot]], Mapping[str, float]]


@dataclass(frozen=True)
class CooperativeEvaluation:
    """Independent snapshots and the explicitly selected global aggregation."""

    snapshots: Mapping[str, RankingSnapshot]
    fitness: Mapping[str, float]

    def __post_init__(self) -> None:
        if not self.snapshots:
            raise ValueError("cooperative evaluation requires snapshots")
        candidate_ids = set(next(iter(self.snapshots.values())).candidate_ids)
        if set(self.fitness) != candidate_ids:
            raise ValueError("cooperative fitness must match snapshot candidates")
        if any(not isfinite(float(value)) for value in self.fitness.values()):
            raise ValueError("cooperative fitness must be finite")
        object.__setattr__(self, "snapshots", MappingProxyType(dict(self.snapshots)))
        object.__setattr__(self, "fitness", MappingProxyType(dict(self.fitness)))


def evaluate_cooperative(
    candidates: Mapping[str, PairOperator],
    instances: Mapping[str, Problem],
    contexts: Mapping[str, tuple[EvaluationContext, MoeaRunner]],
    aggregate: Aggregator = aggregate_mean_ranks,
) -> CooperativeEvaluation:
    """Evaluate one cohort independently per MOEA and aggregate its ranks."""
    if not contexts:
        raise ValueError("at least one cooperative context is required")
    snapshots = {
        name: evaluate_permutation_cohort(candidates, instances, context, runner)
        for name, (context, runner) in contexts.items()
    }
    fitness = aggregate(snapshots)
    return CooperativeEvaluation(snapshots, fitness)
