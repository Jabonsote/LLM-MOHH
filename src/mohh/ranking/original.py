"""Small, explicit ranking pipeline for a single comparable context."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.contracts import (
    EvaluationContext,
    EvaluationResult,
    validate_result,
)
from mohh.fronts import nadir, nondominated
from mohh.indicators import morales_hypervolume
from mohh.ranking.positions import descending_positions


@dataclass(frozen=True)
class RankingSnapshot:
    """Complete ranking state for one cohort and one scientific context."""

    candidate_ids: tuple[str, ...]
    consolidated_front: NDArray[np.float64]
    nadir: NDArray[np.float64]
    hypervolumes: Mapping[str, float]
    ranks: Mapping[str, float]
    fitness: Mapping[str, float]
    protocol_version: str = "search-hv-1"
    instance_ranks: Mapping[str, Mapping[str, float]] = MappingProxyType({})
    evaluation_context: EvaluationContext | None = None
    instance_hypervolumes: Mapping[str, Mapping[str, float]] = MappingProxyType({})
    instance_nadirs: Mapping[str, NDArray[np.float64]] = MappingProxyType({})

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "consolidated_front", _readonly(self.consolidated_front)
        )
        object.__setattr__(self, "nadir", _readonly(self.nadir))
        object.__setattr__(
            self, "hypervolumes", MappingProxyType(dict(self.hypervolumes))
        )
        object.__setattr__(self, "ranks", MappingProxyType(dict(self.ranks)))
        object.__setattr__(self, "fitness", MappingProxyType(dict(self.fitness)))
        object.__setattr__(self, "instance_ranks", _freeze_nested(self.instance_ranks))
        object.__setattr__(
            self,
            "instance_hypervolumes",
            _freeze_nested(self.instance_hypervolumes),
        )
        object.__setattr__(
            self,
            "instance_nadirs",
            MappingProxyType(
                {key: _readonly(value) for key, value in self.instance_nadirs.items()}
            ),
        )


def rank_cohort(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
) -> RankingSnapshot:
    """Rank all candidates against the same consolidated minimization front."""
    if not candidate_fronts:
        raise ValueError("candidate cohort must not be empty")
    candidate_ids = tuple(candidate_fronts)
    if any(
        not isinstance(candidate, str) or not candidate for candidate in candidate_ids
    ):
        raise ValueError("candidate identities must be nonempty strings")
    fronts = [_front(candidate_fronts[candidate]) for candidate in candidate_ids]
    objective_counts = {front.shape[1] for front in fronts}
    if len(objective_counts) != 1:
        raise ValueError("candidate fronts must have matching objective counts")
    consolidated = nondominated(np.vstack(fronts))
    reference = nadir(consolidated)
    values = {
        candidate: morales_hypervolume(front, reference)
        for candidate, front in zip(candidate_ids, fronts, strict=True)
    }
    ranks_tuple = descending_positions(
        tuple(values[candidate] for candidate in candidate_ids)
    )
    ranks = dict(zip(candidate_ids, ranks_tuple, strict=True))
    fitness = dict(ranks)
    return RankingSnapshot(
        candidate_ids,
        _readonly(consolidated),
        _readonly(reference),
        MappingProxyType(values),
        MappingProxyType(ranks),
        MappingProxyType(fitness),
    )


def rank_evaluations(results: tuple[EvaluationResult, ...]) -> RankingSnapshot:
    """Rank a cohort of results evaluated under one identical context."""
    if not results:
        raise ValueError("evaluation cohort must not be empty")
    for result in results:
        validate_result(result)
    context = results[0].context
    if any(result.context != context for result in results):
        raise ValueError("ranking requires one shared evaluation context")
    candidate_ids = tuple(result.candidate_id for result in results)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate identities must be unique")
    instance_ranks: dict[str, dict[str, float]] = {}
    values: dict[str, float] = {candidate: 0.0 for candidate in candidate_ids}
    for instance_id in context.instance_ids:
        fronts = {result.candidate_id: result.fronts[instance_id] for result in results}
        instance_snapshot = rank_cohort(fronts)
        instance_ranks[instance_id] = dict(instance_snapshot.ranks)
        for candidate_id in candidate_ids:
            values[candidate_id] += instance_snapshot.ranks[candidate_id]
    count = len(context.instance_ids)
    fitness = {candidate: value / count for candidate, value in values.items()}
    ranks = MappingProxyType(
        dict(
            zip(
                candidate_ids,
                descending_positions(
                    tuple(-fitness[candidate] for candidate in candidate_ids)
                ),
                strict=True,
            )
        )
    )
    return RankingSnapshot(
        candidate_ids,
        _readonly(np.empty((0, 0), dtype=np.float64)),
        _readonly(np.empty((0,), dtype=np.float64)),
        MappingProxyType({}),
        ranks,
        MappingProxyType(fitness),
        instance_ranks=MappingProxyType(
            {
                instance: MappingProxyType(values)
                for instance, values in instance_ranks.items()
            }
        ),
        evaluation_context=context,
    )


def _front(values: NDArray[np.float64]) -> NDArray[np.float64]:
    front = np.asarray(values, dtype=np.float64)
    if front.ndim != 2 or front.shape[0] == 0:
        raise ValueError("candidate fronts must be nonempty matrices")
    if not np.isfinite(front).all():
        raise ValueError("candidate fronts must be finite")
    return front


def _readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    result = np.array(values, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def _freeze_nested(
    values: Mapping[str, Mapping[str, float]],
) -> Mapping[str, Mapping[str, float]]:
    return MappingProxyType(
        {key: MappingProxyType(dict(value)) for key, value in values.items()}
    )
