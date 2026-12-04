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
        _validate_snapshot_ids(self.candidate_ids)
        candidate_ids = set(self.candidate_ids)
        for name, values in (
            ("hypervolumes", self.hypervolumes),
            ("ranks", self.ranks),
            ("fitness", self.fitness),
        ):
            if values and set(values) != candidate_ids:
                raise ValueError(f"snapshot {name} keys must match candidates")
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


def _validate_snapshot_ids(candidate_ids: tuple[str, ...]) -> None:
    if not isinstance(candidate_ids, tuple) or not candidate_ids:
        raise ValueError("snapshot candidate IDs must be a nonempty tuple")
    if any(
        not isinstance(candidate, str) or not candidate.strip()
        for candidate in candidate_ids
    ):
        raise ValueError("snapshot candidate IDs must be nonempty strings")
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("snapshot candidate IDs must be unique")


def rank_cohort(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
) -> RankingSnapshot:
    """Rank all candidates against the same consolidated minimization front."""
    candidate_ids = _candidate_ids(candidate_fronts)
    fronts = _validated_fronts(candidate_fronts, candidate_ids)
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
    context, candidate_ids = _validated_results(results)
    instance_ranks, fitness, instance_hypervolumes, instance_nadirs = _rank_instances(
        results, context, candidate_ids
    )
    return RankingSnapshot(
        candidate_ids,
        _readonly(np.empty((0, 0), dtype=np.float64)),
        _readonly(np.empty((0,), dtype=np.float64)),
        MappingProxyType({}),
        MappingProxyType(_rank_fitness(candidate_ids, fitness)),
        MappingProxyType(fitness),
        instance_ranks=MappingProxyType(
            {
                instance: MappingProxyType(values)
                for instance, values in instance_ranks.items()
            }
        ),
        evaluation_context=context,
        instance_hypervolumes=MappingProxyType(
            {
                instance: MappingProxyType(values)
                for instance, values in instance_hypervolumes.items()
            }
        ),
        instance_nadirs=MappingProxyType(instance_nadirs),
    )


def _candidate_ids(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
) -> tuple[str, ...]:
    if not candidate_fronts:
        raise ValueError("candidate cohort must not be empty")
    candidate_ids = tuple(candidate_fronts)
    if any(
        not isinstance(candidate, str) or not candidate for candidate in candidate_ids
    ):
        raise ValueError("candidate identities must be nonempty strings")
    return candidate_ids


def _validated_fronts(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
    candidate_ids: tuple[str, ...],
) -> list[NDArray[np.float64]]:
    fronts = [_front(candidate_fronts[candidate]) for candidate in candidate_ids]
    if len({front.shape[1] for front in fronts}) != 1:
        raise ValueError("candidate fronts must have matching objective counts")
    return fronts


def _validated_results(
    results: tuple[EvaluationResult, ...],
) -> tuple[EvaluationContext, tuple[str, ...]]:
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
    return context, candidate_ids


def _rank_instances(
    results: tuple[EvaluationResult, ...],
    context: EvaluationContext,
    candidate_ids: tuple[str, ...],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, dict[str, float]],
    dict[str, NDArray[np.float64]],
]:
    instance_ranks: dict[str, dict[str, float]] = {}
    instance_hypervolumes: dict[str, dict[str, float]] = {}
    instance_nadirs: dict[str, NDArray[np.float64]] = {}
    values = dict.fromkeys(candidate_ids, 0.0)
    for instance_id in context.instance_ids:
        fronts = {result.candidate_id: result.fronts[instance_id] for result in results}
        snapshot = rank_cohort(fronts)
        ranks = snapshot.ranks
        instance_ranks[instance_id] = dict(ranks)
        instance_hypervolumes[instance_id] = dict(snapshot.hypervolumes)
        instance_nadirs[instance_id] = snapshot.nadir
        for candidate_id in candidate_ids:
            values[candidate_id] += ranks[candidate_id]
    count = len(context.instance_ids)
    fitness = {candidate: value / count for candidate, value in values.items()}
    return instance_ranks, fitness, instance_hypervolumes, instance_nadirs


def _rank_fitness(
    candidate_ids: tuple[str, ...], fitness: Mapping[str, float]
) -> dict[str, float]:
    positions = descending_positions(
        tuple(-fitness[candidate] for candidate in candidate_ids)
    )
    return dict(zip(candidate_ids, positions, strict=True))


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
