"""Small, explicit ranking pipeline for a single comparable context."""

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.core.fronts import nadir, nondominated
from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.indicators import hypervolume, riesz_energy
from mohh.ranking._input_validation import (
    candidate_ids,
    validated_fronts,
    validated_results,
)
from mohh.ranking.models import RankingSnapshot, readonly
from mohh.ranking.positions import ascending_positions, descending_positions
from mohh.ranking.reference import morales_reference

QUALITY_INDICATORS = ("hypervolume", "riesz")


def rank_cohort(
    candidate_fronts: Mapping[str, NDArray[np.float64]],
    indicator: str = "hypervolume",
) -> RankingSnapshot:
    """Rank all candidates against the same consolidated minimization front."""
    identities = candidate_ids(candidate_fronts)
    fronts = validated_fronts(candidate_fronts, identities)
    consolidated = nondominated(np.vstack(fronts))
    nadir_value = nadir(consolidated)
    reference = morales_reference(nadir_value)
    if indicator not in QUALITY_INDICATORS:
        raise ValueError(f"unsupported ranking indicator: {indicator!r}")
    if indicator == "riesz":
        values = {
            candidate: riesz_energy(candidate_front)
            for candidate, candidate_front in zip(identities, fronts, strict=True)
        }
        ranks_tuple = ascending_positions(
            tuple(values[candidate] for candidate in identities)
        )
    else:
        values = {
            candidate: hypervolume(candidate_front, reference)
            for candidate, candidate_front in zip(identities, fronts, strict=True)
        }
        ranks_tuple = descending_positions(
            tuple(values[candidate] for candidate in identities)
        )
    ranks = dict(zip(identities, ranks_tuple, strict=True))
    fitness = dict(ranks)
    return RankingSnapshot(
        identities,
        readonly(consolidated),
        readonly(nadir_value),
        MappingProxyType(values),
        MappingProxyType(ranks),
        MappingProxyType(fitness),
        indicator=indicator,
        indicator_values=MappingProxyType(values),
    )


def rank_evaluations(results: tuple[EvaluationResult, ...]) -> RankingSnapshot:
    """Rank a cohort of results evaluated under one identical context."""
    context, identities = validated_results(results)
    instance_ranks, fitness, instance_hypervolumes, instance_nadirs = _rank_instances(
        results, context, identities
    )
    return RankingSnapshot(
        identities,
        readonly(np.empty((0, 0), dtype=np.float64)),
        readonly(np.empty((0,), dtype=np.float64)),
        MappingProxyType({}),
        MappingProxyType(_rank_fitness(identities, fitness)),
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
        instance_indicator_values=MappingProxyType(
            {
                instance: MappingProxyType(values)
                for instance, values in instance_hypervolumes.items()
            }
        ),
    )


def _rank_instances(
    results: tuple[EvaluationResult, ...],
    context: EvaluationContext,
    identities: tuple[str, ...],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, float],
    dict[str, dict[str, float]],
    dict[str, NDArray[np.float64]],
]:
    instance_ranks: dict[str, dict[str, float]] = {}
    instance_hypervolumes: dict[str, dict[str, float]] = {}
    instance_nadirs: dict[str, NDArray[np.float64]] = {}
    values = dict.fromkeys(identities, 0.0)
    for instance_id in context.instance_ids:
        fronts = {result.candidate_id: result.fronts[instance_id] for result in results}
        snapshot = rank_cohort(fronts)
        ranks = snapshot.ranks
        instance_ranks[instance_id] = dict(ranks)
        instance_hypervolumes[instance_id] = dict(snapshot.hypervolumes)
        instance_nadirs[instance_id] = snapshot.nadir
        for candidate_id in identities:
            values[candidate_id] += ranks[candidate_id]
    count = len(context.instance_ids)
    fitness = {candidate: value / count for candidate, value in values.items()}
    return instance_ranks, fitness, instance_hypervolumes, instance_nadirs


def _rank_fitness(
    identities: tuple[str, ...], fitness: Mapping[str, float]
) -> dict[str, float]:
    positions = descending_positions(
        tuple(-fitness[candidate] for candidate in identities)
    )
    return dict(zip(identities, positions, strict=True))
