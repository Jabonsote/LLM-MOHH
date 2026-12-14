"""Median-run front selection for the final evaluation protocol."""

from typing import Literal

import numpy as np

from mohh.evaluation.final_contracts import (
    FinalMedianFront,
    FinalObservation,
    FinalScore,
)


def select_median_fronts(
    observations: tuple[FinalObservation, ...],
    scores: tuple[FinalScore, ...],
    bounds: dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
    *,
    indicator: Literal["HV", "Riesz"] = "HV",
) -> tuple[FinalMedianFront, ...]:
    """Select the observed median run for one indicator per candidate/instance."""
    if indicator not in ("HV", "Riesz"):
        raise ValueError(f"unsupported final median indicator: {indicator!r}")
    by_run = {
        (
            item.candidate_id,
            item.evaluator_moea_id,
            item.evaluation_configuration_id,
            item.instance_id,
            item.repetition,
        ): item
        for item in observations
    }
    groups: dict[tuple[str, str, str, str], list[FinalScore]] = {}
    for score in scores:
        key = (
            score.candidate_id,
            score.evaluator_moea_id,
            score.evaluation_configuration_id,
            score.instance_id,
        )
        groups.setdefault(key, []).append(score)
    selected = []
    for (candidate_id, evaluator, configuration, instance_id), runs in sorted(
        groups.items()
    ):
        ordered = sorted(runs, key=lambda item: item.repetition)
        metric = (
            (lambda item: item.hypervolume)
            if indicator == "HV"
            else (lambda item: item.riesz_energy)
        )
        ranked = sorted(ordered, key=lambda item: (metric(item), item.repetition))
        score = ranked[len(ranked) // 2]
        observation = by_run[
            (
                candidate_id,
                evaluator,
                configuration,
                instance_id,
                score.repetition,
            )
        ]
        low, high = (
            np.asarray(values, dtype=np.float64) for values in bounds[instance_id]
        )
        normalized = (observation.front - low) / (high - low)
        selected.append(
            FinalMedianFront(
                candidate_id,
                evaluator,
                configuration,
                instance_id,
                score.repetition,
                score.hypervolume,
                observation.front,
                normalized,
                score.riesz_energy,
                indicator,
            )
        )
    return tuple(selected)
