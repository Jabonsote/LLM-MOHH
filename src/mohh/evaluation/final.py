"""Evaluation orchestration for four isolated final comparison frames."""

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_contracts import (
    FRAME_METHODS,
    FinalFrameResult,
    FinalMedianFront,
    FinalObservation,
    FinalScore,
)
from mohh.evaluation.final_fronts import reference_hv_frame
from mohh.evaluation.final_identity import frame_snapshot_id
from mohh.evaluation.final_medians import select_median_fronts
from mohh.evaluation.final_validation import (
    validate_frame_balance,
    validate_observations,
)
from mohh.indicators import hypervolume

FINAL_REFERENCE = 1.1
__all__ = [
    "FRAME_METHODS",
    "FinalFrameResult",
    "FinalMedianFront",
    "FinalObservation",
    "FinalScore",
    "evaluate_final_frame",
    "evaluate_final_frames",
    "evaluate_final_budget_series",
]


def evaluate_final_frames(
    observations: tuple[FinalObservation, ...],
) -> Mapping[str, FinalFrameResult]:
    """Score raw observations with independent, hash-identified frame scales."""
    results = {
        frame_id: evaluate_final_frame(observations, frame_id)
        for frame_id in FRAME_METHODS
    }
    return MappingProxyType(results)


def evaluate_final_budget_series(
    observations: tuple[FinalObservation, ...],
) -> Mapping[tuple[str, str], FinalFrameResult]:
    """Evaluate every frame independently for each observed budget."""
    if not observations:
        raise ValueError("at least one final observation is required")
    results = {}
    for budget_id in sorted({item.budget_id for item in observations}):
        cohort = tuple(item for item in observations if item.budget_id == budget_id)
        for frame_id, frame in evaluate_final_frames(cohort).items():
            results[(budget_id, frame_id)] = frame
    return MappingProxyType(results)


def evaluate_final_frame(
    observations: tuple[FinalObservation, ...], frame_id: str
) -> FinalFrameResult:
    """Evaluate one comparison profile without requiring other methods."""
    if frame_id not in FRAME_METHODS:
        raise ValueError(f"unknown final comparison frame: {frame_id}")
    methods = FRAME_METHODS[frame_id]
    selected = tuple(item for item in observations if item.method in methods)
    validate_observations(selected)
    return _evaluate_frame(frame_id, selected)


def _evaluate_frame(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> FinalFrameResult:
    methods = FRAME_METHODS[frame_id]
    missing = methods - {item.method for item in observations}
    if missing:
        raise ValueError(
            f"frame {frame_id} is missing participant families: "
            f"{', '.join(sorted(missing))}"
        )
    validate_frame_balance(frame_id, observations)
    bounds, fronts = _instance_scales(frame_id, observations)
    normalized_fronts = _normalize_fronts(bounds, fronts)
    scores = tuple(_score(item, bounds[item.instance_id]) for item in observations)
    medians = select_median_fronts(observations, scores, bounds)
    context = observations[0]
    return FinalFrameResult(
        frame_id=frame_id,
        snapshot_id=frame_snapshot_id(frame_id, observations),
        dataset_split=context.dataset_split,
        evaluator_moea_ids=tuple(
            sorted({item.evaluator_moea_id for item in observations})
        ),
        budget_id=context.budget_id,
        candidate_ids=tuple(sorted({item.candidate_id for item in observations})),
        instance_bounds=MappingProxyType(bounds),
        consolidated_fronts=MappingProxyType(fronts),
        normalized_consolidated_fronts=MappingProxyType(normalized_fronts),
        observations=observations,
        scores=scores,
        median_fronts=medians,
    )


def _instance_scales(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> tuple[
    dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
    dict[str, NDArray[np.float64]],
]:
    bounds = {}
    fronts = {}
    instance_ids = sorted({item.instance_id for item in observations})
    for instance_id in instance_ids:
        points = np.vstack(
            [item.front for item in observations if item.instance_id == instance_id]
        )
        frame = reference_hv_frame(points)
        low, high = frame.min(axis=0), frame.max(axis=0)
        if np.any(high == low):
            raise ValueError(
                f"frame {frame_id} has a degenerate scale for {instance_id}"
            )
        bounds[instance_id] = (tuple(low.tolist()), tuple(high.tolist()))
        frame.setflags(write=False)
        fronts[instance_id] = frame
    return bounds, fronts


def _score(
    item: FinalObservation,
    bounds: tuple[tuple[float, ...], tuple[float, ...]],
) -> FinalScore:
    low, high = (np.asarray(values, dtype=np.float64) for values in bounds)
    normalized = (item.front - low) / (high - low)
    value = hypervolume(normalized, np.full(normalized.shape[1], FINAL_REFERENCE))
    return FinalScore(
        item.candidate_id,
        item.evaluator_moea_id,
        item.evaluation_configuration_id,
        item.instance_id,
        item.repetition,
        value,
    )


def _normalize_fronts(
    bounds: dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
    fronts: dict[str, NDArray[np.float64]],
) -> dict[str, NDArray[np.float64]]:
    normalized = {}
    for instance_id, front in fronts.items():
        low, high = (np.asarray(values) for values in bounds[instance_id])
        values = (front - low) / (high - low)
        values.setflags(write=False)
        normalized[instance_id] = values
    return normalized
