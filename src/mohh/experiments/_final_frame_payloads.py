"""Stable JSON payload for one final budget/frame result snapshot."""

from typing import Any

import numpy as np

from mohh.evaluation.final import FinalFrameResult
from mohh.evaluation.final_contracts import (
    FinalMedianFront,
    FinalObservation,
    FinalScore,
)


def final_frame_payload(frame: FinalFrameResult, raw_sha256: str) -> dict[str, Any]:
    """Serialize one budget- and frame-specific result snapshot."""
    objectives = frame.observations[0].front.shape[1]
    return {
        "schema": "final-frame-result-4",
        "snapshot_id": frame.snapshot_id,
        **({"plan_id": frame.plan_id} if frame.plan_id is not None else {}),
        "frame_id": frame.frame_id,
        "protocol_version": frame.protocol_version,
        "dataset_split": frame.dataset_split,
        "evaluator_moea_ids": list(frame.evaluator_moea_ids),
        "budget_id": frame.budget_id,
        "candidate_ids": list(frame.candidate_ids),
        "raw_observations_sha256": raw_sha256,
        "instance_bounds": {
            key: {"minimum": low, "maximum": high}
            for key, (low, high) in frame.instance_bounds.items()
        },
        "instance_diagnostics": dict(frame.instance_diagnostics),
        "consolidated_fronts": {
            key: value.tolist() for key, value in frame.consolidated_fronts.items()
        },
        "normalized_consolidated_fronts": {
            key: value.tolist()
            for key, value in frame.normalized_consolidated_fronts.items()
        },
        "reference_point": [1.1] * objectives,
        "riesz_parameters": {
            "exponent": "m+1",
            "normalization": "instance_bounds",
            "kernel": "1 / euclidean_distance**(m+1)",
            "duplicate_points": "zero_kernel",
            "aggregation": "log1p(full_symmetric_kernel_sum)",
        },
        "scores": [_score_payload(item) for item in frame.scores],
        "run_fronts": [
            _run_front_payload(frame, item)
            for item in frame.observations
            if item.instance_id in frame.instance_bounds
        ],
        "median_fronts": [_median_payload(item) for item in frame.median_fronts],
        "median_fronts_by_indicator": {
            indicator: [_median_payload(item) for item in medians]
            for indicator, medians in sorted(frame.median_fronts_by_indicator.items())
        },
    }


def _score_payload(item: FinalScore | FinalMedianFront) -> dict[str, Any]:
    return {
        "candidate_id": item.candidate_id,
        "evaluator_moea_id": item.evaluator_moea_id,
        "evaluation_configuration_id": item.evaluation_configuration_id,
        "instance_id": item.instance_id,
        "repetition": item.repetition,
        "hypervolume": item.hypervolume,
        "riesz_energy": item.riesz_energy,
        "indicator_values": dict(item.indicator_values),
    }


def _median_payload(item: FinalMedianFront) -> dict[str, Any]:
    return {
        **_score_payload(item),
        "raw_front": item.raw_front.tolist(),
        "normalized_front": item.normalized_front.tolist(),
        "indicator": item.indicator,
    }


def _run_front_payload(
    frame: FinalFrameResult, item: FinalObservation
) -> dict[str, Any]:
    low, high = (
        np.asarray(values, dtype=np.float64)
        for values in frame.instance_bounds[item.instance_id]
    )
    normalized = (item.front - low) / (high - low)
    return {
        "candidate_id": item.candidate_id,
        "evaluator_moea_id": item.evaluator_moea_id,
        "evaluation_configuration_id": item.evaluation_configuration_id,
        "instance_id": item.instance_id,
        "repetition": item.repetition,
        "raw_front": item.front.tolist(),
        "normalized_front": normalized.tolist(),
    }
