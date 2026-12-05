"""Evaluation orchestration for four isolated final comparison frames."""

from types import MappingProxyType
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence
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
from mohh.evaluation.final_plan import FinalEvaluationCell, FinalEvaluationPlan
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
    "FinalEvaluationPlan",
    "FinalEvaluationCell",
    "evaluate_final_frame",
    "evaluate_final_frames",
    "evaluate_final_budget_series",
]


def evaluate_final_frames(
    observations: tuple[FinalObservation, ...],
    plan: FinalEvaluationPlan | None = None,
) -> Mapping[str, FinalFrameResult]:
    """Score frames; passing ``plan`` requires exact declared cell coverage."""
    results = {
        frame_id: evaluate_final_frame(observations, frame_id, plan=plan)
        for frame_id in FRAME_METHODS
    }
    return MappingProxyType(results)


def evaluate_final_budget_series(
    observations: tuple[FinalObservation, ...],
    plan: FinalEvaluationPlan | None = None,
) -> Mapping[tuple[str, str], FinalFrameResult]:
    """Evaluate each budget; a plan also requires its complete budget set."""
    if not observations:
        raise ValueError("at least one final observation is required")
    validate_final_budget_evidence(observations)
    observed_budgets = {item.budget_id for item in observations}
    if plan is not None and observed_budgets != set(plan.budget_ids):
        raise ValueError("observed budgets do not match the declared evaluation plan")
    results = {}
    for budget_id in sorted(observed_budgets):
        cohort = tuple(item for item in observations if item.budget_id == budget_id)
        for frame_id, frame in evaluate_final_frames(cohort, plan=plan).items():
            results[(budget_id, frame_id)] = frame
    return MappingProxyType(results)


def evaluate_final_frame(
    observations: tuple[FinalObservation, ...],
    frame_id: str,
    plan: FinalEvaluationPlan | None = None,
) -> FinalFrameResult:
    """Evaluate one frame; ``plan`` opts into strict declared-matrix checks."""
    if frame_id not in FRAME_METHODS:
        raise ValueError(f"unknown final comparison frame: {frame_id}")
    methods = FRAME_METHODS[frame_id]
    selected = tuple(item for item in observations if item.method in methods)
    missing = methods - {item.method for item in selected}
    if missing:
        raise ValueError(
            f"frame {frame_id} is missing participant families: "
            f"{', '.join(sorted(missing))}"
        )
    validate_observations(selected)
    if plan is not None:
        plan.validate_cells(frame_id, selected[0].budget_id, selected)
    return _evaluate_frame(frame_id, selected, plan)


def _evaluate_frame(
    frame_id: str,
    observations: tuple[FinalObservation, ...],
    plan: FinalEvaluationPlan | None = None,
) -> FinalFrameResult:
    validate_frame_balance(frame_id, observations)
    bounds, fronts, diagnostics = _instance_scales(frame_id, observations)
    normalized_fronts = _normalize_fronts(bounds, fronts)
    scores = tuple(
        _score(item, bounds[item.instance_id])
        for item in observations
        if item.instance_id in bounds
    )
    medians = select_median_fronts(observations, scores, bounds)
    context = observations[0]
    return FinalFrameResult(
        frame_id=frame_id,
        snapshot_id=frame_snapshot_id(
            frame_id, observations, plan_id=plan.plan_id if plan is not None else None
        ),
        dataset_split=context.dataset_split,
        evaluator_moea_ids=tuple(
            sorted({item.evaluator_moea_id for item in observations})
        ),
        budget_id=context.budget_id,
        candidate_ids=tuple(sorted({item.candidate_id for item in observations})),
        instance_bounds=MappingProxyType(bounds),
        instance_diagnostics=MappingProxyType(diagnostics),
        consolidated_fronts=MappingProxyType(fronts),
        normalized_consolidated_fronts=MappingProxyType(normalized_fronts),
        observations=observations,
        scores=scores,
        median_fronts=medians,
        plan_id=plan.plan_id if plan is not None else None,
    )


def _instance_scales(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> tuple[
    dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
    dict[str, NDArray[np.float64]],
    dict[str, str],
]:
    bounds = {}
    fronts = {}
    diagnostics = {}
    instance_ids = sorted({item.instance_id for item in observations})
    for instance_id in instance_ids:
        points = np.vstack(
            [item.front for item in observations if item.instance_id == instance_id]
        )
        frame = reference_hv_frame(points)
        low, high = frame.min(axis=0), frame.max(axis=0)
        zero_width = np.flatnonzero(high == low).tolist()
        if zero_width:
            diagnostics[instance_id] = (
                f"invalid_zero_width_scale: objective_indices={zero_width}"
            )
            continue
        bounds[instance_id] = (tuple(low.tolist()), tuple(high.tolist()))
        frame.setflags(write=False)
        fronts[instance_id] = frame
    return bounds, fronts, diagnostics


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
