"""Evaluation orchestration for four isolated final comparison frames."""

from types import MappingProxyType
from typing import Mapping

from mohh.evaluation._final_scaling import instance_scales, normalize_fronts
from mohh.evaluation._final_scoring import FINAL_REFERENCE, score_observation
from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence
from mohh.evaluation.final_contracts import (
    FINAL_FRAME_SPECS,
    FINAL_INDICATORS,
    FRAME_METHODS,
    REQUIRED_FINAL_METHODS,
    FinalFrameResult,
    FinalFrameSpec,
    FinalMedianFront,
    FinalObservation,
    FinalScore,
)
from mohh.evaluation.final_identity import frame_snapshot_id
from mohh.evaluation.final_medians import select_median_fronts
from mohh.evaluation.final_plan import FinalEvaluationCell, FinalEvaluationPlan
from mohh.evaluation.final_validation import (
    validate_frame_balance,
    validate_observations,
)

__all__ = [
    "FINAL_FRAME_SPECS",
    "FRAME_METHODS",
    "FinalFrameResult",
    "FinalFrameSpec",
    "FinalMedianFront",
    "FinalObservation",
    "FinalScore",
    "FinalEvaluationPlan",
    "FinalEvaluationCell",
    "FINAL_REFERENCE",
    "evaluate_final_frame",
    "evaluate_final_frames",
    "evaluate_final_budget_series",
    "final_frame",
    "buildable_frame_ids",
]


def final_frame(frame_id: str) -> FinalFrameSpec:
    """Resolve an immutable final-comparison frame declaration."""
    try:
        return FINAL_FRAME_SPECS[frame_id]
    except KeyError as error:
        raise ValueError(f"unknown final comparison frame: {frame_id}") from error


def buildable_frame_ids(
    methods: frozenset[str] | set[str],
) -> tuple[str, ...]:
    """Return the frames whose required participant families are present.

    A frame can be built when every *required* method of the frame (see
    :data:`REQUIRED_FINAL_METHODS`) is declared; optional methods such as
    ``ox``/``pbx``/``uobx`` never block a frame. For example a GE-only plan
    (``ge`` plus the classics) builds ``ge_vs_classics`` but not the LLaMEA
    frames, so publication can publish the buildable frames and skip the
    rest instead of failing.
    """
    present = frozenset(methods)
    return tuple(
        frame_id
        for frame_id, frame_methods in FRAME_METHODS.items()
        if (frame_methods & REQUIRED_FINAL_METHODS) <= present
    )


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


def evaluate_buildable_final_frames(
    observations: tuple[FinalObservation, ...],
    plan: FinalEvaluationPlan | None = None,
) -> Mapping[str, FinalFrameResult]:
    """Score only the frames the observed methods can actually build.

    Frames whose required participant families are absent (for example the
    LLaMEA frames of a GE-only plan) are skipped instead of raising.
    """
    buildable = buildable_frame_ids({item.method for item in observations})
    results = {
        frame_id: evaluate_final_frame(observations, frame_id, plan=plan)
        for frame_id in buildable
    }
    return MappingProxyType(results)


def evaluate_final_budget_series(
    observations: tuple[FinalObservation, ...],
    plan: FinalEvaluationPlan | None = None,
    *,
    only_buildable: bool = False,
) -> Mapping[tuple[str, str], FinalFrameResult]:
    """Evaluate each budget; a plan also requires its complete budget set.

    With ``only_buildable`` frames whose required participant families are
    absent from the cohort are skipped (GE-only plans publish
    ``ge_vs_classics`` only); the default keeps the strict all-frames
    contract.
    """
    if not observations:
        raise ValueError("at least one final observation is required")
    validate_final_budget_evidence(observations)
    observed_budgets = {item.budget_id for item in observations}
    if plan is not None and observed_budgets != set(plan.budget_ids):
        raise ValueError("observed budgets do not match the declared evaluation plan")
    observations_by_budget: dict[str, list[FinalObservation]] = {}
    for observation in observations:
        observations_by_budget.setdefault(observation.budget_id, []).append(observation)
    results = {}
    for budget_id in sorted(observed_budgets):
        cohort = tuple(observations_by_budget[budget_id])
        if only_buildable:
            frames = evaluate_buildable_final_frames(cohort, plan=plan)
        else:
            frames = evaluate_final_frames(cohort, plan=plan)
        for frame_id, frame in frames.items():
            results[(budget_id, frame_id)] = frame
    return MappingProxyType(results)


def evaluate_final_frame(
    observations: tuple[FinalObservation, ...],
    frame_id: str,
    plan: FinalEvaluationPlan | None = None,
) -> FinalFrameResult:
    """Evaluate one frame; ``plan`` opts into strict declared-matrix checks."""
    frame = final_frame(frame_id)
    methods = frozenset(frame.methods)
    selected = tuple(item for item in observations if item.method in methods)
    # ``ox`` participates only when a plan declares it; required families
    # must always be present so older plans without OX remain valid.
    missing = REQUIRED_FINAL_METHODS.intersection(methods) - {
        item.method for item in selected
    }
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
    bounds, fronts, diagnostics = instance_scales(frame_id, observations)
    normalized_fronts = normalize_fronts(bounds, fronts)
    scores = tuple(
        score_observation(item, bounds[item.instance_id])
        for item in observations
        if item.instance_id in bounds
    )
    medians_by_indicator = {
        indicator: select_median_fronts(
            observations, scores, bounds, indicator=indicator
        )
        for indicator in FINAL_INDICATORS
    }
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
        median_fronts=medians_by_indicator["HV"],
        median_fronts_by_indicator=medians_by_indicator,
        plan_id=plan.plan_id if plan is not None else None,
    )
