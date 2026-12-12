"""Persistence adapters for immutable final-evaluation snapshots."""

from collections.abc import Iterable, Mapping
from typing import Any

from mohh.evaluation.final import (
    FRAME_METHODS,
    FinalEvaluationPlan,
    FinalFrameResult,
    FinalObservation,
    evaluate_final_budget_series,
    evaluate_final_frame,
)
from mohh.experiments.final_artifact_payloads import (
    final_frame_payload,
    final_plan_payload,
    json_bytes,
    raw_observations_payload,
)
from mohh.experiments.final_pof import artifact_component
from mohh.experiments.store import ExperimentRun


def publish_final_pofs(run: ExperimentRun, frames: Iterable[FinalFrameResult]) -> None:
    """Publish POFs split by normalization and instance, plus one archive.

    Layout under ``results/``: ``budgets/<budget_id>/raw/<instance>/`` and
    ``budgets/<budget_id>/norm/<instance>/``, ordered
    dynamically by (instance, frame, budget, candidate, MOEA, repetition).
    ``pofs.zip`` mirrors exactly that layout with sorted member names.
    """
    from mohh.core.pof_format import pof_zip
    from mohh.experiments.final_pof import pof_layout

    entries: list[tuple[str, bytes]] = []
    for frame in sorted(frames, key=lambda item: (item.frame_id, item.budget_id)):
        for relative, content in pof_layout(frame):
            run.write_artifact("results", relative, content)
            entries.append((relative, content))
    if entries:
        run.write_artifact("results", "pofs.zip", pof_zip(entries))


def publish_final_evaluation(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    frames: Mapping[str, FinalFrameResult],
    *,
    plan: FinalEvaluationPlan | None = None,
) -> tuple[dict[str, Any], ...]:
    """Persist raw fronts once and publish one traceable artifact per frame."""
    _validate_frame_bindings(observations, frames, plan)
    if plan is not None:
        run.write_artifact(
            "raw", "final-evaluation-plan.json", json_bytes(final_plan_payload(plan))
        )
    raw_record = run.write_artifact(
        "raw",
        "final-observations.json",
        json_bytes(raw_observations_payload(observations)),
    )
    publish_final_pofs(run, frames.values())
    return tuple(
        run.write_artifact(
            "results",
            f"final-frame-{frame_id}.json",
            json_bytes(final_frame_payload(frame, raw_record["sha256"])),
        )
        for frame_id, frame in sorted(frames.items())
    )


def publish_final_evaluation_series(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    frames: Mapping[tuple[str, str], FinalFrameResult],
    *,
    plan: FinalEvaluationPlan | None = None,
    allow_missing_frames: bool = False,
) -> tuple[dict[str, Any], ...]:
    """Persist budget-specific frames while retaining one raw observation set.

    By default the supplied frames must cover every frame of every budget.
    With ``allow_missing_frames`` a plan may publish only the frames its
    declared methods can build (for example a GE-only plan publishes
    ``ge_vs_classics`` and skips the LLaMEA frames); supplied frames are
    still verified against the raw observations.
    """
    expected = evaluate_final_budget_series(
        observations, plan=plan, only_buildable=allow_missing_frames
    )
    if allow_missing_frames and not set(frames) <= set(expected):
        raise ValueError("frame series does not match raw budget cohorts")
    if not allow_missing_frames and set(frames) != set(expected):
        raise ValueError("frame series does not match raw budget cohorts")
    for key, frame in frames.items():
        if final_frame_payload(frame, "") != final_frame_payload(expected[key], ""):
            raise ValueError("frame series does not match supplied observations")

    raw_record = run.write_artifact(
        "raw",
        "final-observations.json",
        json_bytes(raw_observations_payload(observations)),
    )
    if plan is not None:
        run.write_artifact(
            "raw", "final-evaluation-plan.json", json_bytes(final_plan_payload(plan))
        )
    publish_final_pofs(run, frames.values())
    published = []
    for (budget_id, frame_id), frame in sorted(frames.items()):
        budget = artifact_component(budget_id)
        published.append(
            run.write_artifact(
                "results",
                f"budgets/{budget}/final-frame-{frame_id}-{budget}.json",
                json_bytes(final_frame_payload(frame, raw_record["sha256"])),
            )
        )
    return tuple(published)


def publish_partial_final_evaluation(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    missing_checkpoints: tuple[Mapping[str, Any], ...],
    *,
    plan: FinalEvaluationPlan,
) -> tuple[dict[str, Any], ...]:
    """Persist available raw outcomes without publishing incomplete frames."""
    if not missing_checkpoints:
        raise ValueError("partial evaluation requires missing checkpoint evidence")
    raw_record = run.write_artifact(
        "raw",
        "final-observations.json",
        json_bytes(raw_observations_payload(observations)),
    )
    plan_record = run.write_artifact(
        "raw", "final-evaluation-plan.json", json_bytes(final_plan_payload(plan))
    )
    checkpoint_record = run.write_artifact(
        "events",
        "unreached-final-checkpoints.json",
        json_bytes(
            {
                "schema": "final-checkpoint-status-1",
                "missing": list(missing_checkpoints),
            }
        ),
    )
    return raw_record, plan_record, checkpoint_record


def _validate_frame_bindings(
    observations: tuple[FinalObservation, ...],
    frames: Mapping[str, FinalFrameResult],
    plan: FinalEvaluationPlan | None = None,
) -> None:
    for frame_id, frame in frames.items():
        if frame_id not in FRAME_METHODS or frame_id != frame.frame_id:
            raise ValueError("frame mapping key does not match snapshot identity")
        expected = evaluate_final_frame(observations, frame_id, plan=plan)
        if final_frame_payload(frame, "") != final_frame_payload(expected, ""):
            raise ValueError("frame does not match the supplied raw observations")
