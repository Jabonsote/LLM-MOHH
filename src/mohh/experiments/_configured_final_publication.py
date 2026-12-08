"""Status details and publication of configured final-evaluation results."""

from typing import Any

from mohh.evaluation.final import (
    FinalObservation,
    evaluate_final_budget_series,
)
from mohh.experiments._configured_final_result import FinalExecutionResult
from mohh.experiments.final_evaluation import (
    publish_final_evaluation_series,
    publish_partial_final_evaluation,
)
from mohh.experiments.final_run_resume import FinalRunResumeState
from mohh.experiments.final_run_setup import ResolvedFinalDesign
from mohh.experiments.store import ExperimentRun


def running_details(
    design: ResolvedFinalDesign, resume_state: FinalRunResumeState | None
) -> dict[str, Any]:
    """Describe the plan and any resumed work for the running status."""
    details: dict[str, Any] = {"plan_id": design.plan.plan_id}
    if resume_state is not None:
        details.update(
            {
                "resumed_from_run_id": resume_state.source_run.run_id,
                "reused_cell_count": len(resume_state.history.completed_cell_keys),
                "retried_cell_count": len(resume_state.history.next_attempt_numbers),
            }
        )
    return details


def publish_execution_result(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    missing: tuple[dict[str, object], ...],
    design: ResolvedFinalDesign,
) -> FinalExecutionResult:
    """Publish either partial evidence or the complete scientific frames."""
    if missing:
        artifacts = publish_partial_final_evaluation(
            run, observations, missing, plan=design.plan
        )
        run.publish_status(
            "partial",
            {
                "plan_id": design.plan.plan_id,
                "observation_count": len(observations),
                "missing_checkpoint_count": len(missing),
            },
        )
        return FinalExecutionResult(run, observations, artifacts, "partial", missing)
    frames = evaluate_final_budget_series(observations, plan=design.plan)
    artifacts = publish_final_evaluation_series(
        run, observations, frames, plan=design.plan
    )
    run.publish_status(
        "completed",
        {"plan_id": design.plan.plan_id, "observation_count": len(observations)},
    )
    return FinalExecutionResult(run, observations, artifacts, "completed", ())
