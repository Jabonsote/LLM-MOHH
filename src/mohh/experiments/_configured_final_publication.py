"""Status details and publication of configured final-evaluation results."""

import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from mohh.analysis.pof.benchmark_raw import (
    evaluate_raw,
    pofs_from_final_observations,
    write_candidate_comparison_report,
)
from mohh.evaluation.final import (
    FinalObservation,
    evaluate_final_budget_series,
)
from mohh.experiments._configured_final_result import FinalExecutionResult
from mohh.experiments.final_evaluation import (
    final_plan_payload,
    json_bytes,
    publish_final_evaluation_series,
    publish_partial_final_evaluation,
    raw_observations_payload,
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


def _complete_frames(
    observations: tuple[FinalObservation, ...], design: ResolvedFinalDesign
) -> dict[tuple[str, str], Any]:
    """Evaluate every frame that the declared methods can actually build.

    A plan without LLaMEA (for example GE only) cannot build the frames that
    require it; those are skipped instead of failing the whole publication,
    so GE-only publication publishes ``ge_vs_classics`` and no LLaMEA frame.
    """
    expected = evaluate_final_budget_series(
        observations, plan=design.plan, only_buildable=True
    )
    if not expected:
        raise ValueError("no final frame can be built from the declared methods")
    return dict(expected)


def publish_execution_result(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    missing: tuple[dict[str, object], ...],
    design: ResolvedFinalDesign,
) -> FinalExecutionResult:
    """Publish either partial evidence or the complete scientific frames."""
    if os.environ.get("MOHH_FINAL_SKIP_BENCHMARK") == "1" and not missing:
        raw_record = run.write_artifact(
            "raw",
            "final-observations.json",
            json_bytes(raw_observations_payload(observations)),
        )
        plan_record = run.write_artifact(
            "raw",
            "final-evaluation-plan.json",
            json_bytes(final_plan_payload(design.plan)),
        )
        run.publish_status(
            "completed",
            {
                "plan_id": design.plan.plan_id,
                "observation_count": len(observations),
                "benchmark_pending_until_merge": True,
            },
        )
        return FinalExecutionResult(
            run, observations, (raw_record, plan_record), "completed", ()
        )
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
    frames = _complete_frames(observations, design)
    snapshot_artifacts = publish_final_evaluation_series(
        run, observations, frames, plan=design.plan, allow_missing_frames=True
    )
    if os.environ.get("MOHH_FINAL_SKIP_BENCHMARK") != "1":
        _publish_benchmark_report(
            run,
            observations,
            expected_repetitions=tuple(
                int(repetition["repetition"])
                for repetition in design.configuration["repetitions"]
            ),
        )
    run.publish_status(
        "completed",
        {"plan_id": design.plan.plan_id, "observation_count": len(observations)},
    )
    return FinalExecutionResult(
        run,
        observations,
        snapshot_artifacts,
        "completed",
        (),
    )


def _publish_benchmark_report(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    *,
    expected_repetitions: tuple[int, ...],
) -> tuple[dict[str, Any], ...]:
    """Publish the benchmark comparison while retaining legacy snapshots."""
    published: list[dict[str, Any]] = []
    comparison_sets = {
        "ge": frozenset({"ge", "cx", "pmx", "ox"}),
        "llamea": frozenset({"llamea", "cx", "pmx", "ox"}),
    }
    by_budget = _group_benchmark_observations(observations)
    for budget in sorted(by_budget):
        candidates_by_id = by_budget[budget]
        for comparison, candidates in comparison_sets.items():
            if comparison not in candidates_by_id:
                continue
            budget_observations = tuple(
                observation
                for candidate_id in candidates
                for observation in candidates_by_id.get(candidate_id, ())
            )
            pofs = pofs_from_final_observations(budget_observations)
            records, references = evaluate_raw(
                pofs, expected_repetitions=expected_repetitions
            )
            with TemporaryDirectory(prefix="mohh-benchmark-") as temporary:
                write_candidate_comparison_report(
                    records,
                    references,
                    temporary,
                    expected_repetitions=expected_repetitions,
                )
                root = Path(temporary)
                for path in sorted(root.rglob("*")):
                    if path.is_file():
                        published.append(
                            run.write_artifact(
                                "benchmark",
                                f"budgets/{budget}/{comparison}/{path.relative_to(root).as_posix()}",
                                path.read_bytes(),
                            )
                        )
    return tuple(published)


def _group_benchmark_observations(
    observations: tuple[FinalObservation, ...],
) -> dict[str, dict[str, list[FinalObservation]]]:
    """Index observations once for all budget/candidate benchmark reports."""
    grouped: dict[str, dict[str, list[FinalObservation]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for observation in observations:
        grouped[str(observation.budget_id)][str(observation.candidate_id)].append(
            observation
        )
    return grouped
