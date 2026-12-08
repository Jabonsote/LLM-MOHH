"""Resume evidence handling for configured final evaluations."""

from pathlib import Path

from mohh.experiments.final_artifact_payloads import json_bytes
from mohh.experiments.final_run_resume import FinalRunResumeState
from mohh.experiments.store import ExperimentRun


def validate_resume_output_root(
    state: FinalRunResumeState, output_root: Path
) -> None:
    """Reject a resume target placed inside the source experiment."""
    source_directory = state.source_run.directory.resolve()
    source_experiment = state.source_run.directory.parent.parent.resolve()
    resolved_output_root = output_root.resolve()
    if (
        resolved_output_root == source_directory
        or source_directory in resolved_output_root.parents
        or resolved_output_root == source_experiment
        or source_experiment in resolved_output_root.parents
    ):
        raise ValueError("resume output root cannot be inside the source experiment")


def copy_resume_evidence(run: ExperimentRun, state: FinalRunResumeState) -> None:
    """Attach prior execution artifacts and a resume lineage record."""
    for name, content in state.history.execution_artifacts:
        run.write_artifact("events", name, content)
    run.write_artifact(
        "events",
        "resume-lineage.json",
        json_bytes(
            {
                "schema": "final-run-resume-lineage-1",
                "source_experiment_id": state.source_run.experiment_id,
                "source_run_id": state.source_run.run_id,
                "source_status_sequence": state.source_status["sequence"],
                "reused_cell_count": len(state.history.completed_cell_keys),
                "retried_cell_count": len(state.history.next_attempt_numbers),
                "next_attempts": [
                    {"cell_key": list(cell_key), "attempt_number": attempt}
                    for cell_key, attempt in sorted(
                        state.history.next_attempt_numbers.items()
                    )
                ],
            }
        ),
    )
