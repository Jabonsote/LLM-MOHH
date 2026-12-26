"""Persist terminal status for a LLaMEA experiment run."""

from pathlib import Path

from mohh.core.storage import replace_text
from mohh.experiments.llamea_persistence import (
    mirror_progress_views,
    persist_llm_ledger,
)
from mohh.experiments.store import ExperimentRun
from mohh.search.llamea.errors import LLaMEAEvaluationError


def publish_interrupted(
    run: ExperimentRun,
    ledger_path_value: Path | None,
    experiment_stage: str,
    error: BaseException,
) -> None:
    persist_llm_ledger(run, ledger_path_value)
    _mark_progress_terminal(run, "interrupted", error, experiment_stage)
    run.publish_status(
        "interrupted",
        {
            "error_type": type(error).__name__,
            "experiment_stage": experiment_stage,
        },
    )


def publish_failed(
    run: ExperimentRun,
    ledger_path_value: Path | None,
    experiment_stage: str,
    error: Exception,
) -> None:
    persist_llm_ledger(run, ledger_path_value)
    _mark_progress_terminal(run, "failed", error, experiment_stage)
    details: dict[str, object] = {
        "error_type": type(error).__name__,
        "experiment_stage": experiment_stage,
    }
    if isinstance(error, LLaMEAEvaluationError):
        details = {
            "candidate_ids": list(error.candidate_ids),
            "error_type": error.cause_type,
            "failure_stage": "evaluation",
            "experiment_stage": experiment_stage,
        }
    run.publish_status("failed", details)


def _mark_progress_terminal(
    run: ExperimentRun,
    status: str,
    error: BaseException,
    experiment_stage: str,
) -> None:
    """Keep human progress views consistent with the durable terminal status."""
    status_path = run.directory / "progress.status.txt"
    if status_path.is_file():
        fields = status_path.read_text(encoding="utf-8").strip().split()
        for index, field in enumerate(fields):
            if field.startswith("phase="):
                fields[index] = f"phase={status}"
                break
        fields.extend(
            (
                f"terminal_status={status}",
                f"terminal_error={type(error).__name__}",
                f"terminal_stage={experiment_stage}",
            )
        )
        replace_text(status_path, " ".join(fields) + "\n")

    view_path = run.directory / "progress.view.txt"
    if view_path.is_file():
        text = view_path.read_text(encoding="utf-8")
        text = text.replace(
            "phase        : RUNNING", f"phase        : {status.upper()}"
        )
        replace_text(view_path, text)
    mirror_progress_views(run)
