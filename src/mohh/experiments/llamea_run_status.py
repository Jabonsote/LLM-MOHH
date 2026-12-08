"""Persist terminal status for a LLaMEA experiment run."""

from pathlib import Path

from mohh.experiments.llamea_persistence import persist_llm_ledger
from mohh.experiments.store import ExperimentRun
from mohh.search.llamea.errors import LLaMEAEvaluationError


def publish_interrupted(
    run: ExperimentRun,
    ledger_path_value: Path | None,
    experiment_stage: str,
    error: BaseException,
) -> None:
    persist_llm_ledger(run, ledger_path_value)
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
