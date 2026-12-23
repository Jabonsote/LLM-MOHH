"""Load and validate a partial final-evaluation run for recovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.experiments._final_resume_config import config_from_resolved
from mohh.experiments._final_resume_status import (
    load_experiment_run,
    read_json_object,
    read_partial_status,
)
from mohh.experiments.final_plan_reader import read_final_evaluation_plan
from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_resume_attempts import (
    FinalAttemptHistory,
    load_final_attempt_history,
)
from mohh.experiments.final_run_setup import (
    ResolvedFinalDesign,
    resolve_final_design,
)
from mohh.experiments.store import ExperimentRun
from mohh.moea.registry import MoeaRegistry


@dataclass(frozen=True)
class FinalRunResumeState:
    """Verified immutable source state used to construct a resumed run."""

    source_run: ExperimentRun
    config: FinalRunConfig
    design: ResolvedFinalDesign
    history: FinalAttemptHistory
    source_status: dict[str, Any]


def load_partial_final_run(
    source_directory: Path, registry: MoeaRegistry | None = None
) -> FinalRunResumeState:
    """Validate a partial run and reconstruct its declared execution design."""
    source_run = load_experiment_run(source_directory)
    artifact_records = source_run.verify()
    status = read_partial_status(source_run)
    if any(record["category"] == "results" for record in artifact_records):
        raise ValueError("partial run cannot contain published final results")
    persisted = read_json_object(
        source_run.directory / "raw" / "resolved-final-evaluation.json"
    )
    experiment_configuration = read_json_object(
        source_run.directory.parent.parent / "configuration.json"
    )
    if persisted != experiment_configuration:
        raise ValueError("partial run configuration artifacts disagree")

    config = config_from_resolved(persisted)
    design = resolve_final_design(config, registry)
    if design.configuration != persisted:
        raise ValueError("partial run configuration cannot be reproduced")
    plan = read_final_evaluation_plan(
        source_run.directory / "raw" / "final-evaluation-plan.json"
    )
    _validate_reproduced_plan(design, plan.plan_id, status["details"].get("plan_id"))

    history = load_final_attempt_history(source_run, artifact_records, config, design)
    if status["status"] == "partial":
        missing_count = status["details"].get("missing_checkpoint_count")
        observation_count = status["details"].get("observation_count")
        if (
            type(missing_count) is not int
            or missing_count != history.missing_checkpoint_count
            or type(observation_count) is not int
            or observation_count != history.observation_count
        ):
            raise ValueError("partial run status counts do not match persisted evidence")
    return FinalRunResumeState(source_run, config, design, history, status)


def _validate_reproduced_plan(
    design: ResolvedFinalDesign, plan_id: object, status_plan_id: object
) -> None:
    if plan_id != design.plan.plan_id:
        raise ValueError("partial run evaluation plan cannot be reproduced")
    if status_plan_id != design.plan.plan_id:
        raise ValueError("partial run status does not match its evaluation plan")
