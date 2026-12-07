"""Load and validate a partial final-evaluation run for recovery."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments.final_plan_reader import read_final_evaluation_plan
from mohh.experiments.final_run_config import FinalRunConfig, parse_final_run_config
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
    source_run = _load_experiment_run(source_directory)
    artifact_records = source_run.verify()
    status = _read_partial_status(source_run)
    if any(record["category"] == "results" for record in artifact_records):
        raise ValueError("partial run cannot contain published final results")
    persisted = _read_json_object(
        source_run.directory / "raw" / "resolved-final-evaluation.json"
    )
    experiment_configuration = _read_json_object(
        source_run.directory.parent.parent / "configuration.json"
    )
    if persisted != experiment_configuration:
        raise ValueError("partial run configuration artifacts disagree")

    config = _config_from_resolved(persisted)
    design = resolve_final_design(config, registry)
    if design.configuration != persisted:
        raise ValueError("partial run configuration cannot be reproduced")
    plan = read_final_evaluation_plan(
        source_run.directory / "raw" / "final-evaluation-plan.json"
    )
    if plan.plan_id != design.plan.plan_id:
        raise ValueError("partial run evaluation plan cannot be reproduced")
    if status["details"].get("plan_id") != design.plan.plan_id:
        raise ValueError("partial run status does not match its evaluation plan")

    history = load_final_attempt_history(source_run, artifact_records, config, design)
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


def _load_experiment_run(directory: Path) -> ExperimentRun:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("resume source must be a partial final-evaluation run")
    resolved = directory.resolve()
    if resolved.parent.name != "runs" or not resolved.parent.parent.name:
        raise ValueError("resume source is not inside an experiment run store")
    return ExperimentRun(resolved.parent.parent.name, resolved.name, resolved)


def _read_partial_status(run: ExperimentRun) -> dict[str, Any]:
    paths = sorted(run.directory.glob("status-*.json"))
    if len(paths) != 3:
        raise ValueError("resume source is missing its partial status history")
    statuses = []
    for sequence, path in enumerate(paths):
        if path.is_symlink() or path.name != f"status-{sequence:04}.json":
            raise ValueError("partial run status history is invalid")
        payload = _read_json_object(path)
        if (
            payload.get("schema") != "experiment-status-1"
            or payload.get("experiment_id") != run.experiment_id
            or payload.get("run_id") != run.run_id
            or type(payload.get("sequence")) is not int
            or payload.get("sequence") != sequence
            or not isinstance(payload.get("status"), str)
            or not isinstance(payload.get("details"), dict)
        ):
            raise ValueError("partial run status record is invalid")
        statuses.append(payload)
    if [item["status"] for item in statuses] != ["created", "running", "partial"]:
        raise ValueError("only a partial final-evaluation run can be resumed")
    return statuses[-1]


def _config_from_resolved(value: dict[str, Any]) -> FinalRunConfig:
    expected = {
        "schema_version",
        "dataset_root",
        "manifest_path",
        "manifest_path_base",
        "dataset_split",
        "instance_ids",
        "candidates",
        "evaluators",
        "repetitions",
        "budgets",
        "sampling_configuration_id",
        "paired_initial_population",
        "provenance",
    }
    if (
        set(value) != expected
        or value.get("schema_version") != "final-evaluation-run-1"
        or value.get("manifest_path_base") != "dataset_root"
        or not isinstance(value.get("evaluators"), list)
    ):
        raise ValueError("partial run resolved configuration schema is invalid")
    evaluators = []
    for item in value["evaluators"]:
        if not isinstance(item, dict) or set(item) != {
            "evaluator_moea_id",
            "evaluation_configuration_id",
            "resolved_settings",
        }:
            raise ValueError("partial run evaluator configuration is invalid")
        identifier = item["evaluator_moea_id"]
        settings = item["resolved_settings"]
        if (
            not isinstance(identifier, str)
            or not isinstance(settings, dict)
            or set(settings)
            != {
                "evaluator_moea_id",
                "parameters",
                "mutation_id",
                "mutation_probability",
                "crossover_probability",
            }
            or settings.get("evaluator_moea_id") != identifier
            or not isinstance(settings.get("parameters"), dict)
        ):
            raise ValueError("partial run resolved evaluator settings are invalid")
        planned = PlannedEvaluator(identifier, settings)
        if planned.evaluation_configuration_id != item["evaluation_configuration_id"]:
            raise ValueError("partial run evaluator identity does not match settings")
        evaluators.append(
            {
                "evaluator_moea_id": identifier,
                "parameters": settings["parameters"],
                "mutation_id": settings["mutation_id"],
                "mutation_probability": settings["mutation_probability"],
                "crossover_probability": settings["crossover_probability"],
            }
        )
    declared = {
        key: value[key]
        for key in expected
        if key not in {"schema_version", "manifest_path_base", "evaluators"}
    }
    declared["evaluators"] = evaluators
    return parse_final_run_config(declared)


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read partial-run artifact {path.name}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"partial-run artifact {path.name} must be a JSON object")
    return payload
