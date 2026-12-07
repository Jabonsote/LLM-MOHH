"""Run a declared final-evaluation design and publish scientific evidence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from mohh.evaluation.final import FinalObservation, evaluate_final_budget_series
from mohh.experiments.final_artifact_payloads import json_bytes
from mohh.experiments.final_evaluation import (
    publish_final_evaluation_series,
    publish_partial_final_evaluation,
)
from mohh.experiments.final_run_config import (
    FinalRunCandidate,
    FinalRunConfig,
)
from mohh.experiments.final_run_config_json import thaw_json
from mohh.experiments.final_run_execution import evaluate_final_cells
from mohh.experiments.final_run_resume import FinalRunResumeState
from mohh.experiments.final_run_setup import ResolvedFinalDesign, resolve_final_design
from mohh.experiments.final_software_provenance import (
    capture_final_software_provenance,
)
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator

OperatorResolver = Callable[[FinalRunCandidate], PairOperator]


@dataclass(frozen=True)
class FinalExecutionResult:
    """Published run and its in-memory evidence for downstream use."""

    run: ExperimentRun
    observations: tuple[FinalObservation, ...]
    frame_artifacts: tuple[dict[str, Any], ...]
    status: str
    missing_checkpoints: tuple[dict[str, object], ...]


def run_configured_final_evaluation(
    config: FinalRunConfig,
    output_root: Path,
    *,
    operator_resolver: OperatorResolver,
    registry: MoeaRegistry | None = None,
    resume_state: FinalRunResumeState | None = None,
) -> FinalExecutionResult:
    """Execute declared cells using trusted operator and MOEA registries."""
    if not isinstance(config, FinalRunConfig):
        raise TypeError("config must be a validated FinalRunConfig")
    if not callable(operator_resolver):
        raise TypeError("operator_resolver must be callable")
    if resume_state is not None and config != resume_state.config:
        raise ValueError("resume configuration does not match the source run")
    if resume_state is not None:
        _validate_resume_output_root(resume_state, output_root)
    moea_registry = registry or default_moea_registry()
    design, candidates = _resolve_execution(
        config, operator_resolver, moea_registry, resume_state
    )
    run = _create_run(config, design, output_root)
    try:
        return _execute_final_cells(
            run, config, design, candidates, moea_registry, resume_state
        )
    except Exception as error:
        try:
            run.publish_status(
                "failed", {"error_type": type(error).__name__, "message": str(error)}
            )
        except OSError as status_error:
            error.add_note(f"Could not persist failure status: {status_error}")
        raise


def _resolve_execution(
    config: FinalRunConfig,
    operator_resolver: OperatorResolver,
    registry: MoeaRegistry,
    resume_state: FinalRunResumeState | None,
) -> tuple[ResolvedFinalDesign, tuple[tuple[FinalRunCandidate, PairOperator], ...]]:
    design = (
        resume_state.design
        if resume_state is not None
        else resolve_final_design(config, registry)
    )
    candidates = tuple(
        (candidate, operator_resolver(candidate)) for candidate in config.candidates
    )
    if any(not callable(operator) for _, operator in candidates):
        raise TypeError("resolved candidate operators must be callable")
    return design, candidates


def _create_run(
    config: FinalRunConfig, design: ResolvedFinalDesign, output_root: Path
) -> ExperimentRun:
    provenance = thaw_json(config.provenance)
    if not isinstance(provenance, dict):
        raise TypeError("configuration provenance must be a JSON object")
    provenance["dataset_sha256"] = design.manifest["dataset_sha256"]
    provenance["software"] = capture_final_software_provenance(
        Path(__file__).resolve().parents[3]
    )
    return ExperimentStore(output_root).create_run(
        design.configuration, provenance, min(item.seed for item in config.repetitions)
    )


def _execute_final_cells(
    run: ExperimentRun,
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    resume_state: FinalRunResumeState | None,
) -> FinalExecutionResult:
    run.publish_status("running", _running_details(design, resume_state))
    _write_inputs(run, design.manifest, design.configuration)
    if resume_state is not None:
        _copy_resume_evidence(run, resume_state)
    history = resume_state.history if resume_state is not None else None
    batch = evaluate_final_cells(
        config,
        design,
        candidates,
        registry,
        run,
        completed_cell_keys=(
            history.completed_cell_keys if history is not None else frozenset()
        ),
        completed_observations=(
            history.completed_observations if history is not None else ()
        ),
        next_attempt_numbers=(
            history.next_attempt_numbers if history is not None else None
        ),
    )
    return _publish_execution_result(
        run, batch.observations, batch.missing_checkpoints, design
    )


def _running_details(
    design: ResolvedFinalDesign, resume_state: FinalRunResumeState | None
) -> dict[str, Any]:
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


def _publish_execution_result(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    missing: tuple[dict[str, object], ...],
    design: ResolvedFinalDesign,
) -> FinalExecutionResult:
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


def _validate_resume_output_root(state: FinalRunResumeState, output_root: Path) -> None:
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


def _copy_resume_evidence(run: ExperimentRun, state: FinalRunResumeState) -> None:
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


def _write_inputs(
    run: ExperimentRun, manifest: dict[str, Any], config: dict[str, Any]
) -> None:
    run.write_artifact("raw", "dataset-manifest.json", json_bytes(manifest))
    run.write_artifact("raw", "resolved-final-evaluation.json", json_bytes(config))
