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
    FinalRunConfig,
)
from mohh.experiments.final_run_config_json import thaw_json
from mohh.experiments.final_run_execution import evaluate_final_cells
from mohh.experiments.final_run_setup import (
    resolve_final_design,
)
from mohh.experiments.final_software_provenance import (
    capture_final_software_provenance,
)
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator

OperatorResolver = Callable[[str], PairOperator]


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
) -> FinalExecutionResult:
    """Execute declared cells using trusted operator and MOEA registries."""
    if not isinstance(config, FinalRunConfig):
        raise TypeError("config must be a validated FinalRunConfig")
    if not callable(operator_resolver):
        raise TypeError("operator_resolver must be callable")

    moea_registry = registry or default_moea_registry()
    design = resolve_final_design(config, moea_registry)
    candidates = tuple(
        (candidate, operator_resolver(candidate.operator_id))
        for candidate in config.candidates
    )
    if any(not callable(operator) for _, operator in candidates):
        raise TypeError("resolved candidate operators must be callable")

    provenance = thaw_json(config.provenance)
    if not isinstance(provenance, dict):
        raise TypeError("configuration provenance must be a JSON object")
    provenance["dataset_sha256"] = design.manifest["dataset_sha256"]
    provenance["software"] = capture_final_software_provenance(
        Path(__file__).resolve().parents[3]
    )
    run = ExperimentStore(output_root).create_run(
        design.configuration, provenance, min(item.seed for item in config.repetitions)
    )
    try:
        run.publish_status("running", {"plan_id": design.plan.plan_id})
        _write_inputs(run, design.manifest, design.configuration)
        cell_batch = evaluate_final_cells(
            config, design, candidates, moea_registry, run
        )
        observations = cell_batch.observations
        if cell_batch.missing_checkpoints:
            artifacts = publish_partial_final_evaluation(
                run,
                observations,
                cell_batch.missing_checkpoints,
                plan=design.plan,
            )
            run.publish_status(
                "partial",
                {
                    "plan_id": design.plan.plan_id,
                    "observation_count": len(observations),
                    "missing_checkpoint_count": len(cell_batch.missing_checkpoints),
                },
            )
            return FinalExecutionResult(
                run,
                observations,
                artifacts,
                "partial",
                cell_batch.missing_checkpoints,
            )
        frames = evaluate_final_budget_series(observations, plan=design.plan)
        artifacts = publish_final_evaluation_series(
            run, observations, frames, plan=design.plan
        )
        run.publish_status(
            "completed",
            {"plan_id": design.plan.plan_id, "observation_count": len(observations)},
        )
        return FinalExecutionResult(run, observations, artifacts, "completed", ())
    except Exception as error:
        try:
            run.publish_status(
                "failed", {"error_type": type(error).__name__, "message": str(error)}
            )
        except OSError as status_error:
            error.add_note(f"Could not persist failure status: {status_error}")
        raise


def _write_inputs(
    run: ExperimentRun, manifest: dict[str, Any], config: dict[str, Any]
) -> None:
    run.write_artifact("raw", "dataset-manifest.json", json_bytes(manifest))
    run.write_artifact("raw", "resolved-final-evaluation.json", json_bytes(config))
