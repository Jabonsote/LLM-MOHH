"""Run creation and operator resolution for configured final evaluations."""

from pathlib import Path
from typing import Callable

from mohh.experiments.final_artifact_payloads import json_bytes
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunConfig
from mohh.experiments.final_run_config_json import thaw_json
from mohh.experiments.final_run_resume import FinalRunResumeState
from mohh.experiments.final_run_setup import ResolvedFinalDesign, resolve_final_design
from mohh.experiments.final_software_provenance import (
    capture_final_software_provenance,
)
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator

OperatorResolver = Callable[[FinalRunCandidate], PairOperator]


def resolve_execution(
    config: FinalRunConfig,
    operator_resolver: OperatorResolver,
    registry: MoeaRegistry,
    resume_state: FinalRunResumeState | None,
) -> tuple[ResolvedFinalDesign, tuple[tuple[FinalRunCandidate, PairOperator], ...]]:
    """Resolve the design and validated candidate operators for a run."""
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


def operator_spec(resolver: OperatorResolver, candidate: FinalRunCandidate) -> object:
    """Return an optional inert worker spec exposed by production resolvers."""
    value = getattr(resolver, "spec", None)
    return value(candidate) if callable(value) else None


def create_run(
    config: FinalRunConfig, design: ResolvedFinalDesign, output_root: Path
) -> ExperimentRun:
    """Create the experiment run with resolved dataset and software provenance."""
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


def write_inputs(
    run: ExperimentRun, manifest: dict[str, object], config: dict[str, object]
) -> None:
    """Persist the dataset manifest and resolved configuration as raw inputs."""
    run.write_artifact("raw", "dataset-manifest.json", json_bytes(manifest))
    run.write_artifact("raw", "resolved-final-evaluation.json", json_bytes(config))
