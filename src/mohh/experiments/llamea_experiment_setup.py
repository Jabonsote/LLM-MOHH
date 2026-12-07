"""Prepare sources, provenance and run storage for a LLaMEA experiment."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.configuration_llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_context import (
    instance_identities,
    resolve_problems,
    validate_permutation_problems,
)
from mohh.experiments.llamea_resume import load_interrupted_prior_screening
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.problems.contracts import Problem
from mohh.problems.registry import ProblemRegistry


@dataclass(frozen=True)
class LLaMEARunSetup:
    """Resolved sources, problems, provenance and the new experiment run."""

    initial_source: PermutationSourceArtifact
    prior_sources: tuple[PermutationSourceArtifact, ...]
    problems: dict[str, Problem]
    resolved_configuration: dict[str, Any]
    effective_provenance: dict[str, Any]
    source_run: ExperimentRun | None
    run: ExperimentRun


def prepare_llamea_run(
    config: LLaMEAExperimentConfig,
    *,
    configuration_directory: Path,
    output_root: Path,
    problem_registry: ProblemRegistry | None,
    provenance: Mapping[str, Any] | None,
    resume_from: Path | None,
) -> LLaMEARunSetup:
    """Validate inputs, resolve identities and create the output run."""
    if config.dataset_split not in {"train", "synthetic"}:
        raise ValueError("LLaMEA generation only accepts train or synthetic data")
    initial_source, prior_sources = _read_sources(config, configuration_directory)
    problems = resolve_problems(config, problem_registry)
    validate_permutation_problems(problems)
    resolved_configuration = _resolved_configuration(
        config, initial_source, prior_sources
    )
    effective_provenance = _effective_provenance(
        config,
        problems,
        initial_source,
        prior_sources,
        resolved_configuration,
        provenance,
    )
    source_run = _validated_resume_source(
        resume_from,
        resolved_configuration,
        effective_provenance,
        output_root,
    )
    run = ExperimentStore(output_root).create_run(
        resolved_configuration, effective_provenance, config.seed
    )
    return LLaMEARunSetup(
        initial_source,
        prior_sources,
        problems,
        resolved_configuration,
        effective_provenance,
        source_run,
        run,
    )


def ledger_path(configured_path: str | None, run_directory: Path) -> Path:
    """Resolve the durable LLM ledger inside the run directory."""
    if configured_path is None:
        return run_directory / "llm" / "events.jsonl"
    path = Path(configured_path)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {".", ".."}:
        raise ValueError("LLM ledger path must be a filename stored in this run")
    if not path.name.strip():
        raise ValueError("LLM ledger path must be a filename stored in this run")
    return run_directory / "llm" / path.name


def _read_sources(
    config: LLaMEAExperimentConfig, configuration_directory: Path
) -> tuple[PermutationSourceArtifact, tuple[PermutationSourceArtifact, ...]]:
    initial_source = PermutationSourceArtifact.create(
        config.read_initial_source(configuration_directory).decode("utf-8")
    )
    prior_sources = tuple(
        PermutationSourceArtifact.create(source.decode("utf-8"))
        for source in config.read_strong_prior_sources(configuration_directory)
    )
    source_hashes = (initial_source.artifact_sha256,) + tuple(
        source.artifact_sha256 for source in prior_sources
    )
    if len(set(source_hashes)) != len(source_hashes):
        raise ValueError("initial and strong prior sources must have unique content")
    return initial_source, prior_sources


def _resolved_configuration(
    config: LLaMEAExperimentConfig,
    initial_source: PermutationSourceArtifact,
    prior_sources: tuple[PermutationSourceArtifact, ...],
) -> dict[str, Any]:
    resolved = config.to_mapping()
    resolved["initial_source_sha256"] = initial_source.source_sha256
    resolved["strong_prior_source_sha256"] = [
        source.source_sha256 for source in prior_sources
    ]
    resolved["llm_ledger_policy"] = (
        "run-local" if config.generation.ledger_path is None else "configured-path"
    )
    return resolved


def _effective_provenance(
    config: LLaMEAExperimentConfig,
    problems: Mapping[str, Problem],
    initial_source: PermutationSourceArtifact,
    prior_sources: tuple[PermutationSourceArtifact, ...],
    resolved_configuration: Mapping[str, Any],
    provenance: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        **dict(provenance or {}),
        "framework": "LLM-MOHH",
        "python": platform.python_version(),
        "initial_source_sha256": initial_source.source_sha256,
        "strong_prior_source_sha256": [
            source.source_sha256 for source in prior_sources
        ],
        "llm_ledger_policy": resolved_configuration["llm_ledger_policy"],
        "instances": instance_identities(config, problems),
    }


def _validated_resume_source(
    resume_from: Path | None,
    configuration: dict[str, Any],
    provenance: dict[str, Any],
    output_root: Path,
) -> ExperimentRun | None:
    if resume_from is None:
        return None
    source = load_interrupted_prior_screening(resume_from, configuration, provenance)
    if output_root.resolve().is_relative_to(source.directory):
        raise ValueError("LLaMEA resume output cannot be inside the source run")
    return source
