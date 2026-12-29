"""Prepare sources, provenance and run storage for a LLaMEA experiment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_context import (
    resolve_problems,
    validate_permutation_problems,
)
from mohh.experiments.llamea_provenance import (
    _effective_provenance,
    _resolved_configuration,
)
from mohh.experiments.llamea_resume import (
    load_cluster_continuation,
    load_interrupted_llamea_run,
)
from mohh.experiments.store import ExperimentRun, ExperimentStore
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.problems.contracts import Problem
from mohh.problems.registry import ProblemRegistry
from mohh.search.llamea.state import LLaMEASearchState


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
    resume_state: LLaMEASearchState[PermutationSourceArtifact] | None = None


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
    source_run, resume_state = _validated_resume_source(
        resume_from,
        resolved_configuration,
        effective_provenance,
        output_root,
    )
    in_place = os.environ.get("RESUME_IN_PLACE") == "1"
    if in_place and source_run is not None:
        experiment_root = source_run.directory.parent.parent.resolve()
        if output_root.resolve() != experiment_root:
            raise ValueError(
                "in-place LLaMEA resume must target the source experiment folder"
            )
        run = source_run
        source_run = None
    else:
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
        resume_state,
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


def _validated_resume_source(
    resume_from: Path | None,
    configuration: dict[str, Any],
    provenance: dict[str, Any],
    output_root: Path,
) -> tuple[
    ExperimentRun | None,
    LLaMEASearchState[PermutationSourceArtifact] | None,
]:
    if resume_from is None:
        return None, None
    from mohh.core.identity import config_id

    expected = config_id({"configuration": configuration, "provenance": provenance})
    loader = (
        load_interrupted_llamea_run
        if resume_from.parent.parent.name == expected
        else load_cluster_continuation
    )
    source, state = loader(resume_from, configuration, provenance)
    if output_root.resolve().is_relative_to(source.directory):
        raise ValueError("LLaMEA resume output cannot be inside the source run")
    return source, state
