"""Resolved configuration and provenance for a LLaMEA experiment run."""

import platform
from collections.abc import Mapping
from typing import Any

from mohh.configuration_llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_context import instance_identities
from mohh.infrastructure.permutation_source_artifact import PermutationSourceArtifact
from mohh.problems.contracts import Problem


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
