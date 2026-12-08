"""Public CLI actions for configured LLaMEA experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mohh.configuration_llamea import (
    LLaMEAExperimentConfig,
    load_llamea_experiment_config,
)
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox_backends import sandbox_from_environment


def run_llamea_command(args: argparse.Namespace) -> None:
    """Validate a configuration or delegate its execution to the use case."""
    config, configuration_directory = load_llamea_experiment_config(args.configuration)
    artifact = _load_initial_artifact(config, configuration_directory)
    if args.llamea_action == "validate":
        print(json.dumps(_validation_summary(config, artifact), sort_keys=True))
        return

    from mohh.experiments.llamea import run_llamea_experiment

    result = run_llamea_experiment(
        config,
        configuration_directory=configuration_directory,
        output_root=args.output_dir,
        sandbox=sandbox_from_environment(),
        resume_from=args.run_dir if args.llamea_action == "resume" else None,
    )
    summary = {
        "status": "completed",
        "iterations": result.iterations,
        "incumbent_sha256": result.incumbent.artifact_sha256,
        "output_dir": str(args.output_dir),
    }
    if args.llamea_action == "resume":
        summary["resumed_from"] = str(args.run_dir)
    print(json.dumps(summary, sort_keys=True))


def _load_initial_artifact(
    config: LLaMEAExperimentConfig, configuration_directory: Path
) -> PermutationSourceArtifact:
    source = config.read_initial_source(configuration_directory).decode("utf-8")
    return PermutationSourceArtifact.create(source)


def _validation_summary(
    config: LLaMEAExperimentConfig, artifact: PermutationSourceArtifact
) -> dict[str, Any]:
    return {
        "status": "configuration_valid",
        "schema_version": "llamea-experiment-1",
        "dataset_split": config.dataset_split,
        "instances": len(config.instances),
        "moea": config.moea.name,
        "provider": config.generation.provider,
        "model": config.generation.model,
        "iterations": config.search.iterations,
        "initial_operator_sha256": artifact.source_sha256,
    }
