"""Public CLI actions for configured LLaMEA experiments."""

from __future__ import annotations

import argparse
import json
import signal
import shutil
from pathlib import Path
from typing import Any

from mohh.configuration.llamea import (
    LLaMEAExperimentConfig,
    load_llamea_experiment_config,
)
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox_backends import sandbox_from_environment


def run_llamea_command(args: argparse.Namespace) -> None:
    """Validate a configuration or delegate its execution to the use case."""
    signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    configuration_path = args.configuration
    if args.llamea_action == "resume":
        configuration_path = _materialize_resume_configuration(
            args.configuration, args.run_dir
        )
    config, configuration_directory = load_llamea_experiment_config(configuration_path)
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
    historical_ranking = getattr(result, "historical_selection_ranking", None)
    historical_candidates = getattr(result, "historical_selection_candidates", ())
    if historical_ranking is not None:
        ordered = sorted(
            historical_ranking.candidate_ids,
            key=lambda item: (
                historical_ranking.ranks[item],
                item,
            ),
        )
        summary["historical_best_id"] = ordered[0]
        summary["historical_best_artifact_sha256"] = next(
            artifact.artifact_sha256
            for candidate_id, artifact in historical_candidates
            if candidate_id == ordered[0]
        )
    if args.llamea_action == "resume":
        summary["resumed_from"] = str(args.run_dir)
    print(json.dumps(summary, sort_keys=True))


def _materialize_resume_configuration(path: Path, run_dir: Path) -> Path:
    """Recover source files from a persisted run when its config is detached."""
    value = json.loads(path.read_text(encoding="utf-8"))
    source_entries = [("initial_source", value.get("initial_source_sha256"))]
    source_entries += [
        (f"strong_prior_{index}", digest)
        for index, digest in enumerate(value.get("strong_prior_source_sha256", ()))
    ]
    source_root = path.parent
    if (
        (source_root / value.get("initial_source", "")).is_file()
        and all(
            (source_root / relative).is_file()
            for relative in value.get("strong_priors", ())
        )
    ):
        return path
    artifact_root = run_dir / "operators" / "generation-0000"
    materialized = run_dir.parent.parent / "resume-sources"
    sources = materialized / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    for index, relative in enumerate(
        [value["initial_source"], *value.get("strong_priors", ())]
    ):
        digest = source_entries[index][1]
        if not isinstance(digest, str):
            raise ValueError("resume configuration lacks source artifact hashes")
        source = artifact_root / f"{digest}.py"
        target = sources / Path(relative).name
        if not source.is_file():
            raise ValueError(f"resume source artifact is missing: {source}")
        shutil.copyfile(source, target)
    target_config = materialized / "configuration.json"
    shutil.copyfile(path, target_config)
    return target_config


def _interrupt_on_sigterm(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt("LLaMEA search received SIGTERM")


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
