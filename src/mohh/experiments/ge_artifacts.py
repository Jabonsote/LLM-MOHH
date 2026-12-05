"""Versioned publication of GE checkpoints and final results."""

import hashlib
import json
from pathlib import Path
from typing import Any

from mohh.configuration_ge import GEExperimentConfig
from mohh.experiments.ge import GESearchExperimentResult
from mohh.experiments.ge_verification import artifact_hash
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    checkpoint_state,
    save_checkpoint,
)
from mohh.provenance import package_provenance
from mohh.search.ge.core import Individual
from mohh.search.ge.models import GEGenerationSnapshot
from mohh.storage import write_new_bytes, write_new_text


def prepare_run(
    output: Path, config: GEExperimentConfig, source: bytes
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Write effective config and provenance before the search starts."""
    grammar_hash = hashlib.sha256(source).hexdigest()
    resolved = config.resolved(grammar_hash)
    (output / "checkpoints").mkdir()
    write_new_bytes(output / "grammar.bnf", source)
    provenance = package_provenance(
        Path(__file__).resolve().parents[1],
        resources={"grammar.bnf": output / "grammar.bnf"},
    )
    experiment_id = config.experiment_id(grammar_hash, provenance)
    write_new_text(
        output / "config.resolved.json", json.dumps(resolved, indent=2) + "\n"
    )
    write_new_text(output / "provenance.json", json.dumps(provenance, indent=2) + "\n")
    return resolved, provenance, experiment_id


def publish_checkpoint(
    directory: Path, identity: CheckpointIdentity, snapshot: GEGenerationSnapshot
) -> tuple[int, str]:
    path = directory / "checkpoints" / f"generation-{snapshot.generation:04}.json"
    digest = save_checkpoint(path, identity=identity, state=checkpoint_state(snapshot))
    return snapshot.generation, digest


def publish_run(directory: Path, payload: dict[str, Any]) -> Path:
    document = {**payload, "schema": "ge-run-2"}
    document["content_sha256"] = artifact_hash(document)
    path = directory / "run.json"
    write_new_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")
    return path


def publish_failure_status(directory: Path, stage: str, error: Exception) -> Path:
    """Record a failed attempt without presenting it as a completed run."""
    status = {
        "schema": "ge-run-status-1",
        "status": "failed",
        "stage": stage,
        "error": {"type": type(error).__name__, "message": str(error)},
        "verifiable": False,
    }
    path = directory / "status.json"
    write_new_text(path, json.dumps(status, indent=2) + "\n")
    return path


def record_failure(directory: Path, stage: str, error: Exception) -> None:
    """Persist failure details while preserving the original execution error."""
    try:
        publish_failure_status(directory, stage, error)
    except OSError as status_error:
        error.add_note(f"Could not persist failure status: {status_error}")


def result_payload(
    experiment_id: str,
    config: dict[str, Any],
    provenance: dict[str, Any],
    experiment: GESearchExperimentResult,
    checkpoint: tuple[int, str],
) -> dict[str, Any]:
    """Serialize the population and ranking cohort without losing their distinction."""
    search = experiment.search
    ranking = experiment.selection_ranking
    search_config = config["search"]
    elite_size = search_config["population_size"] - search_config["offspring_size"]
    best, middle, worst = search.elite_representatives(elite_size)
    return {
        "experiment_id": experiment_id,
        "configuration": config,
        "provenance": provenance,
        "grammar_sha256": config["grammar_sha256"],
        "checkpoint": {
            "path": f"checkpoints/generation-{checkpoint[0]:04}.json",
            "generation": checkpoint[0],
            "sha256": checkpoint[1],
        },
        "result": {
            "generations": search.generations,
            "objective_evaluations": search.objective_evaluations,
            "ranking_snapshot_id": ranking.snapshot_id,
            "candidate_ids": list(ranking.candidate_ids),
            "ranks": dict(ranking.ranks),
            "fitness": dict(ranking.fitness),
            "population": [_individual_payload(item) for item in search.population],
            "representatives": {
                "elite_size": elite_size,
                "best": best.candidate_id,
                "middle": middle.candidate_id,
                "worst": worst.candidate_id,
            },
        },
    }


def _individual_payload(individual: Individual) -> dict[str, Any]:
    return {
        "candidate_id": individual.candidate_id,
        "genome": list(individual.genome),
        "phenotype": individual.mapping.phenotype,
        "fitness": individual.fitness,
    }
