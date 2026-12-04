"""Safe JSON checkpoints for the current GE state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

from mohh.grammar.mapper import MappingResult
from mohh.infrastructure.checkpoints.codec import (
    digest,
    encode,
    json_value,
    read_object,
)
from mohh.infrastructure.checkpoints.models import CheckpointIdentity, CheckpointState
from mohh.search.ge.core import Individual

_SCHEMA = "ge-checkpoint-1"
_REQUIRED_STATE = {
    "generation",
    "population",
    "rng_state",
    "completed_tasks",
    "pending_tasks",
}


def save_checkpoint(
    path: Path, *, identity: CheckpointIdentity, state: CheckpointState
) -> str:
    """Publish a checkpoint exactly once and return its content digest."""
    payload = _payload(identity, state)
    encoded = encode(payload)
    checkpoint = digest(encoded)
    document = {**payload, "checkpoint_sha256": checkpoint}
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(encode(document))
    except FileExistsError:
        raise
    except OSError as error:
        raise ValueError(f"cannot publish checkpoint: {path}") from error
    return checkpoint


def load_checkpoint(
    path: Path, *, expected_identity: CheckpointIdentity
) -> tuple[CheckpointIdentity, CheckpointState]:
    """Load and validate a checkpoint without executing serialized code."""
    raw = read_object(path)
    recorded = raw.pop("checkpoint_sha256", None)
    if not isinstance(recorded, str):
        raise ValueError("checkpoint hash is missing")
    if digest(encode(raw)) != recorded:
        raise ValueError("checkpoint hash does not match content")
    if raw.get("schema") != _SCHEMA:
        raise ValueError("unsupported checkpoint schema")
    identity = _read_identity(raw.get("identity"))
    if identity != expected_identity:
        raise ValueError("checkpoint identity does not match the requested experiment")
    return identity, _read_state(raw.get("state"))


def _payload(identity: CheckpointIdentity, state: CheckpointState) -> dict[str, Any]:
    if state.generation < 0:
        raise ValueError("checkpoint generation must be non-negative")
    return {
        "schema": _SCHEMA,
        "identity": {
            "experiment_id": identity.experiment_id,
            "protocol_version": identity.protocol_version,
        },
        "state": {
            "generation": state.generation,
            "population": [_individual(item) for item in state.population],
            "rng_state": json_value(state.rng_state),
            "completed_tasks": list(state.completed_tasks),
            "pending_tasks": list(state.pending_tasks),
        },
    }


def _individual(individual: Individual) -> dict[str, Any]:
    mapping = individual.mapping
    return {
        "genome": list(individual.genome),
        "mapping": {
            "phenotype": (
                list(mapping.phenotype) if mapping.phenotype is not None else None
            ),
            "genome": list(mapping.genome),
            "used_codons": mapping.used_codons,
            "codon_cursor": mapping.codon_cursor,
            "unique_codon_positions_used": list(mapping.unique_codon_positions_used),
            "expansions": mapping.expansions,
            "nodes": mapping.nodes,
            "wraps": mapping.wraps,
            "depth": mapping.depth,
            "invalid": mapping.invalid,
            "failure_reason": mapping.failure_reason,
        },
        "fitness": individual.fitness,
    }


def _read_identity(value: Any) -> CheckpointIdentity:
    if not isinstance(value, dict) or set(value) != {
        "experiment_id",
        "protocol_version",
    }:
        raise ValueError("checkpoint identity is invalid")
    if not all(isinstance(value[key], str) and value[key] for key in value):
        raise ValueError("checkpoint identity values are invalid")
    return CheckpointIdentity(value["experiment_id"], value["protocol_version"])


def _read_state(value: Any) -> CheckpointState:
    if not isinstance(value, dict) or not _REQUIRED_STATE <= set(value):
        raise ValueError("checkpoint state has an invalid structure")
    generation = value["generation"]
    if (
        not isinstance(generation, int)
        or isinstance(generation, bool)
        or generation < 0
    ):
        raise ValueError("checkpoint generation is invalid")
    population = value["population"]
    if not isinstance(population, list):
        raise ValueError("checkpoint population is invalid")
    tasks = (value["completed_tasks"], value["pending_tasks"])
    if not all(
        isinstance(items, list) and all(isinstance(item, str) for item in items)
        for items in tasks
    ):
        raise ValueError("checkpoint tasks are invalid")
    rng_state = value["rng_state"]
    if not isinstance(rng_state, dict):
        raise ValueError("checkpoint RNG state is invalid")
    return CheckpointState(
        generation,
        tuple(_read_individual(item) for item in population),
        cast(dict[str, Any], rng_state),
        tuple(value["completed_tasks"]),
        tuple(value["pending_tasks"]),
    )


def _read_individual(value: Any) -> Individual:
    fields = {"genome", "mapping", "fitness"}
    if not isinstance(value, dict) or not fields <= set(value):
        raise ValueError("checkpoint individual is invalid")
    genome = value["genome"]
    if not isinstance(genome, list) or not all(
        isinstance(item, int) for item in genome
    ):
        raise ValueError("checkpoint genome is invalid")
    mapping = value["mapping"]
    if not isinstance(mapping, dict):
        raise ValueError("checkpoint mapping is invalid")
    required = {
        "phenotype",
        "genome",
        "used_codons",
        "codon_cursor",
        "unique_codon_positions_used",
        "expansions",
        "nodes",
        "wraps",
        "depth",
        "invalid",
        "failure_reason",
    }
    if not required <= set(mapping):
        raise ValueError("checkpoint mapping is incomplete")
    phenotype = mapping["phenotype"]
    if phenotype is not None and (
        not isinstance(phenotype, list)
        or not all(isinstance(item, str) for item in phenotype)
    ):
        raise ValueError("checkpoint phenotype is invalid")
    return Individual(
        tuple(genome),
        MappingResult(
            tuple(phenotype) if phenotype is not None else None,
            tuple(mapping["genome"]),
            int(mapping["used_codons"]),
            int(mapping["codon_cursor"]),
            tuple(mapping["unique_codon_positions_used"]),
            int(mapping["expansions"]),
            int(mapping["nodes"]),
            int(mapping["wraps"]),
            int(mapping["depth"]),
            bool(mapping["invalid"]),
            mapping["failure_reason"],
        ),
        value["fitness"],
    )
