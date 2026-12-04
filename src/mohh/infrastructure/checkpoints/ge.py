"""Exclusive JSON checkpoint publication for GE state."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

from .codec import digest, encode, json_value, read_object
from .models import CheckpointIdentity, CheckpointState
from .validation import read_identity, read_state

_SCHEMA = "ge-checkpoint-1"


def save_checkpoint(
    path: Path, *, identity: CheckpointIdentity, state: CheckpointState
) -> str:
    """Publish a checkpoint once and return its content digest."""
    payload = _payload(identity, state)
    document = {**payload, "checkpoint_sha256": digest(encode(payload))}
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(encode(document))
    return cast(str, document["checkpoint_sha256"])


def load_checkpoint(
    path: Path, *, expected_identity: CheckpointIdentity
) -> tuple[CheckpointIdentity, CheckpointState]:
    """Load and validate a checkpoint without executing serialized code."""
    document = read_object(path)
    recorded = document.pop("checkpoint_sha256", None)
    if not isinstance(recorded, str) or digest(encode(document)) != recorded:
        raise ValueError("checkpoint hash does not match content")
    if document.get("schema") != _SCHEMA:
        raise ValueError("unsupported checkpoint schema")
    identity = read_identity(document.get("identity"))
    if identity != expected_identity:
        raise ValueError("checkpoint identity does not match the requested experiment")
    return identity, read_state(document.get("state"))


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
            "population": [_serialize_individual(item) for item in state.population],
            "rng_state": json_value(state.rng_state),
            "completed_tasks": list(state.completed_tasks),
            "pending_tasks": list(state.pending_tasks),
        },
    }


def _serialize_individual(individual: Any) -> dict[str, Any]:
    mapping = individual.mapping
    return {
        "genome": list(individual.genome),
        "mapping": {
            "phenotype": list(mapping.phenotype)
            if mapping.phenotype is not None
            else None,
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
