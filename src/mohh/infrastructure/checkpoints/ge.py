"""Exclusive JSON checkpoint publication for GE state."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from mohh.search.ge.models import GEGenerationSnapshot, GESearchConfig

from .codec import digest, encode, json_value, publish_once, read_object
from .models import CheckpointIdentity, CheckpointState
from .validation import read_identity, read_state

_SCHEMA = "ge-checkpoint-14"
_PROTOCOL = "ge-search-7"


def checkpoint_state(snapshot: GEGenerationSnapshot) -> CheckpointState:
    """Convert a GE generation snapshot to the persistence contract."""
    return CheckpointState(
        generation=snapshot.generation,
        population=snapshot.population,
        rng_state=snapshot.rng_state,
        evaluations=snapshot.evaluations,
        variation_events=snapshot.variation_events,
        seed=snapshot.seed,
        codon_values=snapshot.codon_values,
        search_config=snapshot.search_config,
        grammar_fingerprint=snapshot.grammar_fingerprint,
        evaluation_state=snapshot.evaluation_state,
    )


def generation_snapshot(state: CheckpointState) -> GEGenerationSnapshot:
    """Reconstruct a resumable GE snapshot from validated checkpoint state."""
    return GEGenerationSnapshot(
        generation=state.generation,
        population=state.population,
        evaluations=state.evaluations,
        rng_state=state.rng_state,
        variation_events=state.variation_events,
        seed=state.seed,
        codon_values=state.codon_values,
        search_config=state.search_config,
        grammar_fingerprint=state.grammar_fingerprint,
        evaluation_state=state.evaluation_state,
    )


def save_checkpoint(
    path: Path, *, identity: CheckpointIdentity, state: CheckpointState
) -> str:
    """Publish a checkpoint once and return its content digest."""
    payload = _payload(identity, state)
    document = {**payload, "checkpoint_sha256": digest(encode(payload))}
    publish_once(path, encode(document))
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


def load_checkpoint_for_verification(
    path: Path, *, expected_identity: CheckpointIdentity
) -> tuple[CheckpointIdentity, CheckpointState]:
    """Read explicitly supported historical checkpoints for verification only."""
    document = read_object(path)
    recorded = document.pop("checkpoint_sha256", None)
    if not isinstance(recorded, str) or digest(encode(document)) != recorded:
        raise ValueError("checkpoint hash does not match content")
    version = (document.get("schema"), _protocol_version(document))
    supported = {
        ("ge-checkpoint-9", "ge-search-1"),
        ("ge-checkpoint-10", "ge-search-2"),
        ("ge-checkpoint-11", "ge-search-4"),
        ("ge-checkpoint-12", "ge-search-5"),
        ("ge-checkpoint-13", "ge-search-6"),
        (_SCHEMA, _PROTOCOL),
    }
    if version not in supported:
        raise ValueError("unsupported checkpoint schema for verification")
    identity = read_identity(document.get("identity"))
    if (
        identity != expected_identity
        or version[1] != expected_identity.protocol_version
    ):
        raise ValueError("checkpoint identity does not match its schema")
    state = document.get("state")
    if version[0] != _SCHEMA:
        state = _upgrade_legacy_state(state, version[0])
    return identity, read_state(state)


def _protocol_version(document: dict[str, Any]) -> object:
    identity = document.get("identity")
    return identity.get("protocol_version") if isinstance(identity, dict) else None


def _upgrade_legacy_state(value: Any, schema: str) -> dict[str, Any]:
    """Adapt known historical fields for the current read-only state validator."""
    if not isinstance(value, dict):
        raise ValueError("checkpoint state has an invalid structure")
    state = dict(value)
    search_config = state.get("search_config")
    if isinstance(search_config, dict):
        normalized = dict(search_config)
        if "variation_profile" in normalized:
            raise ValueError("legacy checkpoint cannot declare a variation profile")
        normalized["variation_profile"] = "modern"
        if schema == "ge-checkpoint-9":
            normalized["rejection_attempt_factor"] = 30
        if schema in {"ge-checkpoint-9", "ge-checkpoint-10"}:
            normalized["reject_duplicate_phenotypes"] = True
        state["search_config"] = normalized
    return state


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
            "evaluations": state.evaluations,
            "population": [_serialize_individual(item) for item in state.population],
            "rng_state": json_value(state.rng_state),
            "completed_tasks": list(state.completed_tasks),
            "pending_tasks": list(state.pending_tasks),
            "seed": state.seed,
            "codon_values": state.codon_values,
            "search_config": _serialize_search_config(state.search_config),
            "grammar_fingerprint": state.grammar_fingerprint,
            "evaluation_state": json_value(state.evaluation_state),
            "variation_events": [
                {
                    "generation": event.generation,
                    "parent_genomes": [list(genome) for genome in event.parent_genomes],
                    "child_genomes": [list(genome) for genome in event.child_genomes],
                }
                for event in state.variation_events
            ],
        },
    }


def _serialize_search_config(config: GESearchConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    return {
        "population_size": config.population_size,
        "genome_length": config.genome_length,
        "generations": config.generations,
        "tournament_size": config.tournament_size,
        "offspring_size": config.offspring_size,
        "crossover_probability": config.crossover_probability,
        "mutation_probability": config.mutation_probability,
        "codon_values": config.codon_values,
        "rejection_attempt_factor": config.rejection_attempt_factor,
        "reject_duplicate_phenotypes": config.reject_duplicate_phenotypes,
        "variation_profile": config.variation_profile,
    }


def _serialize_individual(individual: Any) -> dict[str, Any]:
    mapping = individual.mapping
    return {
        "candidate_id": individual.candidate_id,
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
