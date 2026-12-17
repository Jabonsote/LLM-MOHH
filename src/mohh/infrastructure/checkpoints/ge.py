"""Exclusive JSON checkpoint publication for GE state."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from mohh.search.ge.models import GEGenerationSnapshot

from .codec import digest, encode, publish_once, read_object
from .ge_serialization import _payload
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
    path: Path,
    *,
    expected_identity: CheckpointIdentity,
    legacy_variation_profile: str = "modern",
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
        state = _upgrade_legacy_state(
            state, version[0], variation_profile=legacy_variation_profile
        )
    return identity, read_state(state)


def _protocol_version(document: dict[str, Any]) -> object:
    identity = document.get("identity")
    return identity.get("protocol_version") if isinstance(identity, dict) else None


def _upgrade_legacy_state(
    value: Any, schema: str, *, variation_profile: str = "modern"
) -> dict[str, Any]:
    """Adapt known historical fields for the current read-only state validator."""
    if not isinstance(value, dict):
        raise ValueError("checkpoint state has an invalid structure")
    state = dict(value)
    search_config = state.get("search_config")
    if isinstance(search_config, dict):
        normalized = dict(search_config)
        if "variation_profile" in normalized:
            raise ValueError("legacy checkpoint cannot declare a variation profile")
        # These schemas predate explicit variation profiles.  Their historical
        # mapper was the bounded ``modern`` mapper; current runs persist their
        # Morales profile explicitly and are never routed through this path.
        if variation_profile not in {"modern", "morales-operator-distributions-v1"}:
            raise ValueError("unsupported legacy variation profile")
        normalized["variation_profile"] = variation_profile
        if schema == "ge-checkpoint-9":
            normalized["rejection_attempt_factor"] = 30
        if schema in {"ge-checkpoint-9", "ge-checkpoint-10"}:
            normalized["reject_duplicate_phenotypes"] = True
        state["search_config"] = normalized
    return state
