"""Verification and migration of legacy GE run documents."""

import hashlib
from pathlib import Path
from typing import Any

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.identity import config_id
from mohh.experiments.ge_run_documents import contained_file, read_object
from mohh.infrastructure.checkpoints import CheckpointIdentity
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification
from mohh.problems import default_problem_registry

LEGACY_CHECKPOINTS = {
    ("ge-checkpoint-9", "ge-search-1"),
    ("ge-checkpoint-10", "ge-search-2"),
    ("ge-checkpoint-11", "ge-search-4"),
    ("ge-checkpoint-12", "ge-search-5"),
    ("ge-checkpoint-13", "ge-search-6"),
}


def verify_legacy_run_documents(
    directory: Path, checkpoint_path: Path, document: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate pre-profile configs and return their explicit legacy migration."""
    if not _verified_legacy_checkpoint(checkpoint_path, document):
        return None
    return _migrate_legacy_configuration(directory, document)


def _verified_legacy_checkpoint(
    checkpoint_path: Path, document: dict[str, Any]
) -> bool:
    checkpoint = read_object(checkpoint_path)
    identity = checkpoint.get("identity")
    schema_protocol = (
        checkpoint.get("schema"),
        identity.get("protocol_version") if isinstance(identity, dict) else None,
    )
    if (
        schema_protocol not in LEGACY_CHECKPOINTS
        or not isinstance(schema_protocol[0], str)
        or not isinstance(schema_protocol[1], str)
    ):
        return False
    _, protocol = schema_protocol
    try:
        expected_identity = CheckpointIdentity(document["experiment_id"], protocol)
        load_checkpoint_for_verification(
            checkpoint_path, expected_identity=expected_identity
        )
    except (TypeError, ValueError):
        return False
    return True


def _consistent_legacy_profile(search: object, profile: str) -> bool:
    return (
        profile == "modern"
        and isinstance(search, dict)
        and search.get("variation_profile", profile) == profile
    )


def _migrate_legacy_configuration(
    directory: Path, document: dict[str, Any]
) -> dict[str, Any] | None:
    names = ("grammar.bnf", "config.resolved.json", "provenance.json")
    if not all(contained_file(directory, name) for name in names):
        return None
    raw = read_object(directory / "config.resolved.json")
    provenance = read_object(directory / "provenance.json")
    raw_search = raw.get("search")
    if (
        isinstance(raw_search, dict)
        and "variation_profile" in raw_search
        and document.get("schema") not in {"ge-run-1", "ge-run-2", "ge-run-3"}
    ):
        # A current run declaring its profile explicitly cannot be reclassified
        # as an old pre-profile document merely by changing its checkpoint.
        return None
    if raw != document["configuration"] or provenance != document["provenance"]:
        return None
    if (
        config_id({"configuration": raw, "provenance": provenance})
        != document["experiment_id"]
    ):
        return None
    grammar_hash = hashlib.sha256((directory / "grammar.bnf").read_bytes()).hexdigest()
    if raw.get("grammar_sha256") != grammar_hash:
        return None
    try:
        effective = GEExperimentConfig.from_resolved(raw)
        normalized = effective.resolved(grammar_hash)
        search = raw_search
        legacy_profile = (
            search.get("variation_profile", "modern")
            if isinstance(search, dict)
            else "modern"
        )
        if not _consistent_legacy_profile(search, legacy_profile):
            return None
        assert isinstance(search, dict)
        # ``from_resolved`` uses the current default to parse the document,
        # but the verifier must expose the historical profile to checkpoint
        # validation.  New runs always persist the profile explicitly.
        normalized["search"] = {
            **normalized["search"],
            "variation_profile": legacy_profile,
        }
        if normalized["search"] != {**search, "variation_profile": legacy_profile}:
            return None
        registry = default_problem_registry()
        for instance in effective.instances:
            registry.build(
                instance.problem.name,
                **dict(instance.problem.parameters or {}),
            )
    except (TypeError, ValueError):
        return None
    return normalized
