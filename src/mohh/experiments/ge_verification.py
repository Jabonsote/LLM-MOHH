"""Structural integrity checks for persisted GE experiment runs."""

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from mohh.configuration_ge import GEExperimentConfig
from mohh.experiments.ge_operator_artifacts import verify_ge_operator_artifacts
from mohh.experiments.ge_result_validation import validate_result_summary
from mohh.experiments.ge_run_documents import (
    contained_file,
    read_object,
    verify_run_documents,
)
from mohh.grammar import fingerprint_grammar, parse_bnf
from mohh.identity import config_id
from mohh.infrastructure.checkpoints import CheckpointIdentity, load_checkpoint
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification
from mohh.problems import default_problem_registry


def verify_run(directory: Path) -> bool:
    try:
        if directory.is_symlink() or not contained_file(directory, "run.json"):
            return False
        document = read_object(directory / "run.json")
        schema = document.get("schema")
        if set(document) != _RUN_FIELDS or schema not in {
            "ge-run-1",
            "ge-run-2",
            "ge-run-3",
            "ge-run-4",
            "ge-run-5",
            "ge-run-6",
            "ge-run-7",
        }:
            return False
        if document.get("content_sha256") != artifact_hash(document):
            return False
        return _verify_references(directory, document)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        json.JSONDecodeError,
    ):
        return False


def artifact_hash(document: dict[str, Any]) -> str:
    unsigned = {
        key: value for key, value in document.items() if key != "content_sha256"
    }
    encoded = json.dumps(
        unsigned, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _verify_references(directory: Path, document: dict[str, Any]) -> bool:
    checkpoint = document["checkpoint"]
    if not _valid_checkpoint_record(checkpoint):
        return False
    if not _valid_result_record(document["result"], document["schema"]):
        return False
    relative = PurePosixPath(checkpoint["path"])
    if relative.is_absolute() or ".." in relative.parts:
        return False
    checkpoint_path = directory.joinpath(*relative.parts)
    current = directory
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            return False
    if not checkpoint_path.resolve().is_relative_to(directory.resolve()):
        return False
    config = verify_run_documents(directory, document)
    if config is None:
        config = _verify_legacy_run_documents(directory, checkpoint_path, document)
    return (
        config is not None
        and _verify_checkpoint(directory, checkpoint_path, checkpoint, document, config)
        and (
            document["schema"] != "ge-run-7"
            or verify_ge_operator_artifacts(directory, document["result"])
        )
    )


def _valid_checkpoint_record(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"path", "generation", "sha256"}
        and isinstance(value["path"], str)
        and type(value["generation"]) is int
        and value["generation"] >= 0
        and _is_sha256(value["sha256"])
    )


def _valid_result_record(value: Any, schema: str) -> bool:
    fields = {
        "generations",
        "objective_evaluations",
        "ranking_snapshot_id",
        "candidate_ids",
        "ranks",
        "fitness",
        "population",
    }
    if schema != "ge-run-1":
        fields.add("representatives")
    if schema in {"ge-run-6", "ge-run-7"}:
        fields.add("initial_population_plan_id")
    if schema in {"ge-run-3", "ge-run-4", "ge-run-5"}:
        fields.add("instance_results")
    if schema in {"ge-run-6", "ge-run-7"}:
        fields.add("instance_results")
    if schema == "ge-run-7":
        fields.update({"instance_results", "operator_artifacts"})
    return isinstance(value, dict) and set(value) == fields


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_legacy_run_documents(
    directory: Path, checkpoint_path: Path, document: dict[str, Any]
) -> dict[str, Any] | None:
    """Validate pre-profile configs and return their explicit modern migration."""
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
        schema_protocol not in _LEGACY_CHECKPOINTS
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


def _migrate_legacy_configuration(
    directory: Path, document: dict[str, Any]
) -> dict[str, Any] | None:
    names = ("grammar.bnf", "config.resolved.json", "provenance.json")
    if not all(contained_file(directory, name) for name in names):
        return None
    raw = read_object(directory / "config.resolved.json")
    provenance = read_object(directory / "provenance.json")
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
        search = raw.get("search")
        if (
            not isinstance(search, dict)
            or search.get("variation_profile", "modern") != "modern"
        ):
            return None
        if normalized["search"] != {**search, "variation_profile": "modern"}:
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


def _verify_checkpoint(
    directory: Path,
    checkpoint_path: Path,
    checkpoint: dict[str, Any],
    document: dict[str, Any],
    config: dict[str, Any],
) -> bool:
    saved = read_object(checkpoint_path)
    if saved.get("checkpoint_sha256") != checkpoint["sha256"]:
        return False
    identity_document = saved.get("identity")
    if not isinstance(identity_document, dict):
        return False
    protocol = identity_document.get("protocol_version")
    if not isinstance(protocol, str) or not protocol:
        return False
    schema = saved.get("schema")
    pair = (schema, protocol)
    current_pair = ("ge-checkpoint-14", "ge-search-7")
    legacy = pair in _LEGACY_CHECKPOINTS
    if pair != current_pair and not legacy:
        return False
    identity = CheckpointIdentity(document["experiment_id"], protocol)
    loader = load_checkpoint_for_verification if legacy else load_checkpoint
    _, state = loader(checkpoint_path, expected_identity=identity)
    grammar = parse_bnf((directory / "grammar.bnf").read_text(encoding="utf-8"))
    return state.grammar_fingerprint == fingerprint_grammar(
        grammar
    ) and validate_result_summary(
        state,
        checkpoint,
        document["result"],
        config,
        require_representatives=document["schema"] != "ge-run-1",
        require_extended_results=document["schema"]
        in {"ge-run-3", "ge-run-4", "ge-run-5", "ge-run-6", "ge-run-7"},
        allow_legacy_verification=legacy,
    )


_RUN_FIELDS = {
    "schema",
    "experiment_id",
    "configuration",
    "provenance",
    "grammar_sha256",
    "result",
    "checkpoint",
    "content_sha256",
}

_LEGACY_CHECKPOINTS = {
    ("ge-checkpoint-9", "ge-search-1"),
    ("ge-checkpoint-10", "ge-search-2"),
    ("ge-checkpoint-11", "ge-search-4"),
    ("ge-checkpoint-12", "ge-search-5"),
    ("ge-checkpoint-13", "ge-search-6"),
}
