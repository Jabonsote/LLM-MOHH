"""Load and prepare artifact state for GE checkpoint recovery."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mohh.configuration_ge import GEExperimentConfig
from mohh.experiments.ge_configuration import resolve_moea_configuration
from mohh.grammar import Grammar, fingerprint_grammar, parse_bnf
from mohh.grammar.validation import validate_grammar
from mohh.identity import config_id
from mohh.infrastructure.checkpoints import (
    CheckpointIdentity,
    generation_snapshot,
    load_checkpoint,
)
from mohh.infrastructure.checkpoints.ge import load_checkpoint_for_verification
from mohh.problems import default_problem_registry
from mohh.problems.contracts import Problem
from mohh.search.ge.models import GEGenerationSnapshot
from mohh.storage import write_new_bytes, write_new_text

from .ge_run_documents import contained_file, read_object


@dataclass(frozen=True)
class InterruptedRun:
    config: GEExperimentConfig
    grammar: Grammar
    grammar_bytes: bytes
    instances: dict[str, Problem]
    provenance: dict[str, Any]
    experiment_id: str
    source_experiment_id: str
    snapshot: GEGenerationSnapshot


def load_interrupted_run(source: Path) -> InterruptedRun:
    """Validate artifacts, rebuild trusted components and load the latest state."""
    _validate_source(source)
    grammar_bytes = (source / "grammar.bnf").read_bytes()
    grammar = _parse_grammar(grammar_bytes)
    config, provenance, experiment_id, source_experiment_id = _load_configuration(
        source, grammar_bytes
    )
    instances = build_instances(config)
    config = resolve_moea_configuration(config, instances)
    snapshot = latest_snapshot(source, source_experiment_id, grammar)
    if snapshot.generation >= config.search.generations:
        raise ValueError("checkpoint already reached the configured budget")
    return InterruptedRun(
        config,
        grammar,
        grammar_bytes,
        instances,
        provenance,
        experiment_id,
        source_experiment_id,
        snapshot,
    )


def _validate_source(source: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise ValueError("resume source must be a run directory")
    names = ("status.json", "grammar.bnf", "config.resolved.json", "provenance.json")
    if not all(contained_file(source, name) for name in names):
        raise ValueError("resume source is missing a safe required artifact")
    if (source / "run.json").exists():
        raise ValueError("completed GE runs cannot be resumed")
    status = read_object(source / "status.json")
    if set(status) != {"schema", "status", "stage", "error", "verifiable"}:
        raise ValueError("resume status schema is invalid")
    error = status["error"]
    valid_error = isinstance(error, dict) and set(error) == {"type", "message"}
    if (
        status["schema"] != "ge-run-status-1"
        or status["status"] != "failed"
        or not isinstance(status["stage"], str)
        or not status["stage"]
        or not valid_error
        or not all(isinstance(value, str) for value in error.values())
        or status["verifiable"] is not False
    ):
        raise ValueError("resume status fields are invalid")


def _parse_grammar(source: bytes) -> Grammar:
    grammar = parse_bnf(source.decode("utf-8"))
    validate_grammar(grammar)
    return grammar


def _load_configuration(
    source: Path, grammar_bytes: bytes
) -> tuple[GEExperimentConfig, dict[str, Any], str, str]:
    resolved = read_object(source / "config.resolved.json")
    provenance = read_object(source / "provenance.json")
    grammar_hash = hashlib.sha256(grammar_bytes).hexdigest()
    config = GEExperimentConfig.from_resolved(resolved)
    effective = config.resolved(grammar_hash)
    if effective != _migrate_legacy_search_profile(resolved):
        raise ValueError("persisted effective configuration is inconsistent")
    source_id = config_id({"configuration": resolved, "provenance": provenance})
    current_id = config_id({"configuration": effective, "provenance": provenance})
    return config, provenance, current_id, source_id


def _migrate_legacy_search_profile(value: dict[str, Any]) -> dict[str, Any]:
    """Migrate a resolved search config without a profile to the modern default."""
    migrated = dict(value)
    search = migrated.get("search")
    if isinstance(search, dict) and "variation_profile" not in search:
        migrated["search"] = {**search, "variation_profile": "modern"}
    return migrated


def latest_snapshot(
    source: Path, source_experiment_id: str, grammar: Grammar
) -> GEGenerationSnapshot:
    paths = (source / "checkpoints").glob("generation-*.json")
    candidates = sorted(paths, key=lambda path: _generation_number(path))
    for path in reversed(candidates):
        if path.is_symlink() or not path.is_file():
            continue
        checkpoint = read_object(path)
        identity_document = checkpoint.get("identity")
        protocol = (
            identity_document.get("protocol_version")
            if isinstance(identity_document, dict)
            else None
        )
        if not isinstance(protocol, str) or not protocol:
            protocol = "ge-search-7"
        schema = checkpoint.get("schema")
        identity = CheckpointIdentity(source_experiment_id, protocol)
        if (schema, protocol) == ("ge-checkpoint-14", "ge-search-7"):
            _, state = load_checkpoint(path, expected_identity=identity)
        else:
            _, state = load_checkpoint_for_verification(
                path, expected_identity=identity
            )
        if path.name != f"generation-{state.generation:04}.json":
            raise ValueError("checkpoint filename and generation disagree")
        snapshot = generation_snapshot(state)
        if snapshot.grammar_fingerprint != fingerprint_grammar(grammar):
            raise ValueError("checkpoint grammar does not match the run")
        return snapshot
    raise ValueError("no valid GE checkpoint is available")


def _generation_number(path: Path) -> int:
    suffix = path.stem.removeprefix("generation-")
    if not suffix.isdecimal():
        raise ValueError("invalid generation checkpoint filename")
    return int(suffix)


def build_instances(config: GEExperimentConfig) -> dict[str, Problem]:
    registry = default_problem_registry()
    return {
        item.instance_id: registry.build(
            item.problem.name, **dict(item.problem.parameters or {})
        )
        for item in config.instances
    }


def prepare_resume_output(
    output: Path, grammar: bytes, config: GEExperimentConfig, provenance: dict[str, Any]
) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "checkpoints").mkdir()
    grammar_hash = hashlib.sha256(grammar).hexdigest()
    write_new_bytes(output / "grammar.bnf", grammar)
    write_new_text(
        output / "config.resolved.json",
        json.dumps(config.resolved(grammar_hash), indent=2) + "\n",
    )
    write_new_text(output / "provenance.json", json.dumps(provenance, indent=2) + "\n")
