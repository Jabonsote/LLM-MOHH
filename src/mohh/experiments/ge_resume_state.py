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
    snapshot: GEGenerationSnapshot


def load_interrupted_run(source: Path) -> InterruptedRun:
    """Validate artifacts, rebuild trusted components and load the latest state."""
    _validate_source(source)
    grammar_bytes = (source / "grammar.bnf").read_bytes()
    grammar = _parse_grammar(grammar_bytes)
    config, provenance, experiment_id = _load_configuration(source, grammar_bytes)
    instances = build_instances(config)
    config = resolve_moea_configuration(config, instances)
    snapshot = latest_snapshot(source, experiment_id, grammar)
    if snapshot.generation >= config.search.generations:
        raise ValueError("checkpoint already reached the configured budget")
    return InterruptedRun(
        config, grammar, grammar_bytes, instances, provenance, experiment_id, snapshot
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
) -> tuple[GEExperimentConfig, dict[str, Any], str]:
    resolved = read_object(source / "config.resolved.json")
    provenance = read_object(source / "provenance.json")
    grammar_hash = hashlib.sha256(grammar_bytes).hexdigest()
    config = GEExperimentConfig.from_resolved(resolved)
    if config.resolved(grammar_hash) != resolved:
        raise ValueError("persisted effective configuration is inconsistent")
    experiment_id = config_id({"configuration": resolved, "provenance": provenance})
    return config, provenance, experiment_id


def latest_snapshot(
    source: Path, experiment_id: str, grammar: Grammar
) -> GEGenerationSnapshot:
    identity = CheckpointIdentity(experiment_id, "ge-search-6")
    paths = (source / "checkpoints").glob("generation-*.json")
    candidates = sorted(paths, key=lambda path: _generation_number(path))
    for path in reversed(candidates):
        if path.is_symlink() or not path.is_file():
            continue
        _, state = load_checkpoint(path, expected_identity=identity)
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
