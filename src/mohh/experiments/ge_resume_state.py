"""Load and prepare artifact state for GE checkpoint recovery."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.identity import config_id
from mohh.experiments.ge_configuration import resolve_moea_configuration
from mohh.experiments.ge_resume_checkpoint import latest_snapshot
from mohh.grammar import Grammar, parse_bnf
from mohh.grammar.validation import validate_grammar
from mohh.problems import default_problem_registry
from mohh.problems.contracts import Problem
from mohh.search.ge.models import GEGenerationSnapshot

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
    # Legacy checkpoints are decoded with their historical mapper for
    # integrity, but a resumed run uses the current explicit GE profile.
    if (
        snapshot.search_config is not None
        and snapshot.search_config.variation_profile
        != config.search.variation_profile
    ):
        snapshot = replace(snapshot, search_config=config.search)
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
    """Migrate pre-profile resolved configs to their historical mapper."""
    migrated = dict(value)
    search = migrated.get("search")
    if isinstance(search, dict) and "variation_profile" not in search:
        migrated["search"] = {
            **search,
            "variation_profile": "morales-operator-distributions-v1",
        }
    return migrated


def build_instances(config: GEExperimentConfig) -> dict[str, Problem]:
    registry = default_problem_registry()
    return {
        item.instance_id: registry.build(
            item.problem.name, **dict(item.problem.parameters or {})
        )
        for item in config.instances
    }
