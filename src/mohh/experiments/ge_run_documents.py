"""Validate the configuration, provenance and grammar of a GE run."""

import hashlib
import json
from pathlib import Path
from typing import Any

from mohh.configuration.ge import GEExperimentConfig
from mohh.core.identity import config_id
from mohh.problems import default_problem_registry


def verify_run_documents(
    directory: Path, document: dict[str, Any]
) -> dict[str, Any] | None:
    """Return effective config only when referenced run documents agree."""
    names = ("grammar.bnf", "config.resolved.json", "provenance.json")
    if not all(contained_file(directory, name) for name in names):
        return None
    config = read_object(directory / "config.resolved.json")
    provenance = read_object(directory / "provenance.json")
    if config != document["configuration"] or provenance != document["provenance"]:
        return None
    if (
        config_id({"configuration": config, "provenance": provenance})
        != document["experiment_id"]
    ):
        return None
    grammar_hash = hashlib.sha256((directory / "grammar.bnf").read_bytes()).hexdigest()
    if grammar_hash != document["grammar_sha256"]:
        return None
    if config.get("grammar_sha256") != grammar_hash:
        return None
    return _validated_config(config, grammar_hash)


def contained_file(directory: Path, name: str) -> bool:
    path = directory / name
    return (
        not path.is_symlink()
        and path.is_file()
        and path.resolve().is_relative_to(directory.resolve())
    )


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("GE artifact must contain a JSON object")
    return value


def _validated_config(
    config: dict[str, Any], grammar_hash: str
) -> dict[str, Any] | None:
    try:
        effective = GEExperimentConfig.from_resolved(config)
        if effective.resolved(grammar_hash) != config:
            return None
        registry = default_problem_registry()
        for instance in effective.instances:
            registry.build(
                instance.problem.name,
                **dict(instance.problem.parameters or {}),
            )
    except (TypeError, ValueError):
        return None
    return config


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result
