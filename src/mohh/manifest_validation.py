"""Structural validation for prototype experiment manifests."""

from typing import Any

from mohh.identity import config_id


def valid_payload(payload: Any) -> bool:
    """Validate the schema-level invariants before identity checks."""
    if not isinstance(payload, dict) or set(payload) != _fields():
        return False
    if payload.get("schema_version") != "prototype-1":
        return False
    if not all(_sha256(payload.get(name)) for name in ("config_id", "experiment_id")):
        return False
    configuration = payload.get("configuration")
    return (
        isinstance(configuration, dict)
        and payload["config_id"] == config_id(configuration)
        and _positive(payload.get("evaluations"))
        and _positive(payload.get("generations"))
        and valid_provenance(payload.get("provenance"))
        and valid_dependencies(payload.get("dependencies"))
        and valid_results(payload.get("solutions"), payload.get("front"))
    )


def valid_provenance(value: Any) -> bool:
    """Validate environment and source hashes recorded by a run."""
    hashes = ("dataset_sha256", "code_sha256", "lock_sha256")
    text = ("python", "platform", "machine")
    return (
        isinstance(value, dict)
        and set(value) == set(hashes + text)
        and all(isinstance(value[key], str) and value[key] for key in text)
        and all(_sha256(value[key]) for key in hashes)
    )


def valid_dependencies(value: Any) -> bool:
    """Validate the dependency versions required by the prototype."""
    return (
        isinstance(value, dict)
        and set(value) == {"numpy", "pymoo"}
        and all(isinstance(item, str) and item for item in value.values())
    )


def valid_results(solutions: Any, front: Any) -> bool:
    """Validate aligned solution and objective vectors."""
    if not isinstance(solutions, list) or not isinstance(front, list):
        return False
    return (
        bool(solutions)
        and len(solutions) == len(front)
        and all(_integer_vector(item) for item in solutions)
        and all(_finite_vector(item) for item in front)
    )


def _fields() -> set[str]:
    return {
        "run_id",
        "schema_version",
        "config_id",
        "experiment_id",
        "configuration",
        "provenance",
        "dependencies",
        "evaluations",
        "generations",
        "solutions",
        "front",
        "content_sha256",
    }


def _sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _positive(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _integer_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    )


def _finite_vector(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, (int, float))
            and not isinstance(item, bool)
            and float(item) == float(item)
            and abs(float(item)) != float("inf")
            for item in value
        )
    )
