"""Structural validation for prototype experiment manifests."""

from typing import Any

from mohh.core.identity import config_id

_PAYLOAD_FIELDS = {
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
_PROVENANCE_HASH_FIELDS = ("dataset_sha256", "code_sha256", "lock_sha256")
_PROVENANCE_TEXT_FIELDS = ("python", "platform", "machine")
_DEPENDENCY_FIELDS = {"numpy", "pymoo"}


def valid_payload(payload: Any) -> bool:
    """Validate the schema-level invariants before identity checks."""
    if not _has_fields(payload, _PAYLOAD_FIELDS):
        return False
    return (
        payload["schema_version"] == "prototype-1"
        and isinstance(payload["run_id"], str)
        and bool(payload["run_id"].strip())
        and _valid_hash_fields(
            payload, ("config_id", "experiment_id", "content_sha256")
        )
        and _valid_configuration(payload)
        and _positive(payload.get("evaluations"))
        and _positive(payload.get("generations"))
        and valid_provenance(payload.get("provenance"))
        and valid_dependencies(payload.get("dependencies"))
        and valid_results(payload.get("solutions"), payload.get("front"))
    )


def valid_provenance(value: Any) -> bool:
    """Validate environment and source hashes recorded by a run."""
    return (
        _has_fields(value, {*_PROVENANCE_HASH_FIELDS, *_PROVENANCE_TEXT_FIELDS})
        and _all_non_empty_strings(value, _PROVENANCE_TEXT_FIELDS)
        and _valid_hash_fields(value, _PROVENANCE_HASH_FIELDS)
    )


def valid_dependencies(value: Any) -> bool:
    """Validate the dependency versions required by the prototype."""
    return _has_fields(value, _DEPENDENCY_FIELDS) and all(
        isinstance(item, str) and item.strip() for item in value.values()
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
        and len({len(item) for item in solutions}) == 1
        and len({len(item) for item in front}) == 1
    )


def _has_fields(value: Any, fields: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == fields


def _valid_hash_fields(value: dict[str, Any], fields: tuple[str, ...]) -> bool:
    return all(_sha256(value[field]) for field in fields)


def _all_non_empty_strings(value: dict[str, Any], fields: tuple[str, ...]) -> bool:
    return all(
        isinstance(value[field], str) and value[field].strip() for field in fields
    )


def _valid_configuration(payload: dict[str, Any]) -> bool:
    configuration = payload["configuration"]
    return isinstance(configuration, dict) and payload["config_id"] == config_id(
        configuration
    )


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
        and all(_finite_number(item) for item in value)
    )


def _finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        converted = float(value)
    except (OverflowError, ValueError):
        return False
    return converted == converted and abs(converted) != float("inf")
