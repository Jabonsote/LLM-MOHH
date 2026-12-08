"""Schema, header and scalar-field validation for MOEA result artifacts."""

from typing import Any

_FIELDS_V1 = {
    "schema_version",
    "metadata",
    "status",
    "seed",
    "evaluations",
    "generations",
    "requested_generations",
    "completed_generations",
    "population_size",
    "solutions",
    "front",
    "artifact_id",
    "content_sha256",
}
_FIELDS_V2 = _FIELDS_V1 | {
    "adapter_setup_ns",
    "pymoo_run_ns",
    "initial_population",
    "initial_objectives",
}
_FIELDS_V3 = _FIELDS_V2 | {"checkpoints"}


def has_supported_schema(payload: dict[str, Any]) -> bool:
    """Require the exact field set of one supported schema version."""
    version = payload.get("schema_version")
    if version == "moea-result-1":
        fields = _FIELDS_V1
    elif version == "moea-result-2":
        fields = _FIELDS_V2
    elif version == "moea-result-3":
        fields = _FIELDS_V3
    else:
        return False
    return fields is not None and set(payload) == fields


def valid_header(payload: dict[str, Any]) -> bool:
    """Validate identity, metadata status and integer counter fields."""
    integers = (
        "seed",
        "evaluations",
        "generations",
        "requested_generations",
        "completed_generations",
        "population_size",
    )
    return (
        isinstance(payload["artifact_id"], str)
        and bool(payload["artifact_id"])
        and isinstance(payload["metadata"], dict)
        and isinstance(payload["status"], str)
        and bool(payload["status"].strip())
        and all(type(payload[name]) is int for name in integers)
    )


def valid_bounds(payload: dict[str, Any]) -> bool:
    """Require non-negative counters consistent with requested generations."""
    return bool(
        payload["seed"] >= 0
        and payload["evaluations"] >= 0
        and payload["generations"] >= 0
        and payload["requested_generations"] >= 1
        and payload["population_size"] >= 1
        and 0 <= payload["completed_generations"] <= payload["requested_generations"]
        and payload["generations"] >= payload["completed_generations"]
    )


def valid_timings(payload: dict[str, Any]) -> bool:
    """Validate optional non-negative timing fields for newer schemas."""
    if payload["schema_version"] == "moea-result-1":
        return True
    return all(
        value is None or (type(value) is int and value >= 0)
        for value in (payload["adapter_setup_ns"], payload["pymoo_run_ns"])
    )


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object hook that rejects repeated keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result
