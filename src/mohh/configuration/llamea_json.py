"""Strict JSON helpers shared by LLaMEA configuration modules."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from types import MappingProxyType
from typing import Any


def mapping(value: object, label: str) -> Mapping[str, Any]:
    """Require a JSON object with string keys."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} configuration must be an object")
    return value


def require_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    """Reject missing and unknown configuration fields."""
    missing = expected - set(value)
    unknown = set(value) - expected
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown: {', '.join(sorted(unknown))}")
        message = "; ".join(details)
        raise ValueError(f"{label} configuration fields are invalid ({message})")


def required_text(value: object, label: str) -> str:
    """Require nonempty text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def reject_nonstandard_json_constant(value: str) -> None:
    """Reject NaN and Infinity accepted by Python's JSON parser."""
    raise ValueError(f"non-standard JSON number is not allowed: {value}")


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting duplicate keys."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key in LLaMEA configuration: {key}")
        result[key] = value
    return result


def freeze_json(value: Any, label: str) -> Any:
    """Validate JSON-compatible values and freeze nested containers."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError(f"{label} must not contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{label} object keys must be strings")
        return MappingProxyType(
            {key: freeze_json(item, label) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item, label) for item in value)
    raise ValueError(f"{label} must contain only JSON-compatible values")


def thaw_json(value: Any) -> Any:
    """Turn frozen configuration containers back into plain JSON values."""
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value
