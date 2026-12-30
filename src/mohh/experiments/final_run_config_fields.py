"""Shared strict field checks used by final-run configuration parsers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from mohh.experiments.final_run_config_json import require_object


def object_list(value: Any, label: str) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list")
    for index, entry in enumerate(value):
        require_object(entry, f"{label}[{index}]")
    return tuple(value)


def require_exact_keys(
    value: Mapping[str, Any], required: set[str], optional: set[str], label: str
) -> None:
    missing = required - set(value)
    unknown = set(value) - required - optional
    if missing:
        raise ValueError(f"{label} is missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{label} has unknown fields: {', '.join(sorted(unknown))}")


def required_string(value: Mapping[str, Any], key: str, label: str) -> str:
    item = value[key]
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{label}.{key} must be a nonempty string")
    return item


def optional_string(value: Mapping[str, Any], key: str, label: str) -> str | None:
    item = value.get(key)
    if item is None:
        return None
    if not isinstance(item, str) or not item.strip():
        raise ValueError(f"{label}.{key} must be a nonempty string when provided")
    return item


def string_list(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{label} must be a nonempty list")
    values = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(f"{label} must contain only nonempty strings")
    return values


def optional_string_list(value: Any, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a list of nonempty strings")
    values = tuple(value)
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError(f"{label} must contain only nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must be unique")
    return values


def nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def probability(value: Mapping[str, Any], key: str, label: str) -> float:
    item = value[key]
    if isinstance(item, bool) or not isinstance(item, (int, float)):
        raise ValueError(f"{label}.{key} must be a number between 0 and 1")
    result = float(item)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{label}.{key} must be a number between 0 and 1")
    return result


def require_unique(values: tuple[Any, ...], label: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must be unique")
