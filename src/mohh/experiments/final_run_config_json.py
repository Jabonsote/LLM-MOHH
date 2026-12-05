"""Immutable JSON-value helpers for experiment configuration contracts."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from mohh.experiments.final_run_contracts import FrozenJson, JsonScalar

_SECRET_PARTS = (
    "secret",
    "password",
    "apikey",
    "accesstoken",
    "credential",
    "authorization",
    "bearertoken",
    "privatekey",
    "signingkey",
)


def require_object(value: Any, label: str) -> None:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be an object with string keys")


def freeze_object(value: Any, label: str) -> Mapping[str, FrozenJson]:
    require_object(value, label)
    return MappingProxyType(
        {key: freeze_json(item, f"{label}.{key}") for key, item in value.items()}
    )


def freeze_json(value: Any, label: str) -> FrozenJson:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, Mapping):
        require_object(value, label)
        reject_secrets(value)
        return freeze_object(value, label)
    if isinstance(value, list):
        return tuple(freeze_json(item, f"{label}[]") for item in value)
    raise ValueError(f"{label} must contain only finite JSON values")


def thaw_json(value: FrozenJson) -> JsonScalar | list[Any] | dict[str, Any]:
    if isinstance(value, Mapping):
        return {key: thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [thaw_json(item) for item in value]
    return value


def reject_secrets(value: Any) -> None:
    if isinstance(value, Mapping):
        if any(_is_secret_key(key) for key in value):
            raise ValueError("secrets must not be included in configuration")
        for item in value.values():
            reject_secrets(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_secrets(item)


def _is_secret_key(key: Any) -> bool:
    if not isinstance(key, str):
        return False
    normalized = re.sub(r"[^a-z0-9]", "", key.casefold())
    return any(part in normalized for part in _SECRET_PARTS)
