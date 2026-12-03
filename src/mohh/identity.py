"""Versioned identity for a restricted, deterministic JSON configuration."""

import hashlib
import json
from typing import Any


def _validate(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if isinstance(value, list):
        for item in value:
            _validate(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("configuration keys must be strings")
            _validate(item)
        return
    raise ValueError(
        "only null, booleans, integers, strings, arrays and objects are supported"
    )


def config_id(config: dict[str, Any]) -> str:
    """Hash resolved scientific configuration; floats await a JCS implementation."""
    if not isinstance(config, dict):
        raise ValueError("configuration must be an object")
    _validate(config)
    envelope = {
        "kind": "config",
        "identity_version": "json-restricted-1",
        "payload": config,
    }
    encoded = json.dumps(
        envelope,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
