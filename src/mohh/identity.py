"""Versioned identity for a resolved scientific JSON configuration."""

import hashlib
import math
from typing import Any

import rfc8785

_SECRETS = {"api_key", "access_token", "password", "secret", "authorization"}


def _validate(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, list):
        for item in value:
            _validate(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("configuration keys must be strings")
            if key.lower() in _SECRETS:
                raise ValueError(
                    "secrets must not be included in configuration identity"
                )
            _validate(item)
        return
    raise ValueError("configuration contains an unsupported or non-finite value")


def config_id(config: dict[str, Any]) -> str:
    """Hash a caller-resolved scientific configuration using RFC 8785 JCS."""
    if not isinstance(config, dict):
        raise ValueError("configuration must be an object")
    _validate(config)
    envelope: Any = {
        "kind": "config",
        "identity_version": "jcs-1",
        "payload": config,
    }
    encoded = rfc8785.dumps(envelope)
    return hashlib.sha256(encoded).hexdigest()
