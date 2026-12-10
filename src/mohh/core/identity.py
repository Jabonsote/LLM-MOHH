"""Versioned identity for a resolved scientific JSON configuration."""

import hashlib
import math
import re
from typing import Any

import rfc8785

_SECRETS = {
    "apikey",
    "accesstoken",
    "bearertoken",
    "clientsecret",
    "password",
    "secret",
    "secretkey",
    "authorization",
}


def _validate(value: Any) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if isinstance(value, float) and math.isfinite(value):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _validate(item)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("configuration keys must be strings")
            if re.sub(r"[^a-z0-9]", "", key.lower()) in _SECRETS:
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


def experiment_id(
    config: dict[str, Any], *, dataset_sha256: str, code_sha256: str, lock_sha256: str
) -> str:
    """Identify configuration plus explicit content-addressed provenance."""
    for digest in (dataset_sha256, code_sha256, lock_sha256):
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("provenance hashes must be full lowercase SHA-256 digests")
    payload = {
        "kind": "experiment",
        "identity_version": "jcs-1",
        "config_id": config_id(config),
        "dataset_sha256": dataset_sha256,
        "code_sha256": code_sha256,
        "lock_sha256": lock_sha256,
    }
    return hashlib.sha256(rfc8785.dumps(payload)).hexdigest()
