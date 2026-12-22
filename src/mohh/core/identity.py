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


def is_sha256(value: Any) -> bool:
    """Return whether *value* is a lowercase 64-character SHA-256 digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def sha256_bytes(value: bytes) -> str:
    """Return the lowercase SHA-256 digest of bytes."""
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    """Return the lowercase SHA-256 digest of UTF-8 text."""
    return sha256_bytes(value.encode("utf-8"))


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


def canonical_config(config: dict[str, Any]) -> bytes:
    """Encode a caller-resolved scientific configuration using RFC 8785 JCS."""
    if not isinstance(config, dict):
        raise ValueError("configuration must be an object")
    _validate(config)
    envelope: Any = {
        "kind": "config",
        "identity_version": "jcs-1",
        "payload": config,
    }
    return rfc8785.dumps(envelope)


def config_id(config: dict[str, Any]) -> str:
    """Hash a resolved configuration using its canonical envelope."""
    encoded = canonical_config(config)
    return hashlib.sha256(encoded).hexdigest()


def experiment_id(
    config: dict[str, Any], *, dataset_sha256: str, code_sha256: str, lock_sha256: str
) -> str:
    """Identify configuration plus explicit content-addressed provenance."""
    for digest in (dataset_sha256, code_sha256, lock_sha256):
        if not is_sha256(digest):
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
