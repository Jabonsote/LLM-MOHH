"""Pure validation and identity helpers for LLM contracts."""

import json
import math
from hashlib import sha256
from typing import TypeAlias

ParameterValue: TypeAlias = str | int | float | bool | None
Parameter = tuple[str, ParameterValue]


def validate_parameters(parameters: tuple[Parameter, ...]) -> None:
    if not isinstance(parameters, tuple) or any(
        not isinstance(item, tuple)
        or len(item) != 2
        or not isinstance(item[0], str)
        or not item[0]
        or not _valid_parameter_value(item[1])
        for item in parameters
    ):
        raise ValueError("LLM parameters must contain JSON scalar values")
    keys = [key for key, _ in parameters]
    if len(keys) != len(set(keys)):
        raise ValueError("LLM parameters must not contain duplicate keys")


def validate_response_header(text: str, model: str, tokens: int | None) -> None:
    if not isinstance(text, str):
        raise ValueError("LLM response text must be a string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("LLM response model is required")
    if tokens is not None and (
        isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
    ):
        raise ValueError("legacy token count must be non-negative")


def validate_response_identity_fields(
    request_id: str | None,
    prompt_sha256: str | None,
    effective_sha256: str | None,
    response_id: str | None,
) -> None:
    for name, value in (
        ("request_id", request_id),
        ("prompt_sha256", prompt_sha256),
        ("effective_sha256", effective_sha256),
        ("response_id", response_id),
    ):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"LLM response {name} must be a nonempty string")
    for name, digest in (
        ("prompt_sha256", prompt_sha256),
        ("effective_sha256", effective_sha256),
    ):
        if digest is not None and not is_sha256(digest):
            raise ValueError(f"LLM response {name} must be a SHA-256 hex digest")


def validate_token_fields(input_tokens: int | None, output_tokens: int | None) -> None:
    for name, token_count in (("input", input_tokens), ("output", output_tokens)):
        if token_count is not None and (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise ValueError(f"LLM {name} token count must be non-negative")


def validate_latency(latency_ms: float | None) -> None:
    if latency_ms is not None and (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or not math.isfinite(latency_ms)
        or latency_ms < 0
    ):
        raise ValueError("latency must be finite and non-negative")


def validate_record_identity(
    request_id: str, model: str, prompt_sha256: str, effective_sha256: str
) -> None:
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("LLM request record id is required")
    if not isinstance(model, str) or not model:
        raise ValueError("LLM request record model is required")
    if not is_sha256(prompt_sha256) or not is_sha256(effective_sha256):
        raise ValueError("LLM request record hashes must be SHA-256 digests")


def is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def effective_hash(
    model: str, prompt_sha256: str, parameters: tuple[Parameter, ...]
) -> str:
    value = json.dumps(
        {"model": model, "prompt": prompt_sha256, "parameters": parameters},
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(value.encode("utf-8")).hexdigest()


def _valid_parameter_value(value: object) -> bool:
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, str):
        return bool(value)
    return isinstance(value, float) and math.isfinite(value)
