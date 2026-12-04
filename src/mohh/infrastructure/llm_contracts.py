"""Stable contracts and records for deterministic LLM integrations."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol, TypeAlias

ParameterValue: TypeAlias = str | int | float | bool | None
Parameter = tuple[str, ParameterValue]


@dataclass(frozen=True)
class LlmError:
    """A provider or protocol error without credentials or private data."""

    code: str
    message: str
    retryable: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("LLM error code is required")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("LLM error message is required")
        if self.retryable is not None and not isinstance(self.retryable, bool):
            raise ValueError("LLM error retryable flag must be boolean")


@dataclass(frozen=True)
class TokenUsage:
    """Token counters; ``None`` means that the provider did not report them."""

    input_tokens: int | None = None
    output_tokens: int | None = None

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError("token counts must be non-negative integers")


@dataclass(frozen=True)
class LlmRequest:
    prompt: str
    model: str
    request_id: str = ""
    parameters: tuple[Parameter, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("LLM prompt is required")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("LLM model is required")
        if not isinstance(self.request_id, str):
            raise ValueError("LLM request id must be a string")
        if not self.request_id.strip() and self.request_id:
            raise ValueError("LLM request id must not be whitespace")
        _validate_parameters(self.parameters)

    @property
    def prompt_sha256(self) -> str:
        return sha256(self.prompt.encode("utf-8")).hexdigest()

    @property
    def effective_sha256(self) -> str:
        value = json.dumps(
            {
                "model": self.model,
                "prompt": self.prompt_sha256,
                "parameters": self.parameters,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LlmResponse:
    text: str
    model: str
    # Compatibility with the initial prototype. New code uses explicit fields.
    tokens: int | None = None
    request_id: str | None = None
    prompt_sha256: str | None = None
    effective_sha256: str | None = None
    parameters: tuple[Parameter, ...] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    response_id: str | None = None
    error: LlmError | None = None

    def __post_init__(self) -> None:
        _validate_response_header(self.text, self.model, self.tokens)
        TokenUsage(self.input_tokens, self.output_tokens)
        if self.parameters is not None:
            _validate_parameters(self.parameters)
        _validate_response_identity_fields(
            self.request_id,
            self.prompt_sha256,
            self.effective_sha256,
            self.response_id,
        )
        _validate_token_fields(self.input_tokens, self.output_tokens)
        if self.error is not None and not isinstance(self.error, LlmError):
            raise ValueError("LLM response error must be an LlmError")
        _validate_latency(self.latency_ms)

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(self.input_tokens, self.output_tokens)


@dataclass(frozen=True)
class LlmRequestRecord:
    request_id: str
    model: str
    prompt_sha256: str
    effective_sha256: str
    parameters: tuple[Parameter, ...]
    prompt: str | None = None

    def __post_init__(self) -> None:
        _validate_record_identity(
            self.request_id, self.model, self.prompt_sha256, self.effective_sha256
        )
        _validate_parameters(self.parameters)
        if self.prompt is not None:
            if not self.prompt.strip():
                raise ValueError("LLM request record prompt must be nonempty")
            if sha256(self.prompt.encode("utf-8")).hexdigest() != self.prompt_sha256:
                raise ValueError("LLM request record prompt hash does not match")


@dataclass(frozen=True)
class LlmAttemptRecord:
    request_id: str
    attempt_id: str
    ordinal: int
    status: str
    latency_ms: float | None
    input_tokens: int | None
    output_tokens: int | None
    response_id: str | None
    error: LlmError | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("LLM attempt request id is required")
        if not isinstance(self.attempt_id, str) or not self.attempt_id:
            raise ValueError("LLM attempt id is required")
        if type(self.ordinal) is not int or self.ordinal < 0:
            raise ValueError("LLM attempt ordinal must be non-negative")
        if not isinstance(self.status, str) or not self.status:
            raise ValueError("LLM attempt status is required")
        if self.latency_ms is not None and (
            isinstance(self.latency_ms, bool)
            or not isinstance(self.latency_ms, (int, float))
            or not math.isfinite(self.latency_ms)
            or self.latency_ms < 0
        ):
            raise ValueError("LLM attempt latency must be finite and non-negative")
        TokenUsage(self.input_tokens, self.output_tokens)
        if self.response_id is not None and (
            not isinstance(self.response_id, str) or not self.response_id
        ):
            raise ValueError("LLM attempt response id must be non-empty")
        if self.error is not None and not isinstance(self.error, LlmError):
            raise ValueError("LLM attempt error must be an LlmError")


class LlmProvider(Protocol):
    def complete(self, request: LlmRequest) -> LlmResponse: ...

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]: ...

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]: ...


def _validate_parameters(parameters: tuple[Parameter, ...]) -> None:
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


def _validate_response_header(text: str, model: str, tokens: int | None) -> None:
    if not isinstance(text, str):
        raise ValueError("LLM response text must be a string")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("LLM response model is required")
    if tokens is not None and (
        isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
    ):
        raise ValueError("legacy token count must be non-negative")


def _validate_response_identity_fields(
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
        if digest is not None and not _is_sha256(digest):
            raise ValueError(f"LLM response {name} must be a SHA-256 hex digest")


def _validate_token_fields(input_tokens: int | None, output_tokens: int | None) -> None:
    for name, token_count in (("input", input_tokens), ("output", output_tokens)):
        if token_count is not None and (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise ValueError(f"LLM {name} token count must be non-negative")


def _validate_latency(latency_ms: float | None) -> None:
    if latency_ms is not None and (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or not math.isfinite(latency_ms)
        or latency_ms < 0
    ):
        raise ValueError("latency must be finite and non-negative")


def _valid_parameter_value(value: object) -> bool:
    if value is None or isinstance(value, (bool, int)):
        return True
    if isinstance(value, str):
        return bool(value)
    return isinstance(value, float) and math.isfinite(value)


def _validate_record_identity(
    request_id: str, model: str, prompt_sha256: str, effective_sha256: str
) -> None:
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("LLM request record id is required")
    if not isinstance(model, str) or not model:
        raise ValueError("LLM request record model is required")
    if not _is_sha256(prompt_sha256) or not _is_sha256(effective_sha256):
        raise ValueError("LLM request record hashes must be SHA-256 digests")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )
