"""Stable contracts and records for deterministic LLM integrations."""

import json
import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol


@dataclass(frozen=True)
class LlmError:
    """A provider or protocol error without credentials or private data."""

    code: str
    message: str
    retryable: bool | None = None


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
    parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.prompt or not self.model:
            raise ValueError("LLM prompt and model are required")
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
    parameters: tuple[tuple[str, str], ...] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    response_id: str | None = None
    error: LlmError | None = None

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("LLM response model is required")
        if self.tokens is not None and (
            isinstance(self.tokens, bool)
            or not isinstance(self.tokens, int)
            or self.tokens < 0
        ):
            raise ValueError("legacy token count must be non-negative")
        TokenUsage(self.input_tokens, self.output_tokens)
        if self.parameters is not None:
            _validate_parameters(self.parameters)
        if self.latency_ms is not None and (
            not math.isfinite(self.latency_ms) or self.latency_ms < 0
        ):
            raise ValueError("latency must be finite and non-negative")

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(self.input_tokens, self.output_tokens)


@dataclass(frozen=True)
class LlmRequestRecord:
    request_id: str
    model: str
    prompt_sha256: str
    effective_sha256: str
    parameters: tuple[tuple[str, str], ...]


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


class LlmProvider(Protocol):
    def complete(self, request: LlmRequest) -> LlmResponse: ...

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]: ...

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]: ...


def _validate_parameters(parameters: tuple[tuple[str, str], ...]) -> None:
    if not isinstance(parameters, tuple) or any(
        not isinstance(item, tuple)
        or len(item) != 2
        or not all(isinstance(value, str) and value for value in item)
        for item in parameters
    ):
        raise ValueError("LLM parameters must be nonempty string pairs")
    keys = [key for key, _ in parameters]
    if len(keys) != len(set(keys)):
        raise ValueError("LLM parameters must not contain duplicate keys")
