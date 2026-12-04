"""Stable contracts and records for deterministic LLM integrations."""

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


@dataclass(frozen=True)
class LlmRequest:
    prompt: str
    model: str
    request_id: str = ""
    parameters: tuple[tuple[str, str], ...] = ()

    @property
    def prompt_sha256(self) -> str:
        return sha256(self.prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LlmResponse:
    text: str
    model: str
    # Compatibility with the initial prototype. New code uses explicit fields.
    tokens: int | None = None
    request_id: str | None = None
    prompt_sha256: str | None = None
    parameters: tuple[tuple[str, str], ...] | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    response_id: str | None = None
    error: LlmError | None = None

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(self.input_tokens, self.output_tokens)


@dataclass(frozen=True)
class LlmRequestRecord:
    request_id: str
    model: str
    prompt_sha256: str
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
