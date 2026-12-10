"""Stable contracts and records for deterministic LLM integrations."""

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol

from mohh.infrastructure.llm_contract_validation import (
    Parameter,
    effective_hash,
    validate_latency,
    validate_parameters,
    validate_response_header,
    validate_response_identity_fields,
    validate_token_fields,
)
from mohh.infrastructure.llm_records import (
    LlmAttemptRecord as LlmAttemptRecord,
)
from mohh.infrastructure.llm_records import (
    LlmRequestRecord as LlmRequestRecord,
)
from mohh.infrastructure.llm_usage import CostUsage, LlmError, TokenUsage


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
        validate_parameters(self.parameters)

    @property
    def prompt_sha256(self) -> str:
        return sha256(self.prompt.encode("utf-8")).hexdigest()

    @property
    def effective_sha256(self) -> str:
        return effective_hash(self.model, self.prompt_sha256, self.parameters)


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
    cost: CostUsage | None = None
    thinking: str | None = None

    def __post_init__(self) -> None:
        validate_response_header(self.text, self.model, self.tokens)
        TokenUsage(self.input_tokens, self.output_tokens)
        if self.parameters is not None:
            validate_parameters(self.parameters)
        if self.thinking is not None and not isinstance(self.thinking, str):
            raise ValueError("LLM response thinking must be a string")
        validate_response_identity_fields(
            self.request_id,
            self.prompt_sha256,
            self.effective_sha256,
            self.response_id,
        )
        validate_token_fields(self.input_tokens, self.output_tokens)
        if self.error is not None and not isinstance(self.error, LlmError):
            raise ValueError("LLM response error must be an LlmError")
        if self.cost is not None and not isinstance(self.cost, CostUsage):
            raise ValueError("LLM response cost must be CostUsage or None")
        validate_latency(self.latency_ms)

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(self.input_tokens, self.output_tokens)


class LlmProvider(Protocol):
    def complete(self, request: LlmRequest) -> LlmResponse: ...

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]: ...

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]: ...
