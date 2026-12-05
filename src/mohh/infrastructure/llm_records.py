"""Immutable audit records for LLM requests and attempts."""

import math
from dataclasses import dataclass
from hashlib import sha256

from mohh.infrastructure.llm_contract_validation import (
    Parameter,
    effective_hash,
    validate_parameters,
    validate_record_identity,
)
from mohh.infrastructure.llm_usage import CostUsage, LlmError, TokenUsage


@dataclass(frozen=True)
class LlmRequestRecord:
    request_id: str
    model: str
    prompt_sha256: str
    effective_sha256: str
    parameters: tuple[Parameter, ...]
    prompt: str | None = None

    def __post_init__(self) -> None:
        validate_record_identity(
            self.request_id, self.model, self.prompt_sha256, self.effective_sha256
        )
        validate_parameters(self.parameters)
        if self.prompt is not None:
            if not self.prompt.strip():
                raise ValueError("LLM request record prompt must be nonempty")
            if sha256(self.prompt.encode("utf-8")).hexdigest() != self.prompt_sha256:
                raise ValueError("LLM request record prompt hash does not match")
            if (
                effective_hash(self.model, self.prompt_sha256, self.parameters)
                != self.effective_sha256
            ):
                raise ValueError("LLM request record effective hash does not match")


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
    cost: CostUsage | None = None

    def __post_init__(self) -> None:
        _validate_attempt_identity(self.request_id, self.attempt_id, self.ordinal)
        if not isinstance(self.status, str) or not self.status:
            raise ValueError("LLM attempt status is required")
        _validate_attempt_latency(self.latency_ms)
        TokenUsage(self.input_tokens, self.output_tokens)
        if self.response_id is not None and (
            not isinstance(self.response_id, str) or not self.response_id
        ):
            raise ValueError("LLM attempt response id must be non-empty")
        if self.error is not None and not isinstance(self.error, LlmError):
            raise ValueError("LLM attempt error must be an LlmError")
        if self.cost is not None and not isinstance(self.cost, CostUsage):
            raise ValueError("LLM attempt cost must be CostUsage or None")


def _validate_attempt_identity(request_id: str, attempt_id: str, ordinal: int) -> None:
    if not isinstance(request_id, str) or not request_id:
        raise ValueError("LLM attempt request id is required")
    if not isinstance(attempt_id, str) or not attempt_id:
        raise ValueError("LLM attempt id is required")
    if type(ordinal) is not int or ordinal < 0:
        raise ValueError("LLM attempt ordinal must be non-negative")


def _validate_attempt_latency(latency_ms: float | None) -> None:
    if latency_ms is not None and (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or not math.isfinite(latency_ms)
        or latency_ms < 0
    ):
        raise ValueError("LLM attempt latency must be finite and non-negative")
