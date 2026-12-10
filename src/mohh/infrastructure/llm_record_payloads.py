"""Ledger payloads for recorded LLM requests, attempts and responses."""

from typing import Any

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmRequestRecord,
    LlmResponse,
)
from mohh.infrastructure.llm_usage import CostUsage, LlmError


def request_payload(record: LlmRequestRecord) -> dict[str, Any]:
    return {
        "request_id": record.request_id,
        "model": record.model,
        "prompt": record.prompt,
        "prompt_sha256": record.prompt_sha256,
        "effective_sha256": record.effective_sha256,
        "parameters": dict(record.parameters),
    }


def attempt_payloads(
    record: LlmAttemptRecord, response: LlmResponse
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempt = {
        "request_id": record.request_id,
        "attempt_id": record.attempt_id,
        "ordinal": record.ordinal,
        "status": record.status,
        "latency_ms": record.latency_ms,
        "input_tokens": record.input_tokens,
        "output_tokens": record.output_tokens,
        "cost": _cost_payload(record.cost),
        "error": _error_payload(record.error),
        "response_id": record.response_id,
    }
    recorded_response = {
        "request_id": record.request_id,
        "attempt_id": record.attempt_id,
        "text": response.text,
        "model": response.model,
        "tokens": response.tokens,
        "input_tokens": response.input_tokens,
        "output_tokens": response.output_tokens,
        "latency_ms": response.latency_ms,
        "response_id": response.response_id,
        "cost": _cost_payload(response.cost),
        "error": _error_payload(response.error),
        "thinking": response.thinking,
    }
    return attempt, recorded_response


def _cost_payload(cost: CostUsage | None) -> dict[str, object] | None:
    if cost is None:
        return None
    return {"amount": cost.amount, "currency": cost.currency, "basis": cost.basis}


def _error_payload(error: LlmError | None) -> dict[str, object] | None:
    if error is None:
        return None
    return {
        "code": error.code,
        "message": error.message,
        "retryable": error.retryable,
    }
