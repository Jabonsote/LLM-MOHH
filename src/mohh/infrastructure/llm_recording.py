"""Shared request and attempt recording for deterministic LLM doubles."""

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmRequest,
    LlmRequestRecord,
    LlmResponse,
)


class RecordingProvider:
    """Collect immutable request and attempt records for a provider double."""

    def __init__(self) -> None:
        self._requests: list[LlmRequestRecord] = []
        self._attempts: list[LlmAttemptRecord] = []

    @property
    def request_records(self) -> tuple[LlmRequestRecord, ...]:
        return tuple(self._requests)

    @property
    def attempt_records(self) -> tuple[LlmAttemptRecord, ...]:
        return tuple(self._attempts)

    def record_attempt(
        self, request: LlmRequest, response: LlmResponse, status: str
    ) -> None:
        request_id = request.request_id or f"request-{len(self._requests)}"
        existing = next(
            (item for item in self._requests if item.request_id == request_id), None
        )
        if existing is not None and (
            existing.model != request.model
            or existing.prompt_sha256 != request.prompt_sha256
            or existing.parameters != request.parameters
        ):
            raise ValueError("request identity was reused with different content")
        if existing is None:
            self._requests.append(
                LlmRequestRecord(
                    request_id,
                    request.model,
                    request.prompt_sha256,
                    request.effective_sha256,
                    request.parameters,
                    request.prompt,
                )
            )
        ordinal = sum(item.request_id == request_id for item in self._attempts)
        self._attempts.append(
            LlmAttemptRecord(
                request_id,
                f"{request_id}-attempt-{ordinal}",
                ordinal,
                status,
                response.latency_ms,
                response.input_tokens,
                response.output_tokens,
                response.response_id,
                response.error,
                response.cost,
            )
        )
