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
        if request_id not in {item.request_id for item in self._requests}:
            self._requests.append(
                LlmRequestRecord(
                    request_id,
                    request.model,
                    request.prompt_sha256,
                    request.parameters,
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
            )
        )
