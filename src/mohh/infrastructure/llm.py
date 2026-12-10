"""Public compatibility exports for deterministic LLM test providers."""

from dataclasses import replace

from mohh.infrastructure.llm_contracts import (
    LlmAttemptRecord,
    LlmProvider,
    LlmRequest,
    LlmRequestRecord,
    LlmResponse,
)
from mohh.infrastructure.llm_ollama import OllamaProvider
from mohh.infrastructure.llm_openai_compatible import OpenAICompatibleProvider
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_replay import (
    LlmProviderError,
    ReplayProvider,
    validate_response_identity,
)
from mohh.infrastructure.llm_usage import CostUsage, LlmError, TokenUsage


class MockProvider(RecordingProvider):
    """Return a fixed response while recording requests and attempts."""

    def __init__(self, response: LlmResponse):
        super().__init__()
        self._response = response

    def complete(self, request: LlmRequest) -> LlmResponse:
        response = self._response
        try:
            validate_response_identity(request, response, "mock")
        except ValueError as error:
            self.record_attempt(
                request,
                replace(response, error=LlmError("MOCK", str(error))),
                "rejected",
            )
            raise
        status = "error" if response.error is not None else "completed"
        self.record_attempt(request, response, status)
        if response.error is not None:
            raise LlmProviderError(response.error, response_received=True)
        return response


__all__ = [
    "LlmAttemptRecord",
    "CostUsage",
    "LlmError",
    "LlmProvider",
    "LlmProviderError",
    "LlmRequest",
    "LlmRequestRecord",
    "LlmResponse",
    "MockProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ReplayProvider",
    "TokenUsage",
]
