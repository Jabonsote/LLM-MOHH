"""Provider contracts and deterministic test doubles for LLM integration."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LlmRequest:
    prompt: str
    model: str


@dataclass(frozen=True)
class LlmResponse:
    text: str
    model: str
    tokens: int = 0


class LlmProvider(Protocol):
    def complete(self, request: LlmRequest) -> LlmResponse: ...


class ReplayProvider:
    """Deterministic provider that consumes a finite recorded response list."""

    def __init__(self, responses: tuple[LlmResponse, ...]):
        self._responses = responses
        self._index = 0

    def complete(self, request: LlmRequest) -> LlmResponse:
        if self._index >= len(self._responses):
            raise RuntimeError("replay provider exhausted")
        response = self._responses[self._index]
        self._index += 1
        if response.model != request.model:
            raise ValueError("replay model does not match request")
        return response
