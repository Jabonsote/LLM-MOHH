"""Provider contracts and deterministic test doubles for LLM integration."""

import hashlib
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LlmRequest:
    prompt: str
    model: str
    request_id: str = ""
    parameters: tuple[tuple[str, str], ...] = ()

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode()).hexdigest()


@dataclass(frozen=True)
class LlmResponse:
    text: str
    model: str
    tokens: int | None = None
    request_id: str | None = None
    prompt_sha256: str | None = None
    parameters: tuple[tuple[str, str], ...] | None = None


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
        index = self._index
        response = self._responses[index]
        if response.model != request.model:
            raise ValueError("replay model does not match request")
        if request.request_id and response.request_id not in (None, request.request_id):
            raise ValueError("replay request identity does not match request")
        if response.prompt_sha256 not in (None, request.prompt_sha256):
            raise ValueError("replay prompt does not match request")
        if response.parameters not in (None, request.parameters):
            raise ValueError("replay parameters do not match request")
        if request.request_id and request.request_id != f"replay-{index}":
            raise ValueError("replay request order does not match request")
        self._index += 1
        return response
