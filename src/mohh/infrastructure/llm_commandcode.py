"""Command Code headless provider for fast, unofficial test runs.

Runs ``cmd -p <prompt> --model <model>`` as a subprocess and adapts its text
output to the shared :class:`LlmProvider` contract, including recording.
This is a non-official fast path for smoke tests: it opens no local port and
uses no local GPU. Production runs should keep using Ollama/Strata/vLLM.
"""

from __future__ import annotations

import subprocess
import time

from mohh.infrastructure.llm_contracts import LlmRequest, LlmResponse
from mohh.infrastructure.llm_recording import RecordingProvider
from mohh.infrastructure.llm_replay import LlmProviderError
from mohh.infrastructure.llm_usage import LlmError


class CommandCodeProvider(RecordingProvider):
    """Complete requests through the Command Code CLI in headless mode."""

    def __init__(
        self, model: str, executable: str = "cmd", timeout_seconds: float = 300.0
    ) -> None:
        if not model.strip():
            raise ValueError("Command Code model is required")
        if timeout_seconds <= 0:
            raise ValueError("Command Code timeout must be positive")
        super().__init__()
        self.model = model
        self._executable = executable
        self._timeout = float(timeout_seconds)
        self._responses: list[LlmResponse] = []

    @property
    def response_records(self) -> tuple[LlmResponse, ...]:
        """Return raw responses for scientific persistence."""
        return tuple(self._responses)

    def complete(self, request: LlmRequest) -> LlmResponse:
        if request.model != self.model:
            raise ValueError("Command Code request model does not match provider model")
        started = time.monotonic()
        try:
            text = self._run(request.prompt)
            response = LlmResponse(
                text=text,
                model=self.model,
                request_id=request.request_id,
                prompt_sha256=request.prompt_sha256,
                effective_sha256=request.effective_sha256,
                parameters=request.parameters,
                latency_ms=(time.monotonic() - started) * 1000,
                response_id=request.request_id or None,
            )
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            detail = str(error) or type(error).__name__
            failure = LlmError("COMMANDCODE_LOCAL", detail, retryable=True)
            failed = LlmResponse(
                text="",
                model=self.model,
                request_id=request.request_id,
                prompt_sha256=request.prompt_sha256,
                effective_sha256=request.effective_sha256,
                parameters=request.parameters,
                latency_ms=(time.monotonic() - started) * 1000,
                error=failure,
            )
            self._responses.append(failed)
            self.record_attempt(request, failed, "error")
            raise LlmProviderError(failure) from error
        self.record_attempt(request, response, "completed")
        self._responses.append(response)
        return response

    def _run(self, prompt: str) -> str:
        completed = subprocess.run(
            [self._executable, "-p", prompt, "--model", self.model],
            capture_output=True,
            text=True,
            timeout=self._timeout,
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(detail or f"cmd exited with {completed.returncode}")
        text = completed.stdout.strip()
        if not text:
            raise ValueError("Command Code returned an empty response")
        return text
