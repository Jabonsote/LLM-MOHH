"""LLM-backed proposal generation without code execution or fitness logic."""

from collections.abc import Callable

from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest
from mohh.search.llamea.feedback import FeedbackArtifact


class LlmProposalGenerator:
    """Turn provider responses into candidates through an injected parser."""

    def __init__(
        self,
        provider: LlmProvider,
        model: str,
        render: Callable[[object], str],
        parse: Callable[[str], object],
        request_id_prefix: str = "llamea",
        render_feedback: Callable[[object, FeedbackArtifact], str] | None = None,
        validate: Callable[[str], object] | None = None,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        if not request_id_prefix:
            raise ValueError("request id prefix is required")
        self._provider = provider
        self._model = model
        self._render = render
        self._parse = parse
        self._render_feedback = render_feedback or (
            lambda candidate, _feedback: self._render(candidate)
        )
        self._validate = validate
        self._request_id_prefix = request_id_prefix
        self._ordinal = 0

    def __call__(self, incumbent: object, iteration: int) -> object:
        return self._complete(self._render(incumbent))

    def generate_with_feedback(
        self, incumbent: object, iteration: int, feedback: FeedbackArtifact
    ) -> object:
        """Generate through the provider using an explicit feedback artifact."""
        return self._complete(self._render_feedback(incumbent, feedback))

    def _complete(self, prompt: str) -> object:
        request = LlmRequest(
            prompt=prompt,
            model=self._model,
            request_id=f"{self._request_id_prefix}-{self._ordinal}",
        )
        self._ordinal += 1
        response = self._provider.complete(request)
        if self._validate is not None:
            self._validate(response.text)
        return self._parse(response.text)
