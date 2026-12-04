"""LLM-backed proposal generation without code execution or fitness logic."""

from collections.abc import Callable

from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest


class LlmProposalGenerator:
    """Turn provider responses into candidates through an injected parser."""

    def __init__(
        self,
        provider: LlmProvider,
        model: str,
        render: Callable[[object], str],
        parse: Callable[[str], object],
        request_id_prefix: str = "llamea",
    ) -> None:
        if not model:
            raise ValueError("model is required")
        if not request_id_prefix:
            raise ValueError("request id prefix is required")
        self._provider = provider
        self._model = model
        self._render = render
        self._parse = parse
        self._request_id_prefix = request_id_prefix
        self._ordinal = 0

    def __call__(self, incumbent: object, iteration: int) -> object:
        prompt = self._render(incumbent)
        request = LlmRequest(
            prompt=prompt,
            model=self._model,
            request_id=f"{self._request_id_prefix}-{self._ordinal}",
        )
        self._ordinal += 1
        response = self._provider.complete(request)
        return self._parse(response.text)
