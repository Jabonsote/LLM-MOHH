"""LLM-backed proposal generation without code execution or fitness logic."""

from collections.abc import Callable, Mapping

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest
from mohh.search.llamea._proposal_dispatch import dispatch_request
from mohh.search.llamea._proposal_setup import validate_generator_setup
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generator_checkpoint import (
    record_context,
    restore_generator_state,
    snapshot_generator_state,
)
from mohh.search.llamea.prompt import append_repair_context, render_with_feedback
from mohh.search.llamea.strategy import ProposalStrategyContext


class LlmProposalGenerator:
    """Turn provider responses into candidates through an injected parser."""

    def __init__(
        self,
        provider: LlmProvider,
        model: str,
        render: Callable[[object | None], str],
        parse: Callable[[str], object],
        request_id_prefix: str = "llamea",
        render_feedback: Callable[[object | None, FeedbackArtifact], str] | None = None,
        validate: Callable[[str], object] | None = None,
        max_requests: int | None = None,
        configuration_id: str | None = None,
        parameters: tuple[Parameter, ...] = (),
    ) -> None:
        validate_generator_setup(
            model, request_id_prefix, max_requests, configuration_id, parameters
        )
        self._provider = provider
        self._model = model
        self._render = render
        self._parse = parse
        self._render_feedback = render_feedback or self._render_with_feedback
        self._validate = validate
        self._request_id_prefix = request_id_prefix
        self._ordinal = 0
        self._max_requests = max_requests
        self._configuration_id = configuration_id
        self._parameters = parameters
        self._proposal_contexts: list[ProposalStrategyContext] = []

    @property
    def requests_used(self) -> int:
        """Return provider attempts started, including failed requests."""
        return self._ordinal

    def __call__(self, incumbent: object, iteration: int) -> object:
        return self._complete(self._render(incumbent))

    def generate_with_feedback(
        self, incumbent: object, iteration: int, feedback: FeedbackArtifact
    ) -> object:
        """Generate through the provider using an explicit feedback artifact."""
        prompt = (
            self._render(incumbent)
            if feedback.policy == "disabled"
            else self._render_feedback(incumbent, feedback)
        )
        prompt = append_repair_context(prompt, feedback)
        return self._complete(prompt)

    def generate_with_context(
        self,
        incumbent: object,
        iteration: int,
        feedback: FeedbackArtifact,
        context: ProposalStrategyContext,
    ) -> object:
        """Generate under an explicit create/refine policy and record its lineage."""
        if context.iteration != iteration:
            raise ValueError("proposal context iteration does not match generator call")
        self._record_context(context)
        source = incumbent if context.strategy == "refine" else None
        prompt = (
            self._render(source)
            if feedback.policy == "disabled"
            else self._render_feedback(source, feedback)
        )
        prompt = append_repair_context(
            f"Proposal strategy: {context.strategy.upper()}.\n{prompt}", feedback
        )
        return self._complete(prompt)

    def snapshot_state(self) -> dict[str, object]:
        """Capture resumable state only for a named generation configuration."""
        if self._configuration_id is None:
            raise ValueError(
                "LLM checkpoint requires an explicit configuration identity"
            )
        return snapshot_generator_state(
            self._provider,
            configuration_id=self._configuration_id,
            model=self._model,
            request_id_prefix=self._request_id_prefix,
            max_requests=self._max_requests,
            parameters=self._parameters,
            ordinal=self._ordinal,
            proposal_contexts=tuple(self._proposal_contexts),
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore request sequencing only for an identical generator setup."""
        ordinal, contexts = restore_generator_state(
            state,
            self._provider,
            configuration_id=self._configuration_id,
            model=self._model,
            request_id_prefix=self._request_id_prefix,
            max_requests=self._max_requests,
            parameters=self._parameters,
        )
        self._ordinal = ordinal
        self._proposal_contexts = list(contexts)

    def _record_context(self, context: ProposalStrategyContext) -> None:
        self._proposal_contexts = list(
            record_context(tuple(self._proposal_contexts), context)
        )

    def _complete(self, prompt: str) -> object:
        if self._max_requests is not None and self._ordinal >= self._max_requests:
            raise RuntimeError("LLM request budget exhausted")
        request = LlmRequest(
            prompt=prompt,
            model=self._model,
            request_id=f"{self._request_id_prefix}-{self._ordinal}",
            parameters=self._parameters,
        )
        self._ordinal += 1
        return dispatch_request(request, self._provider, self._validate, self._parse)

    def _render_with_feedback(
        self, candidate: object | None, feedback: FeedbackArtifact
    ) -> str:
        return render_with_feedback(self._render, candidate, feedback)
