"""LLM-backed proposal generation without code execution or fitness logic."""

from collections.abc import Callable, Mapping

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest
from mohh.search.llamea._proposal_dispatch import dispatch_request
from mohh.search.llamea._provider_prompts import feedback_prompt, strategy_prompt
from mohh.search.llamea._provider_setup import GeneratorSetup
from mohh.search.llamea._provider_state import restore_state, snapshot_state
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generator_checkpoint import record_context
from mohh.search.llamea.prompt import render_with_feedback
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
        memory_capacity: int = 0,
    ) -> None:
        if type(memory_capacity) is not int or memory_capacity < 0:
            raise ValueError("memory capacity must be a non-negative integer")
        self._memory_capacity = memory_capacity
        setup = GeneratorSetup(
            model=model,
            request_id_prefix=request_id_prefix,
            max_requests=max_requests,
            configuration_id=configuration_id,
            parameters=parameters,
        )
        setup.validate()
        self._setup = setup
        self._provider = provider
        self._render = render
        self._parse = parse
        self._render_feedback = render_feedback or self._render_with_feedback
        self._validate = validate
        self._ordinal = 0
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
        prompt = feedback_prompt(
            self._render, self._render_feedback, incumbent, feedback
        )
        return self._complete(prompt)

    def generate_with_context(
        self,
        incumbent: object,
        iteration: int,
        feedback: FeedbackArtifact,
        context: ProposalStrategyContext,
    ) -> object:
        """Generate under an explicit create/refine policy and record its lineage."""
        prompt = strategy_prompt(
            self._render,
            self._render_feedback,
            incumbent,
            iteration,
            feedback,
            context,
            self._memory_capacity,
        )
        self._record_context(context)
        return self._complete(prompt)

    def snapshot_state(self) -> dict[str, object]:
        """Capture resumable state for a named generation configuration."""
        return snapshot_state(
            self._provider, self._setup, self._ordinal, tuple(self._proposal_contexts)
        )

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore request sequencing for an identical generator setup."""
        ordinal, contexts = restore_state(self._provider, self._setup, state)
        self._ordinal = ordinal
        self._proposal_contexts = list(contexts)

    def _record_context(self, context: ProposalStrategyContext) -> None:
        self._proposal_contexts = list(
            record_context(tuple(self._proposal_contexts), context)
        )

    def _complete(self, prompt: str) -> object:
        setup = self._setup
        if setup.max_requests is not None and self._ordinal >= setup.max_requests:
            raise RuntimeError("LLM request budget exhausted")
        request = LlmRequest(
            prompt=prompt,
            model=setup.model,
            request_id=f"{setup.request_id_prefix}-{self._ordinal}",
            parameters=setup.parameters,
        )
        self._ordinal += 1
        return dispatch_request(request, self._provider, self._validate, self._parse)

    def _render_with_feedback(
        self, candidate: object | None, feedback: FeedbackArtifact
    ) -> str:
        return render_with_feedback(self._render, candidate, feedback)
