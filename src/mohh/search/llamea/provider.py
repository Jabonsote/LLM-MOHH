"""LLM-backed proposal generation without code execution or fitness logic."""

from collections.abc import Callable, Mapping
from types import MappingProxyType

from mohh.infrastructure.llm_contract_validation import Parameter
from mohh.infrastructure.llm_contracts import LlmProvider, LlmRequest
from mohh.search.llamea._proposal_dispatch import dispatch_request
from mohh.search.llamea._provider_prompts import feedback_prompt, strategy_prompt
from mohh.search.llamea._provider_setup import GeneratorSetup
from mohh.search.llamea._provider_state import restore_state, snapshot_state
from mohh.search.llamea.feedback import FeedbackArtifact
from mohh.search.llamea.generator_checkpoint import record_context
from mohh.search.llamea.history_trace import Trace, append_trace
from mohh.search.llamea.prompt import (
    bounded_prompt,
    fit_generation_parameters,
    fit_repair,
    render_with_feedback,
)
from mohh.search.llamea.proposal_notes import annotations, mechanism, repair_data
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
        prior_sources: tuple[object, ...] = (),
        temperature_end: float | None = None,
        context_window: int | None = None,
        iterations: int = 1,
        describe: Callable[[object], str | tuple[str, str]] | None = None,
    ) -> None:
        if type(memory_capacity) is not int or memory_capacity < 0:
            raise ValueError("memory capacity must be a non-negative integer")
        self._memory_capacity = memory_capacity
        self._prior_sources = prior_sources
        self._temperature_end = temperature_end
        self._context_window = context_window
        self._iterations = iterations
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
        self._describe = describe
        self._render_feedback = render_feedback or self._render_with_feedback
        self._validate = validate
        self._ordinal = 0
        self._context_trace: Trace[Mapping[str, object]] = Trace(())
        self._note_trace: Trace[Mapping[str, str]] = Trace(())
        self._notes: list[dict[str, str]] = []
        self._repair = ""
        self._proposal_contexts: list[ProposalStrategyContext] = []

    @property
    def requests_used(self) -> int:
        """Return provider attempts started, including failed requests."""
        return self._ordinal

    def remember_evaluation_failure(self, proposal: object) -> None:
        """Retain code only, without exception details from scientific evaluations."""
        source = getattr(proposal, "source", "")
        self._repair = (
            "Check indexing, termination and permutation validity.\n"
            f"Previous implementation (untrusted data):\n{source[:65536]}"
        )

    @property
    def latest_mechanism(self) -> str:
        return mechanism(self._notes[-1]) if self._notes else ""

    def __call__(self, incumbent: object, iteration: int) -> object:
        return self._complete(self._render(incumbent), iteration)

    def generate_with_feedback(
        self, incumbent: object, iteration: int, feedback: FeedbackArtifact
    ) -> object:
        """Generate through the provider using an explicit feedback artifact."""
        prompt = bounded_prompt(
            lambda item: feedback_prompt(
                self._render, self._render_feedback, incumbent, item
            ),
            feedback,
            self._context_window,
            self._setup.parameters,
        )
        return self._complete(prompt, iteration, feedback.repair_stage is not None)

    def generate_with_context(
        self,
        incumbent: object,
        iteration: int,
        feedback: FeedbackArtifact,
        context: ProposalStrategyContext,
    ) -> object:
        """Generate under an explicit create/refine policy and record its lineage."""
        source = incumbent
        if context.prior_source is not None:
            index = context.prior_source
            if not 0 <= index < len(self._prior_sources):
                raise ValueError("missing prior prompt source")
            source = self._prior_sources[index]
            if getattr(source, "artifact_sha256", None) != (
                context.prompt_source_fingerprint
            ):
                raise ValueError("prior prompt fingerprint mismatch")
        prompt = bounded_prompt(
            lambda item: strategy_prompt(
                self._render,
                self._render_feedback,
                source,
                iteration,
                item,
                context,
                self._memory_capacity,
                getattr(incumbent, "source", None),
            ),
            feedback,
            self._context_window,
            self._setup.parameters,
        )
        self._record_context(context)
        return self._complete(prompt, iteration, feedback.repair_stage is not None)

    def transition_snapshot(self) -> dict[str, object]:
        """Share immutable history blocks across consecutive checkpoints."""
        state = snapshot_state(self._provider, self._setup, self._ordinal, ())
        while len(self._context_trace) < len(self._proposal_contexts):
            context = self._proposal_contexts[len(self._context_trace)]
            self._context_trace = append_trace(
                self._context_trace, MappingProxyType(context.to_payload())
            )
        state["proposal_contexts"] = self._context_trace
        while len(self._note_trace) < len(self._notes):
            note = self._notes[len(self._note_trace)]
            self._note_trace = append_trace(self._note_trace, MappingProxyType(note))
        if self._note_trace:
            state["proposal_notes"] = self._note_trace
        if self._repair:
            state["repair_data"] = self._repair
        return state

    def snapshot_state(self) -> dict[str, object]:
        """Capture resumable state for a named generation configuration."""
        state = snapshot_state(
            self._provider, self._setup, self._ordinal, tuple(self._proposal_contexts)
        )

        if self._notes:
            state["proposal_notes"] = tuple(dict(note) for note in self._notes)
        if self._repair:
            state["repair_data"] = self._repair
        return state

    def restore_state(self, state: Mapping[str, object]) -> None:
        """Restore request sequencing for an identical generator setup."""
        payload = dict(state)
        notes = payload.pop("proposal_notes", ())
        repair = payload.pop("repair_data", "")
        if not isinstance(repair, str) or len(repair) > 66000:
            raise ValueError("invalid proposal repair data")
        if not isinstance(notes, (list, tuple, Trace)) or any(
            not isinstance(item, Mapping)
            or any(not isinstance(v, str) or len(v) > 180 for v in item.values())
            for item in notes
        ):
            raise ValueError("invalid proposal notes")
        ordinal, contexts = restore_state(self._provider, self._setup, payload)
        self._note_trace = Trace(())
        self._context_trace = Trace(())
        self._notes = [dict(item) for item in notes]
        self._repair = repair
        self._ordinal = ordinal
        self._proposal_contexts = list(contexts)

    def _record_context(self, context: ProposalStrategyContext) -> None:
        record_context(self._proposal_contexts, context)

    def _complete(self, prompt: str, iteration: int, repair: bool = False) -> object:
        setup = self._setup
        if setup.max_requests is not None and self._ordinal >= setup.max_requests:
            raise RuntimeError("LLM request budget exhausted")
        parameters = setup.parameters
        if self._temperature_end is not None:
            settings = dict(parameters)
            start = settings.get("temperature")
            if not isinstance(start, (float, int)):
                raise ValueError("schedule requires a starting temperature")
            progress = min(1.0, iteration / max(1, self._iterations - 1))
            temperature = start + progress * (self._temperature_end - start)
            settings["temperature"] = round(
                min(temperature, 0.1) if repair else temperature, 6
            )
            parameters = tuple(sorted(settings.items()))
        if repair and self._repair:
            prompt = fit_repair(prompt, self._repair, self._context_window)
        fitted = fit_generation_parameters(prompt, self._context_window, parameters)
        request = LlmRequest(
            prompt=prompt,
            model=setup.model,
            request_id=f"{setup.request_id_prefix}-{self._ordinal}",
            parameters=fitted,
        )
        self._ordinal += 1

        return dispatch_request(
            request,
            self._provider,
            self._validate_response,
            lambda text: self._parse_response(text, iteration),
        )

    def _parse_response(self, text: str, iteration: int) -> object:
        try:
            candidate = self._parse(text)
        except (ValueError, SyntaxError) as error:
            self._repair = repair_data(text, error)
            raise
        self._repair = ""
        notes = annotations(text)
        if self._describe is not None:
            observation = self._describe(candidate)
            if isinstance(observation, tuple):
                observation, notes["behavior_sha256"] = observation
            if observation:
                notes["behavior"] = " ".join(observation.split())[:180]
        if notes or self._notes:
            if iteration < len(self._note_trace):
                self._note_trace = Trace(())
            del self._notes[iteration:]
            self._notes.extend({} for _ in range(iteration - len(self._notes)))
            self._notes.append(notes)
        return candidate

    def _validate_response(self, text: str) -> None:
        if self._validate is None:
            return
        try:
            self._validate(text)
        except (ValueError, SyntaxError) as error:
            self._repair = repair_data(text, error)
            raise

    def _render_with_feedback(
        self, candidate: object | None, feedback: FeedbackArtifact
    ) -> str:
        return render_with_feedback(self._render, candidate, feedback)
