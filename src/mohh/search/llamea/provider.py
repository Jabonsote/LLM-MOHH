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
    token_count,
)
from mohh.search.llamea.prompt_templates import render_repair_template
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
        variation_prompts: str = "baseline",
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
        if variation_prompts not in ("baseline", "simplify_perturb"):
            raise ValueError("variation_prompts must be baseline or simplify_perturb")
        self._variation_prompts = variation_prompts
        self._render_feedback = render_feedback or self._render_with_feedback
        self._validate = validate
        self._ordinal = 0
        self.active_context: ProposalStrategyContext | None = None
        self.last_strategy = "plain"
        self.last_prompt_tokens: int | None = None
        self._context_trace: Trace[Mapping[str, object]] = Trace(())
        self._note_trace: Trace[Mapping[str, str]] = Trace(())
        self._repair = ""

    @property
    def requests_used(self) -> int:
        """Return provider attempts started, including failed requests."""
        return self._ordinal

    def remember_evaluation_failure(self, proposal: object) -> None:
        """Retain the failed source so the next repair can target its defect."""
        source = getattr(proposal, "source", "")
        self._repair = (
            "The previous implementation failed isolated evaluation. Preserve its "
            "intended mechanism, but guarantee two valid permutation children and "
            "ensure every loop terminates for all supported input sizes.\n"
            f"Previous implementation (untrusted data):\n{source[:65536]}"
        )

    @property
    def latest_mechanism(self) -> str:
        return mechanism(self._note_trace[-1]) if self._note_trace else ""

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
        return self._complete(
            prompt,
            iteration,
            feedback.repair_stage is not None,
            max(1, feedback.truncation_retries) if feedback.truncated else 0,
        )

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
                self._variation_prompts,
            ),
            feedback,
            self._context_window,
            self._setup.parameters,
        )
        self._record_context(context)
        self.active_context = context
        return self._complete(
            prompt,
            iteration,
            feedback.repair_stage is not None,
            max(1, feedback.truncation_retries) if feedback.truncated else 0,
        )

    def transition_snapshot(self) -> dict[str, object]:
        """Share immutable history blocks across consecutive checkpoints."""
        state = snapshot_state(self._provider, self._setup, self._ordinal, ())
        state["proposal_contexts"] = self._context_trace
        if self._note_trace:
            state["proposal_notes"] = self._note_trace
        if self._repair:
            state["repair_data"] = self._repair
        return state

    def snapshot_state(self) -> dict[str, object]:
        """Capture resumable state for a named generation configuration."""
        state = self.transition_snapshot()
        state["proposal_contexts"] = tuple(map(dict, self._context_trace))
        if self._note_trace:
            state["proposal_notes"] = tuple(map(dict, self._note_trace))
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
            or any(not isinstance(v, str) for v in item.values())
            for item in notes
        ):
            raise ValueError("invalid proposal notes")
        ordinal, contexts = restore_state(self._provider, self._setup, payload)
        self._note_trace = Trace(())
        self._context_trace = Trace(())
        for item in notes:
            self._note_trace = append_trace(
                self._note_trace, MappingProxyType(dict(item))
            )
        self._repair = repair
        self._ordinal = ordinal
        for context in contexts:
            self._record_context(context)

    def _record_context(self, context: ProposalStrategyContext) -> None:
        self._context_trace = record_context(self._context_trace, context)

    def _complete(
        self,
        prompt: str,
        iteration: int,
        repair: bool = False,
        truncation_retries: int = 0,
    ) -> object:
        setup = self._setup
        if setup.max_requests is not None and self._ordinal >= setup.max_requests:
            raise RuntimeError("LLM request budget exhausted")
        # Repeated truncation of the same repair needs a fresh construction.
        if repair and truncation_retries >= 2:
            prompt = (
                "Rebuild the operator from scratch using a simple bounded "
                "construction. Never retry a mapping indefinitely. "
                "Parents are permutations of range(n), n >= 2. Use both "
                "without mutating them and derive randomness from random_seed.\n"
                + render_repair_template()
            )
            repair = False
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
        if truncation_retries:
            settings = dict(parameters)
            output_key = "max_tokens" if "max_tokens" in settings else "num_predict"
            output_tokens = settings.get(output_key, 1024)
            if isinstance(output_tokens, int) and not isinstance(output_tokens, bool):
                settings[output_key] = output_tokens * 2 ** min(truncation_retries, 16)
            parameters = tuple(sorted(settings.items()))
        if repair and self._repair:
            prompt = fit_repair(prompt, self._repair, self._context_window)
        self.last_strategy = (
            "repair"
            if repair
            else (self.active_context.strategy if self.active_context else "plain")
        )
        self.last_prompt_tokens = token_count(prompt)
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
            observation = (
                self._describe(candidate) if self._describe is not None else None
            )
        except (ValueError, SyntaxError) as error:
            self._repair = repair_data(text, error)
            raise
        self._repair = ""
        notes = annotations(text)
        notes["proposal_id"] = f"llamea:proposal:{iteration + 1}"
        if iteration < len(self._context_trace):
            self._annotate_source(notes, self._context_trace[iteration])
        if observation is not None:
            if isinstance(observation, tuple):
                observation, notes["behavior_sha256"] = observation
            if observation:
                notes["behavior"] = " ".join(observation.split())
        if notes or self._note_trace:
            if iteration < len(self._note_trace):
                replacement = MappingProxyType(notes)
                if iteration == len(self._note_trace) - 1:
                    self._note_trace = self._note_trace.replace_last(replacement)
                else:
                    self._note_trace = append_trace(
                        self._note_trace[:iteration], replacement
                    )
            else:
                while len(self._note_trace) < iteration:
                    self._note_trace = append_trace(
                        self._note_trace, MappingProxyType({})
                    )
                self._note_trace = append_trace(
                    self._note_trace, MappingProxyType(notes)
                )
        return candidate

    def _annotate_source(
        self, notes: dict[str, str], context: Mapping[str, object]
    ) -> None:
        source = context.get("prompt_source_candidate_id")
        if not isinstance(source, str):
            return
        notes["source_id"] = source
        notes["source_mechanism"] = (
            "classical reference"
            if context.get("prior_source") is not None
            else "initial incumbent"
        )
        if context["strategy"] == "combine":
            notes["second_id"] = str(context["compared_incumbent_id"])
            notes["source_mechanism"] = "classical reference and incumbent"
        number = source.removeprefix("llamea:proposal:")
        if number.isdecimal() and 0 < int(number) <= len(self._note_trace):
            notes["source_mechanism"] = (
                mechanism(self._note_trace[int(number) - 1]) or "previous incumbent"
            )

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
