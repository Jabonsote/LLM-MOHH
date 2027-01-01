"""Search execution helpers for a configured LLaMEA experiment."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.core.storage import json_bytes
from mohh.experiments.llamea_behavior import behavior_profile
from mohh.experiments.llamea_context import (
    build_permutation_evaluator,
    evaluation_context,
)
from mohh.experiments.llamea_generation import (
    ProviderFactories,
    build_configured_generator,
    build_feedback_factory,
    build_provider_factories,
)
from mohh.experiments.llamea_persistence import (
    checkpoint_bytes,
    persist_prior_screening,
    persist_search_summary,
    persist_state_sources,
    write_progress_status,
)
from mohh.experiments.moea_runner import build_configured_moea_runner
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import (
    SandboxExecutor,
    SandboxPolicy,
    SandboxUnavailable,
)
from mohh.moea.registry import MoeaRegistry
from mohh.problems.contracts import Problem
from mohh.search.llamea.contracts import (
    Generate,
    GenerateWithContext,
    GenerateWithFeedback,
)
from mohh.search.llamea.errors import ProbeFailure
from mohh.search.llamea.evaluation import PermutationCohortEvaluator
from mohh.search.llamea.models import LLaMEAResult
from mohh.search.llamea.priors import PriorCandidate, screen_prior_candidates
from mohh.search.llamea.provider import LlmProposalGenerator
from mohh.search.llamea.search import run_llamea
from mohh.search.llamea.state import LLaMEASearchState, ProposalGenerationFailure
from mohh.search.llamea.strategy import ProposalStrategyContext


def build_search_evaluator(
    config: LLaMEAExperimentConfig,
    problems: dict[str, Problem],
    moea_registry: MoeaRegistry | None,
    sandbox: SandboxExecutor,
    progress_path: Path | None = None,
) -> PermutationCohortEvaluator[PermutationSourceArtifact]:
    """Compose the shared MOEA runner and sandboxed source parser."""
    runner = build_configured_moea_runner(config.moea, registry=moea_registry)
    runner.validate_instances(problems)
    context = evaluation_context(config)
    if progress_path is None:
        return build_permutation_evaluator(config, problems, context, runner, sandbox)
    return build_permutation_evaluator(
        config, problems, context, runner, sandbox, progress_path=progress_path
    )


def screen_prior_sources(
    run: ExperimentRun,
    initial_source: PermutationSourceArtifact,
    prior_sources: tuple[PermutationSourceArtifact, ...],
    evaluator: PermutationCohortEvaluator[PermutationSourceArtifact],
) -> PermutationSourceArtifact:
    """Rank initial plus prior sources in one cohort and persist the screening."""
    prior_candidates = (
        PriorCandidate("llamea:prior:initial", initial_source),
        *(
            PriorCandidate(f"llamea:prior:{index:04}", source)
            for index, source in enumerate(prior_sources, start=1)
        ),
    )
    screening = screen_prior_candidates(
        prior_candidates,
        lambda item: item.artifact_sha256,
        evaluator,
    )
    persist_prior_screening(run, screening, evaluator.objective_evaluations)
    return screening.selected_candidate


def _describe_matches(
    context: ProposalStrategyContext | None,
    digest: str,
    note: str,
    lookup: Callable[[str], str | None],
) -> str:
    if not context or context.strategy == "create":
        return note
    sources = {}
    if context.strategy != "refine_prior":
        sources["incumbent"] = context.compared_incumbent_fingerprint
    if context.prior_source is not None and context.prompt_source_fingerprint:
        sources["reference"] = context.prompt_source_fingerprint
    matches = [role for role, key in sources.items() if lookup(key) == digest]
    if matches:
        return (
            f"Synthetic outputs match {' and '.join(matches)}. "
            f"Equivalence uncertain. {note}"
        )
    return note


def _profile_for_description(
    candidate: PermutationSourceArtifact,
    *,
    sandbox: SandboxExecutor,
    policy: SandboxPolicy,
    retries: int | None,
    progress_path: Path,
    fingerprints: dict[str, str],
    first_behavior: dict[str, str],
    behavior_notes: dict[str, str],
) -> tuple[str | None, str]:
    """Profile a parsed candidate without making profiling part of parsing."""
    key = candidate.artifact_sha256
    if key in fingerprints:
        return (
            fingerprints[key],
            "The source artifact was proposed earlier; its synthetic probe "
            "behavior is unchanged.",
        )
    try:
        digest, observation = _profile_candidate(
            candidate, sandbox, policy, retries, progress_path
        )
    except ProbeFailure as error:
        if error.cause_type != "ProbeExecutionError":
            raise
        return (
            None,
            "Synthetic behavior profile unavailable (ProbeExecutionError); "
            "evaluate the proposal directly.",
        )
    except (SandboxUnavailable, ValueError) as error:
        cause = error.__cause__
        cause_type = type(cause).__name__ if cause is not None else type(error).__name__
        return (
            None,
            "Synthetic behavior profile unavailable "
            f"({cause_type}); evaluate the proposal directly.",
        )
    fingerprints[key] = digest
    if digest in first_behavior:
        observation = (
            "Probe match with an earlier proposal. Equivalence is uncertain. "
            + observation
        )
    else:
        first_behavior[digest] = key
    behavior_notes[key] = observation
    return digest, observation


def run_search(
    run: ExperimentRun,
    config: LLaMEAExperimentConfig,
    evaluator: PermutationCohortEvaluator[PermutationSourceArtifact],
    search_initial: PermutationSourceArtifact,
    provider_factories: ProviderFactories | None,
    ledger_path: Path,
    prior_sources: tuple[PermutationSourceArtifact, ...] = (),
    *,
    sandbox: SandboxExecutor,
    resume_state: LLaMEASearchState[PermutationSourceArtifact] | None = None,
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Generate proposals and run the LLaMEA acceptance loop."""
    fingerprints: dict[str, str] = {}
    behavior_notes: dict[str, str] = {}
    first_behavior: dict[str, str] = {}
    references = {
        item.artifact_sha256: item for item in (search_initial, *prior_sources)
    }
    reference_digests: dict[str, str] = {}
    resume_state = _prepare_resume_state(
        resume_state, ledger_path, fingerprints, first_behavior, behavior_notes
    )

    def parse_proposal(text: str) -> PermutationSourceArtifact:
        return PermutationSourceArtifact.create(text)

    def reference_digest(key: str) -> str | None:
        if (
            key in references
            and key not in reference_digests
            and key not in fingerprints
        ):
            try:
                reference_digests[key] = behavior_profile(
                    references[key], sandbox, config.sandbox
                )[0]
            except (SandboxUnavailable, ValueError):
                # A failed optional probe does not invalidate the proposal.
                return None
        return fingerprints.get(key, reference_digests.get(key))

    def describe(candidate: object) -> str | tuple[str, str]:
        if not isinstance(candidate, PermutationSourceArtifact):
            return ""
        digest, behavior_note = _profile_for_description(
            candidate,
            sandbox=sandbox,
            policy=config.sandbox,
            retries=config.search.evaluation_retries,
            progress_path=run.directory / "evaluation-progress.jsonl",
            fingerprints=fingerprints,
            first_behavior=first_behavior,
            behavior_notes=behavior_notes,
        )
        context = generator.active_context
        description = (
            _describe_matches(context, digest, behavior_note, reference_digest)
            if digest is not None
            else behavior_note
        )
        return (description, digest) if digest is not None else description

    generation = replace(config.generation, ledger_path=str(ledger_path))
    generator = build_configured_generator(
        config,
        build_provider_factories(generation, provider_factories),
        generation_config=generation,
        prior_sources=prior_sources,
        parse=parse_proposal,
        describe=describe,
    )
    checkpoint_writer = LLaMEACheckpointWriter(
        run,
        config.search.iterations,
        config.search.summary_every,
        evaluator=evaluator,
        generator=generator,
        ledger_path=ledger_path,
    )
    feedback_factory = build_feedback_factory(config, evaluator)
    try:
        result = run_llamea(
            search_initial,
            config.search,
            generate=cast(Generate[PermutationSourceArtifact], generator),
            generate_with_feedback=cast(
                GenerateWithFeedback[PermutationSourceArtifact],
                generator.generate_with_feedback,
            ),
            generate_with_context=cast(
                GenerateWithContext[PermutationSourceArtifact],
                generator.generate_with_context,
            ),
            strategy_seed=config.seed,
            feedback_factory=feedback_factory,
            evaluate_cohort=evaluator,
            candidate_fingerprint=lambda item: item.artifact_sha256,
            checkpoint_observer=checkpoint_writer,
            resume_state=resume_state,
            prior_candidates=tuple(
                (f"llamea:prior:{i:04}", source.artifact_sha256)
                for i, source in enumerate(prior_sources, start=1)
            ),
        )
    finally:
        try:
            checkpoint_writer.finalize()
        finally:
            getattr(evaluator, "close", lambda: None)()
    first_seen: dict[str, int] = {}
    diagnostics = []
    for index, proposal in enumerate(result.proposals, start=1):
        digest = fingerprints.get(
            proposal.artifact_sha256,
            f"unknown-{proposal.artifact_sha256}",
        )
        match = first_seen.get(digest)
        diagnostics.append(
            {
                "iteration": index,
                "artifact_sha256": proposal.artifact_sha256,
                "behavior_sha256": digest,
                "behavior": (
                    f"Synthetic behavior matches proposal {match}."
                    if match is not None
                    else behavior_notes.get(proposal.artifact_sha256, "")
                ),
                "matches_iteration": match,
            }
        )
        first_seen.setdefault(digest, index)
    run.artifacts.replace(
        "results",
        "behavior-fingerprints.json",
        json_bytes({"schema": "llamea-behavior-v2", "proposals": diagnostics}),
    )
    candidate_pairs = _accepted_candidates(result)
    ranking = evaluator.rank_candidates(tuple(item[0] for item in candidate_pairs))
    return replace(
        result,
        historical_selection_ranking=ranking,
        historical_selection_candidates=candidate_pairs,
    )


def _restore_profile_observations(
    state: LLaMEASearchState[PermutationSourceArtifact],
    fingerprints: dict[str, str],
    first_behavior: dict[str, str],
    behavior_notes: dict[str, str],
) -> None:
    notes = (state.generation_state or {}).get("proposal_notes", ())
    if not isinstance(notes, (list, tuple)):
        return
    for candidate, note in zip(state.proposals, notes):
        if not isinstance(note, Mapping):
            continue
        key = candidate.artifact_sha256
        digest = note.get("behavior_sha256")
        if isinstance(digest, str):
            fingerprints[key] = digest
            first_behavior.setdefault(digest, key)
        behavior = note.get("behavior")
        if isinstance(behavior, str):
            behavior_notes[key] = behavior


def _prepare_resume_state(
    state: LLaMEASearchState[PermutationSourceArtifact] | None,
    ledger_path: Path,
    fingerprints: dict[str, str],
    first_behavior: dict[str, str],
    behavior_notes: dict[str, str],
) -> LLaMEASearchState[PermutationSourceArtifact] | None:
    if state is None:
        return None
    restored = _advance_request_ordinal_from_ledger(state, ledger_path)
    _restore_profile_observations(
        restored, fingerprints, first_behavior, behavior_notes
    )
    return restored


def _advance_request_ordinal_from_ledger(
    state: LLaMEASearchState[PermutationSourceArtifact], ledger_path: Path
) -> LLaMEASearchState[PermutationSourceArtifact]:
    """Do not reuse a request ID whose durable call outlived its checkpoint."""
    import json

    generation = state.generation_state
    if not isinstance(generation, Mapping) or not ledger_path.is_file():
        return state
    prefix = generation.get("request_id_prefix")
    if not isinstance(prefix, str):
        return state
    ordinal_value = generation.get("ordinal", 0)
    ordinal = ordinal_value if type(ordinal_value) is int else 0
    with ledger_path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = event.get("payload", {})
            request_id = (
                payload.get("request_id") if isinstance(payload, dict) else None
            )
            if (
                event.get("event_type") == "llm.request"
                and isinstance(request_id, str)
                and request_id.startswith(prefix + "-")
            ):
                suffix = request_id[len(prefix) + 1 :]
                if suffix.isdecimal():
                    ordinal = max(ordinal, int(suffix) + 1)
    if ordinal == generation.get("ordinal"):
        return state
    return replace(state, generation_state={**generation, "ordinal": ordinal})


def _profile_candidate(
    candidate: PermutationSourceArtifact,
    sandbox: SandboxExecutor,
    policy: SandboxPolicy,
    retries: int | None,
    progress_path: Path | None = None,
) -> tuple[str, str]:
    """Retry transient probe transport failures without another LLM request."""
    import time

    from mohh.search.llamea.evaluation_progress import record_progress_event

    attempt = 0
    while True:
        try:
            return behavior_profile(candidate, sandbox, policy)
        except SandboxUnavailable as error:
            if "isolated execution timed out" in str(error):
                raise ProbeFailure(
                    "ProbeTimeout", "sandbox execution timed out"
                ) from error
            if not error.retryable:
                raise ValueError("synthetic operator probe failed") from error
            attempt += 1
            if retries is not None and attempt > retries:
                raise
            record_progress_event(
                progress_path,
                candidate_id=candidate.artifact_sha256,
                instance_id="",
                status="retry",
                error=type(error).__name__,
                retry_number=attempt,
                candidate_ids=(candidate.artifact_sha256,),
                retry_stage="behavior-profile",
            )
            if retries is None:
                time.sleep(min(60.0, float(2 ** min(attempt - 1, 6))))


def _accepted_candidates(
    result: LLaMEAResult[PermutationSourceArtifact],
) -> tuple[tuple[str, PermutationSourceArtifact], ...]:
    """Return unique accepted incumbents in their search order."""
    checkpoint = result.checkpoint_state
    if checkpoint is None:
        raise ValueError("LLaMEA result is missing its evaluator checkpoint")
    candidates = [("llamea:initial", checkpoint.initial_candidate)]
    candidates.extend(
        (f"llamea:proposal:{index}", proposal)
        for index, (proposal, accepted) in enumerate(
            zip(result.proposals, result.accepted, strict=True), start=1
        )
        if accepted
    )
    unique: list[tuple[str, PermutationSourceArtifact]] = []
    seen: set[str] = set()
    for candidate_id, candidate in candidates:
        if not isinstance(candidate, PermutationSourceArtifact):
            raise ValueError("LLaMEA accepted candidate is missing its artifact")
        if candidate.artifact_sha256 not in seen:
            seen.add(candidate.artifact_sha256)
            unique.append((candidate_id, candidate))
    return tuple(unique)


def _recent_llm_attempts(
    run: ExperimentRun,
    offset: int,
    ledger_path: Path | None = None,
    request_tokens: dict[str, int] | None = None,
) -> tuple[list[dict[str, object]], int]:
    """Consume complete ledger lines once, including retries since the last boundary."""
    import json

    attempts = []
    prompt_tokens = request_tokens if request_tokens is not None else {}
    try:
        with (ledger_path or run.directory / "llm" / "events.jsonl").open(
            "rb"
        ) as stream:
            stream.seek(offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                offset = stream.tell()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and isinstance(event.get("payload"), dict):
                    payload = event["payload"]
                    if event.get("event_type") == "llm.request":
                        prompt = payload.get("prompt")
                        if isinstance(prompt, str):
                            from mohh.search.llamea.prompt import token_count

                            prompt_tokens[str(payload.get("request_id"))] = token_count(
                                prompt
                            )
                    elif event.get("event_type") == "llm.attempt":
                        attempts.append(
                            {
                                **payload,
                                "estimated_prompt_tokens": prompt_tokens.get(
                                    str(payload.get("request_id"))
                                ),
                            }
                        )
    except OSError:
        pass
    return attempts, offset


def _next_checkpoint_sequence(directory: Path) -> int:
    """Continue after immutable checkpoints already present in a resumed run."""
    sequences = []
    for path in directory.glob("checkpoint-*.json"):
        value = path.stem.removeprefix("checkpoint-")
        if value.isdecimal():
            sequences.append(int(value))
    return max(sequences, default=-1) + 1


class LLaMEACheckpointWriter:
    """Persist each completed LLaMEA boundary with a stable sequence number."""

    def __init__(
        self,
        run: ExperimentRun,
        target_iterations: int,
        summary_every: int = 0,
        *,
        evaluator: object | None = None,
        generator: LlmProposalGenerator,
        ledger_path: Path,
    ) -> None:
        from mohh.core.costs import CostTracker

        self._run = run
        self._target_iterations = target_iterations
        self._summary_every = summary_every
        from mohh.infrastructure.checkpoints.llamea_delta import CheckpointSeries

        self._series = CheckpointSeries()
        self._sequence = _next_checkpoint_sequence(run.directory / "checkpoints")
        self._summarized: set[int] = set()
        self._costs = CostTracker(run.directory)
        self._ledger_offset = 0
        self._request_tokens: dict[str, int] = {}
        self._ledger_path = ledger_path
        self._last_completed = -1
        self._last_incumbent_id: str | None = None
        self._evaluator = evaluator
        self._generator = generator
        self._usage: dict[str, dict[str, float]] = {}
        self._pending_attempts: list[dict[str, object]] = []
        self._llm_totals: dict[str, int | None] = {
            "llm_calls": 0,
            "llm_input_tokens": 0,
            "llm_output_tokens": 0,
            "llm_thinking_tokens": None,
        }
        self._last_state: LLaMEASearchState[PermutationSourceArtifact] | None = None
        self._last_objective_evaluations = 0

    def finalize(self) -> None:
        """Persist final cost and retry accounting, including failed attempts."""
        refresh = getattr(self._evaluator, "refresh_progress_snapshot", None)
        if callable(refresh):
            refresh(final=True)
        self._collect_usage()
        if self._pending_attempts:
            self._costs.record_llm_tokens(
                max(0, self._last_completed), self._pending_attempts
            )
            self._pending_attempts.clear()
        self._write_cost_summary()
        if self._last_state is not None:
            completed = self._last_state.completed_iterations
            if completed not in self._summarized:
                self._summarized.add(completed)
                persist_search_summary(
                    self._run,
                    self._last_state,
                    target_iterations=self._target_iterations,
                    latest_ranks=self._latest_ranks(),
                )
        self._run.artifacts.replace(
            "results",
            "retry-and-token-summary.json",
            json_bytes(
                _retry_and_token_summary(
                    self._ledger_path,
                    self._run,
                    self._last_state,
                    self._target_iterations,
                )
            ),
        )
        if self._usage:
            self._run.artifacts.replace(
                "results", "strategy-usage.json", json_bytes(self._usage)
            )

    def _latest_ranks(self) -> Mapping[str, float] | None:
        snapshot = getattr(self._evaluator, "ranking_snapshot", None)
        return snapshot.fitness if snapshot is not None else None

    def _write_cost_summary(self) -> None:
        """Keep costs.json cumulative, including attempts from earlier boundaries."""
        self._costs.write_summary(
            llm_totals=self._llm_totals
        )

    def _collect_usage(self) -> None:
        attempts, self._ledger_offset = _recent_llm_attempts(
            self._run,
            self._ledger_offset,
            self._ledger_path,
            self._request_tokens,
        )
        self._pending_attempts.extend(attempts)
        if not attempts:
            return
        self._llm_totals["llm_calls"] = int(self._llm_totals["llm_calls"] or 0) + len(
            attempts
        )
        self._llm_totals["llm_input_tokens"] = int(
            self._llm_totals["llm_input_tokens"] or 0
        ) + sum(int(cast(int, item.get("input_tokens") or 0)) for item in attempts)
        self._llm_totals["llm_output_tokens"] = int(
            self._llm_totals["llm_output_tokens"] or 0
        ) + sum(int(cast(int, item.get("output_tokens") or 0)) for item in attempts)
        thinking = [
            cast(int, item["thinking_tokens"])
            for item in attempts
            if isinstance(item.get("thinking_tokens"), int)
            and not isinstance(item.get("thinking_tokens"), bool)
        ]
        if thinking:
            self._llm_totals["llm_thinking_tokens"] = int(
                self._llm_totals["llm_thinking_tokens"] or 0
            ) + sum(thinking)
        totals = self._usage.setdefault(self._generator.last_strategy, {})
        for attempt in attempts:
            totals["requests"] = totals.get("requests", 0) + 1
            for key in (
                "input_tokens",
                "output_tokens",
                "latency_ms",
                "estimated_prompt_tokens",
            ):
                value = (
                    attempt.get("estimated_prompt_tokens")
                    if key == "estimated_prompt_tokens"
                    else attempt.get(key)
                )
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + value
                    totals[key + "_samples"] = totals.get(key + "_samples", 0) + 1

    def __call__(self, state: LLaMEASearchState[PermutationSourceArtifact]) -> None:
        self._last_state = state
        persist_state_sources(self._run, state, start=self._last_completed + 1)
        extra_fields: dict[str, object] = {}
        previous_incumbent_id = self._last_incumbent_id
        refresh = getattr(self._evaluator, "refresh_progress_snapshot", None)
        if callable(refresh):
            refresh()
        progress_totals = getattr(self._evaluator, "progress_totals", {})
        completed = state.completed_iterations
        content = checkpoint_bytes(
            self._run.experiment_id,
            state,
            self._series,
            final=completed == self._target_iterations,
        )
        checkpoint_name = f"checkpoint-{self._sequence:06d}.json"
        self._sequence += 1
        self._run.write_artifact("checkpoints", checkpoint_name, content)
        generation_state = state.generation_state or {}
        try:
            self._run.artifacts.replace(
                "checkpoints",
                f"{checkpoint_name.removesuffix('.json')}.meta",
                json_bytes(
                    {
                        "schema": "llamea-checkpoint-metadata-1",
                        "checkpoint": checkpoint_name,
                        "search_generation": completed,
                        "operator_count": len(state.proposals),
                        "request_ordinal": generation_state.get("ordinal"),
                        "operator_sha256": (
                            state.proposals[-1].source_sha256
                            if state.proposals
                            else state.initial_candidate.source_sha256
                        ),
                    }
                ),
            )
        except OSError:
            # A diagnostic sidecar must never invalidate the already-written checkpoint.
            pass
        if (
            self._summary_every
            and completed not in self._summarized
            and (
                completed == 0
                or completed % self._summary_every == 0
                or completed == self._target_iterations
            )
        ):
            self._summarized.add(completed)
            persist_search_summary(
                self._run,
                state,
                target_iterations=self._target_iterations,
                latest_ranks=self._latest_ranks(),
            )
        self._collect_usage()
        if completed != self._last_completed:
            self._last_completed = completed
            attempts, self._pending_attempts = self._pending_attempts, []
            objective_total = 0
            if isinstance(progress_totals, Mapping):
                objective_total = int(progress_totals.get("objective_evaluations") or 0)
            objective_evaluations = max(
                0, objective_total - self._last_objective_evaluations
            )
            self._last_objective_evaluations = objective_total
            self._costs.record_llm_tokens(
                completed,
                attempts,
                objective_evaluations=objective_evaluations,
                note=(
                    f"incumbent={state.incumbent_id} "
                    f"accepted={state.accepted[-1] if state.accepted else '-'}"
                ),
            )
            self._write_cost_summary()
            extra_fields.update(
                {
                    "llm_attempts": len(attempts),
                    "objective_evaluations": objective_evaluations,
                    "incumbent": state.incumbent_id,
                }
            )
        if isinstance(progress_totals, Mapping):
            extra_fields.update(
                {
                    "evaluation_retries": progress_totals.get("evaluation_retries", 0),
                    "behavior_profile_retries": progress_totals.get(
                        "behavior_profile_retries", 0
                    ),
                }
            )
        write_progress_status(
            self._run,
            state,
            target_iterations=self._target_iterations,
            ranking_snapshot=getattr(self._evaluator, "ranking_snapshot", None),
            previous_incumbent_id=previous_incumbent_id,
            extra_fields=extra_fields,
            operator_progress=getattr(self._evaluator, "operator_progress", None),
        )
        self._last_incumbent_id = state.incumbent_id
        self._run.publish_status(
            "running",
            {
                "completed_iterations": getattr(state, "completed_iterations"),
                "target_iterations": self._target_iterations,
            },
        )


def _retry_and_token_summary(
    ledger_path: Path,
    run: ExperimentRun,
    state: LLaMEASearchState[PermutationSourceArtifact] | None,
    target_iterations: int,
) -> dict[str, object]:
    """Aggregate existing append-only logs once, at the run boundary."""
    requests, attempts, errors = _read_llm_usage(ledger_path)
    progress_events = _read_progress_log(run.directory / "evaluation-progress.jsonl")
    generation_failures = () if state is None else state.generation_failures
    evaluation_retries = [
        {
            "stage": event.get("retry_stage", "evaluation"),
            "retry_number": event.get("retry_number"),
            "cause": event.get("error"),
            "candidate_ids": event.get("candidate_ids", []),
            "timestamp": event.get("timestamp"),
        }
        for event in progress_events
        if event.get("status") == "retry"
    ]
    return {
        "schema": "llamea-retry-token-summary-1",
        "iterations_completed": 0 if state is None else state.completed_iterations,
        "target_iterations": target_iterations,
        "llm": _llm_usage_payload(requests, attempts, errors),
        "generation_failures": _generation_failure_payload(generation_failures),
        "evaluation": _evaluation_retry_payload(progress_events, evaluation_retries),
    }


def _read_llm_usage(
    ledger_path: Path,
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]], Counter[str]]:
    import json

    requests: dict[str, dict[str, object]] = {}
    attempts: list[dict[str, object]] = []
    errors: Counter[str] = Counter()
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = event.get("payload", {})
            if not isinstance(payload, dict):
                continue
            if event.get("event_type") == "llm.request":
                requests[str(payload.get("request_id"))] = payload
            elif event.get("event_type") == "llm.attempt":
                attempts.append(payload)
                error = payload.get("error")
                if isinstance(error, dict) and isinstance(error.get("code"), str):
                    errors[error["code"]] += 1
    return requests, attempts, errors


def _read_progress_log(path: Path) -> list[dict[str, object]]:
    import json

    events: list[dict[str, object]] = []
    if not path.exists():
        return events
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(event, dict)
            and event.get("schema") == "llamea-evaluation-progress-1"
        ):
            events.append(event)
    return events


def _llm_usage_payload(  # noqa: C901 - aggregates related ledger metrics once
    requests: dict[str, dict[str, object]],
    attempts: list[dict[str, object]],
    errors: Counter[str],
) -> dict[str, object]:
    import math

    from mohh.search.llamea.prompt import token_count

    token_budgets: Counter[str] = Counter()
    for request in requests.values():
        parameters = request.get("parameters")
        if isinstance(parameters, dict) and isinstance(
            parameters.get("max_tokens"), int
        ):
            token_budgets[str(parameters["max_tokens"])] += 1
    truncated_budgets: Counter[str] = Counter()
    for attempt in attempts:
        error = attempt.get("error")
        if not isinstance(error, dict) or error.get("code") != "LLM_TRUNCATED":
            continue
        request = requests.get(str(attempt.get("request_id")), {})
        parameters = request.get("parameters")
        if isinstance(parameters, dict):
            budget = parameters.get("max_tokens", parameters.get("num_predict"))
            if type(budget) is int:
                truncated_budgets[str(budget)] += 1
    prompt_tokens = sorted(
        token_count(prompt)
        for request in requests.values()
        if isinstance((prompt := request.get("prompt")), str)
    )
    cost_totals: dict[str, int | float] = {}
    cost_reports = 0
    for attempt in attempts:
        cost = attempt.get("cost")
        if not isinstance(cost, dict):
            continue
        amount = cost.get("amount")
        currency = cost.get("currency")
        basis = cost.get("basis")
        if (
            isinstance(amount, (int, float))
            and not isinstance(amount, bool)
            and isinstance(currency, str)
            and isinstance(basis, str)
        ):
            key = f"{currency}:{basis}"
            cost_totals[key] = cost_totals.get(key, 0) + amount
            cost_reports += 1
    latencies = sorted(
        value
        for item in attempts
        if isinstance((value := item.get("latency_ms")), (int, float))
        and not isinstance(value, bool)
    )

    def percentile(fraction: float) -> float | None:
        if not latencies:
            return None
        return latencies[max(0, math.ceil(fraction * len(latencies)) - 1)]

    return {
        "requests": len(requests),
        "provider_attempts": len(attempts),
        "input_tokens_estimated": sum(prompt_tokens),
        "prompt_tokens_estimated": {
            "n": len(prompt_tokens),
            "p50": _nearest_rank(prompt_tokens, 0.50),
            "p90": _nearest_rank(prompt_tokens, 0.90),
            "max": max(prompt_tokens) if prompt_tokens else None,
        },
        "estimated_prompt_requests": sum(
            isinstance(request.get("prompt"), str) for request in requests.values()
        ),
        "provider_retries": sum(
            max(0, value)
            for item in attempts
            if type(value := item.get("ordinal")) is int
        ),
        "input_tokens_reported": _numeric_total(attempts, "input_tokens"),
        "output_tokens_reported": _numeric_total(attempts, "output_tokens"),
        "input_token_reports": sum(
            item.get("input_tokens") is not None for item in attempts
        ),
        "output_token_reports": sum(
            item.get("output_tokens") is not None for item in attempts
        ),
        "latency_ms_reported": _numeric_total(attempts, "latency_ms"),
        "latency_ms_p50": percentile(0.50),
        "latency_ms_p90": percentile(0.90),
        "latency_ms_max": max(latencies) if latencies else None,
        "truncated_attempts": sum(_is_truncated(item) for item in attempts),
        "truncated_attempts_by_output_budget": dict(sorted(truncated_budgets.items())),
        "truncated_attempts_without_reported_usage": sum(
            _is_truncated(item)
            and item.get("input_tokens") is None
            and item.get("output_tokens") is None
            for item in attempts
        ),
        "cost_reports": cost_reports,
        "cost_totals_by_currency_and_basis": dict(sorted(cost_totals.items())),
        "errors_by_code": dict(sorted(errors.items())),
        "max_tokens_by_request": dict(sorted(token_budgets.items())),
    }


def _is_truncated(item: dict[str, object]) -> bool:
    error = item.get("error")
    return isinstance(error, dict) and error.get("code") == "LLM_TRUNCATED"


def _numeric_total(attempts: list[dict[str, object]], field: str) -> float:
    return sum(
        value
        for item in attempts
        if isinstance((value := item.get(field)), (int, float))
        and not isinstance(value, bool)
    )


def _generation_failure_payload(
    failures: tuple[ProposalGenerationFailure, ...],
) -> dict[str, object]:
    from collections import Counter

    by_failure = Counter(f"{item.stage}:{item.cause_type}" for item in failures)
    return {
        "total": len(failures),
        "by_stage_and_cause": dict(sorted(by_failure.items())),
        "truncations": sum(item.cause_type == "LLM_TRUNCATED" for item in failures),
    }


def _evaluation_retry_payload(
    events: list[dict[str, object]], retries: list[dict[str, object]]
) -> dict[str, object]:
    from collections import Counter

    durations = sorted(
        value
        for event in events
        if event.get("status") in ("completed", "failed")
        and event.get("elapsed_scope", "cell") == "cell"
        and isinstance((value := event.get("elapsed_seconds")), (int, float))
        and not isinstance(value, bool)
    )
    by_error = Counter(
        str(event["error"])
        for event in events
        if event.get("status") == "failed" and event.get("error")
    )
    return {
        "cell_attempts": sum(event.get("status") == "started" for event in events),
        "cell_failures": sum(event.get("status") == "failed" for event in events),
        "cell_durations_seconds": {
            "n": len(durations),
            "p50": _nearest_rank(durations, 0.50),
            "p90": _nearest_rank(durations, 0.90),
            "max": max(durations) if durations else None,
        },
        "failures_by_cause": dict(sorted(by_error.items())),
        "retry_events": retries,
        "retries_by_stage": dict(
            sorted(
                Counter(
                    str(item.get("stage", "evaluation")) for item in retries
                ).items()
            )
        ),
    }


def _nearest_rank(values: Sequence[int | float], fraction: float) -> int | float | None:
    import math

    if not values:
        return None
    return values[max(0, math.ceil(fraction * len(values)) - 1)]
