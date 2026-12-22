"""Search execution helpers for a configured LLaMEA experiment."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
from mohh.search.llamea.evaluation import PermutationCohortEvaluator
from mohh.search.llamea.models import LLaMEAResult
from mohh.search.llamea.priors import PriorCandidate, screen_prior_candidates
from mohh.search.llamea.provider import LlmProposalGenerator
from mohh.search.llamea.search import run_llamea
from mohh.search.llamea.state import LLaMEASearchState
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
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Generate proposals and run the LLaMEA acceptance loop."""
    fingerprints: dict[str, str] = {}
    behavior_notes: dict[str, str] = {}
    first_behavior: dict[str, str] = {}
    latest_behavior_note = ""
    references = {
        item.artifact_sha256: item for item in (search_initial, *prior_sources)
    }
    reference_digests: dict[str, str] = {}

    def parse_proposal(text: str) -> PermutationSourceArtifact:
        nonlocal latest_behavior_note
        candidate = PermutationSourceArtifact.create(text)
        key = candidate.artifact_sha256
        if key not in fingerprints:
            digest, observation = _profile_candidate(
                candidate,
                sandbox,
                config.sandbox,
                config.search.generation_retries,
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
            latest_behavior_note = observation
        else:
            latest_behavior_note = (
                "The source artifact was proposed earlier; its synthetic probe "
                "behavior is unchanged."
            )
        return candidate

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
        digest = fingerprints[candidate.artifact_sha256]
        context = generator.active_context
        return _describe_matches(
            context, digest, latest_behavior_note, reference_digest
        ), digest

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
            prior_candidates=tuple(
                (f"llamea:prior:{i:04}", source.artifact_sha256)
                for i, source in enumerate(prior_sources, start=1)
            ),
        )
    finally:
        checkpoint_writer.finalize()
    first_seen: dict[str, int] = {}
    diagnostics = []
    for index, proposal in enumerate(result.proposals, start=1):
        digest = fingerprints[proposal.artifact_sha256]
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
    run.write_artifact(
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


def _profile_candidate(
    candidate: PermutationSourceArtifact,
    sandbox: SandboxExecutor,
    policy: SandboxPolicy,
    retries: int,
) -> tuple[str, str]:
    """Retry sandbox infrastructure failures for the same source, without LLM."""
    for attempt in range(retries + 1):
        try:
            return behavior_profile(candidate, sandbox, policy)
        except SandboxUnavailable:
            if attempt == retries:
                raise
    raise AssertionError("sandbox retry loop must return or raise")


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
    run: ExperimentRun, offset: int, ledger_path: Path | None = None
) -> tuple[list[dict[str, object]], int]:
    """Consume complete ledger lines once, including retries since the last boundary."""
    import json

    attempts = []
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
                if (
                    isinstance(event, dict)
                    and event.get("event_type") == "llm.attempt"
                    and isinstance(event.get("payload"), dict)
                ):
                    attempts.append(event["payload"])
    except OSError:
        pass
    return attempts, offset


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
        self._sequence = 0
        self._summarized: set[int] = set()
        self._costs = CostTracker(run.directory)
        self._ledger_offset = 0
        self._ledger_path = ledger_path
        self._last_completed = -1
        self._last_incumbent_id: str | None = None
        self._evaluator = evaluator
        self._generator = generator
        self._usage: dict[str, dict[str, float]] = {}
        self._pending_attempts: list[dict[str, object]] = []

    def finalize(self) -> None:
        """Write the full cost summary once, after the search ends."""
        refresh = getattr(self._evaluator, "refresh_progress_snapshot", None)
        if callable(refresh):
            refresh(final=True)
        self._costs.write_summary()
        if self._usage:
            self._run.write_artifact(
                "results", "strategy-usage.json", json_bytes(self._usage)
            )

    def _collect_usage(self) -> None:
        attempts, self._ledger_offset = _recent_llm_attempts(
            self._run, self._ledger_offset, self._ledger_path
        )
        self._pending_attempts.extend(attempts)
        if not attempts:
            return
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
                    self._generator.last_prompt_tokens
                    if key == "estimated_prompt_tokens"
                    else attempt.get(key)
                )
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + value
                    totals[key + "_samples"] = totals.get(key + "_samples", 0) + 1

    def __call__(self, state: LLaMEASearchState[PermutationSourceArtifact]) -> None:
        persist_state_sources(self._run, state, start=self._last_completed + 1)
        extra_fields: dict[str, object] = {}
        previous_incumbent_id = self._last_incumbent_id
        refresh = getattr(self._evaluator, "refresh_progress_snapshot", None)
        if callable(refresh):
            refresh()
        content = checkpoint_bytes(
            self._run.experiment_id,
            state,
            self._series,
            final=state.completed_iterations == self._target_iterations,
        )
        checkpoint_name = f"checkpoint-{self._sequence:06d}.json"
        self._sequence += 1
        self._run.write_artifact("checkpoints", checkpoint_name, content)
        completed = getattr(state, "completed_iterations")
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
                self._run, state, target_iterations=self._target_iterations
            )
        self._collect_usage()
        if completed != self._last_completed:
            self._last_completed = completed
            attempts, self._pending_attempts = self._pending_attempts, []
            evaluations = getattr(state, "evaluator_state", None) or {}
            objective_evaluations = 0
            if isinstance(evaluations, Mapping):
                objective_evaluations = int(
                    evaluations.get("objective_evaluations") or 0
                )
            self._costs.record_llm_tokens(
                completed,
                attempts,
                objective_evaluations=objective_evaluations,
                note=(
                    f"incumbent={state.incumbent_id} "
                    f"accepted={state.accepted[-1] if state.accepted else '-'}"
                ),
            )
            extra_fields.update(
                {
                    "llm_attempts": len(attempts),
                    "objective_evaluations": objective_evaluations,
                    "incumbent": state.incumbent_id,
                }
            )
        write_progress_status(
            self._run,
            state,
            target_iterations=self._target_iterations,
            ranking_snapshot=getattr(self._evaluator, "ranking_snapshot", None),
            previous_incumbent_id=previous_incumbent_id,
            extra_fields=extra_fields,
        )
        self._last_incumbent_id = state.incumbent_id
        self._run.publish_status(
            "running",
            {
                "completed_iterations": getattr(state, "completed_iterations"),
                "target_iterations": self._target_iterations,
            },
        )
