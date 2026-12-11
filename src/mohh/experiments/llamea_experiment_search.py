"""Search execution helpers for a configured LLaMEA experiment."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import cast

from mohh.configuration.llamea import LLaMEAExperimentConfig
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
)
from mohh.experiments.moea_runner import build_configured_moea_runner
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import SandboxExecutor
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
from mohh.search.llamea.search import run_llamea
from mohh.search.llamea.state import LLaMEASearchState


def build_search_evaluator(
    config: LLaMEAExperimentConfig,
    problems: dict[str, Problem],
    moea_registry: MoeaRegistry | None,
    sandbox: SandboxExecutor,
) -> PermutationCohortEvaluator[PermutationSourceArtifact]:
    """Compose the shared MOEA runner and sandboxed source parser."""
    runner = build_configured_moea_runner(config.moea, registry=moea_registry)
    runner.validate_instances(problems)
    context = evaluation_context(config)
    return build_permutation_evaluator(config, problems, context, runner, sandbox)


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


def run_search(
    run: ExperimentRun,
    config: LLaMEAExperimentConfig,
    evaluator: PermutationCohortEvaluator[PermutationSourceArtifact],
    search_initial: PermutationSourceArtifact,
    provider_factories: ProviderFactories | None,
    ledger_path: Path,
    prior_candidates: tuple[tuple[str, str], ...] = (),
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Generate proposals and run the LLaMEA acceptance loop."""
    generation = replace(config.generation, ledger_path=str(ledger_path))
    generator = build_configured_generator(
        config,
        build_provider_factories(generation, provider_factories),
        generation_config=generation,
    )
    checkpoint_writer = LLaMEACheckpointWriter(
        run, config.search.iterations, config.search.summary_every
    )
    feedback_factory = build_feedback_factory(config, evaluator)
    return run_llamea(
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
        prior_candidates=prior_candidates,
    )


class LLaMEACheckpointWriter:
    """Persist each completed LLaMEA boundary with a stable sequence number."""

    def __init__(
        self, run: ExperimentRun, target_iterations: int, summary_every: int = 0
    ) -> None:
        self._run = run
        self._target_iterations = target_iterations
        self._summary_every = summary_every
        self._sequence = 0
        self._summarized: set[int] = set()

    def __call__(self, state: LLaMEASearchState[PermutationSourceArtifact]) -> None:
        persist_state_sources(self._run, state)
        content = checkpoint_bytes(self._run.experiment_id, state)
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
        self._run.publish_status(
            "running",
            {
                "completed_iterations": getattr(state, "completed_iterations"),
                "target_iterations": self._target_iterations,
            },
        )
