"""Configured, persisted LLaMEA experiment use case."""

from __future__ import annotations

import platform
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from mohh.configuration_llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_context import (
    build_permutation_evaluator,
    evaluation_context,
    instance_identities,
    resolve_problems,
    validate_permutation_problems,
)
from mohh.experiments.llamea_generation import (
    ProviderFactories,
    build_configured_generator,
)
from mohh.experiments.llamea_generation import (
    build_feedback_factory as _feedback_factory,
)
from mohh.experiments.llamea_generation import (
    build_provider_factories as _provider_factories,
)
from mohh.experiments.llamea_generation import (
    render_permutation_prompt as _render_prompt,
)
from mohh.experiments.llamea_generation import (
    render_ranking_feedback as _render_ranking_feedback,
)
from mohh.experiments.llamea_persistence import (
    checkpoint_bytes,
    persist_configured_provenance,
    persist_llm_ledger,
    persist_operator,
    persist_result,
    persist_state_sources,
)
from mohh.experiments.moea_runner import (
    build_configured_moea_runner,
)
from mohh.experiments.store import ExperimentStore
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import BubblewrapSandbox
from mohh.moea.registry import MoeaRegistry
from mohh.problems.registry import ProblemRegistry
from mohh.search.llamea.contracts import Generate, GenerateWithFeedback
from mohh.search.llamea.models import LLaMEAResult
from mohh.search.llamea.search import run_llamea
from mohh.search.llamea.state import LLaMEASearchState

__all__ = [
    "run_llamea_experiment",
    "_provider_factories",
    "_render_prompt",
    "_render_ranking_feedback",
    "_feedback_factory",
]


def run_llamea_experiment(
    config: LLaMEAExperimentConfig,
    *,
    configuration_directory: Path,
    output_root: Path,
    problem_registry: ProblemRegistry | None = None,
    moea_registry: MoeaRegistry | None = None,
    provider_factories: ProviderFactories | None = None,
    sandbox: BubblewrapSandbox | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Resolve configured components and run a source-only sandboxed search."""
    if config.dataset_split not in {"train", "synthetic"}:
        raise ValueError("LLaMEA generation only accepts train or synthetic data")
    initial_source = PermutationSourceArtifact.create(
        config.read_initial_source(configuration_directory).decode("utf-8")
    )
    problems = resolve_problems(config, problem_registry)
    validate_permutation_problems(problems)
    resolved_configuration = config.to_mapping()
    resolved_configuration["initial_source_sha256"] = initial_source.source_sha256
    resolved_configuration["llm_ledger_policy"] = (
        "run-local" if config.generation.ledger_path is None else "configured-path"
    )
    effective_provenance = {
        **dict(provenance or {}),
        "framework": "LLM-MOHH",
        "python": platform.python_version(),
        "initial_source_sha256": initial_source.source_sha256,
        "llm_ledger_policy": resolved_configuration["llm_ledger_policy"],
        "instances": instance_identities(config, problems),
    }
    run = ExperimentStore(output_root).create_run(
        resolved_configuration, effective_provenance, config.seed
    )
    ledger_path: Path | None = None
    try:
        persist_configured_provenance(run, config, effective_provenance)
        persist_operator(run, initial_source)
        if sandbox is not None and not isinstance(sandbox, BubblewrapSandbox):
            raise TypeError("generated source requires the Bubblewrap sandbox")
        active_sandbox = sandbox if sandbox is not None else BubblewrapSandbox()
        runner = build_configured_moea_runner(config.moea, registry=moea_registry)
        runner.validate_instances(problems)
        context = evaluation_context(config)
        evaluator = build_permutation_evaluator(
            config, problems, context, runner, active_sandbox
        )
        ledger_path = _ledger_path(
            config.generation.ledger_path,
            run.directory,
        )
        generation = replace(config.generation, ledger_path=str(ledger_path))
        generator = build_configured_generator(
            config,
            _provider_factories(generation, provider_factories),
            generation_config=generation,
        )
        checkpoint_sequence = 0

        def persist_boundary(
            state: LLaMEASearchState[PermutationSourceArtifact],
        ) -> None:
            nonlocal checkpoint_sequence
            persist_state_sources(run, state)
            content = checkpoint_bytes(run.experiment_id, state)
            checkpoint_name = f"checkpoint-{checkpoint_sequence:06d}.json"
            checkpoint_sequence += 1
            run.write_artifact("checkpoints", checkpoint_name, content)
            run.publish_status(
                "running",
                {
                    "completed_iterations": getattr(state, "completed_iterations"),
                    "target_iterations": config.search.iterations,
                },
            )

        run.publish_status("running", {"dataset_split": config.dataset_split})
        feedback_factory = _feedback_factory(config, evaluator)
        result = run_llamea(
            initial_source,
            config.search,
            generate=cast(Generate[PermutationSourceArtifact], generator),
            generate_with_feedback=cast(
                GenerateWithFeedback[PermutationSourceArtifact],
                generator.generate_with_feedback,
            ),
            feedback_factory=feedback_factory,
            evaluate_cohort=evaluator,
            candidate_fingerprint=lambda item: item.artifact_sha256,
            checkpoint_observer=persist_boundary,
        )
        persist_operator(run, result.incumbent)
        persist_result(run, result)
        persist_llm_ledger(run, ledger_path)
        run.publish_status(
            "completed",
            {
                "completed_iterations": result.iterations,
                "incumbent_sha256": result.incumbent.artifact_sha256,
            },
        )
        run.verify()
        return result
    except Exception as error:
        persist_llm_ledger(run, ledger_path)
        run.publish_status("failed", {"error_type": type(error).__name__})
        raise


def _ledger_path(
    configured_path: str | None,
    run_directory: Path,
) -> Path:
    if configured_path is None:
        return run_directory / "llm" / "events.jsonl"
    path = Path(configured_path)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {".", ".."}:
        raise ValueError("LLM ledger path must be a filename stored in this run")
    if not path.name.strip():
        raise ValueError("LLM ledger path must be a filename stored in this run")
    return run_directory / "llm" / path.name
