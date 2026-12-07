"""Configured, persisted LLaMEA experiment use case."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mohh.configuration_llamea import LLaMEAExperimentConfig
from mohh.experiments.llamea_experiment_search import (
    build_search_evaluator,
    run_search,
    screen_prior_sources,
)
from mohh.experiments.llamea_experiment_setup import (
    ledger_path,
    prepare_llamea_run,
)
from mohh.experiments.llamea_generation import ProviderFactories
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
    persist_configured_provenance,
    persist_llm_ledger,
    persist_operator,
    persist_result,
)
from mohh.experiments.llamea_resume import persist_resume_lineage
from mohh.experiments.store import ExperimentRun
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import BubblewrapSandbox
from mohh.moea.registry import MoeaRegistry
from mohh.problems.registry import ProblemRegistry
from mohh.search.llamea.errors import LLaMEAEvaluationError
from mohh.search.llamea.models import LLaMEAResult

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
    resume_from: Path | None = None,
) -> LLaMEAResult[PermutationSourceArtifact]:
    """Resolve configured components and run a source-only sandboxed search."""
    setup = prepare_llamea_run(
        config,
        configuration_directory=configuration_directory,
        output_root=output_root,
        problem_registry=problem_registry,
        provenance=provenance,
        resume_from=resume_from,
    )
    run = setup.run
    ledger_path_value: Path | None = None
    experiment_stage = "setup"
    try:
        _persist_resume_lineage(run, setup.source_run)
        persist_configured_provenance(run, config, setup.effective_provenance)
        persist_operator(run, setup.initial_source)
        for source in setup.prior_sources:
            persist_operator(run, source)
        run.publish_status("running", {"dataset_split": config.dataset_split})
        if sandbox is not None and not isinstance(sandbox, BubblewrapSandbox):
            raise TypeError("generated source requires the Bubblewrap sandbox")
        active_sandbox = sandbox if sandbox is not None else BubblewrapSandbox()
        evaluator = build_search_evaluator(
            config, setup.problems, moea_registry, active_sandbox
        )
        search_initial = setup.initial_source
        if setup.prior_sources:
            experiment_stage = "prior-screening"
            search_initial = screen_prior_sources(
                run, setup.initial_source, setup.prior_sources, evaluator
            )
        experiment_stage = "search"
        ledger_path_value = ledger_path(
            config.generation.ledger_path,
            run.directory,
        )
        result = run_search(
            run,
            config,
            evaluator,
            search_initial,
            provider_factories,
            ledger_path_value,
        )
        persist_operator(run, result.incumbent)
        persist_result(run, result)
        persist_llm_ledger(run, ledger_path_value)
        run.publish_status(
            "completed",
            {
                "completed_iterations": result.iterations,
                "incumbent_sha256": result.incumbent.artifact_sha256,
            },
        )
        run.verify()
        return result
    except KeyboardInterrupt as error:
        persist_llm_ledger(run, ledger_path_value)
        run.publish_status(
            "interrupted",
            {
                "error_type": type(error).__name__,
                "experiment_stage": experiment_stage,
            },
        )
        raise
    except Exception as error:
        persist_llm_ledger(run, ledger_path_value)
        details: dict[str, object] = {
            "error_type": type(error).__name__,
            "experiment_stage": experiment_stage,
        }
        if isinstance(error, LLaMEAEvaluationError):
            details = {
                "candidate_ids": list(error.candidate_ids),
                "error_type": error.cause_type,
                "failure_stage": "evaluation",
                "experiment_stage": experiment_stage,
            }
        run.publish_status("failed", details)
        raise


def _persist_resume_lineage(run: ExperimentRun, source: ExperimentRun | None) -> None:
    if source is not None:
        persist_resume_lineage(run, source)
