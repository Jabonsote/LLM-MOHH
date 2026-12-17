"""Problem and evaluation context for configured LLaMEA experiments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mohh.configuration.llamea import LLaMEAExperimentConfig
from mohh.core.identity import config_id
from mohh.evaluation import EvaluationContext
from mohh.experiments.moea_runner import ConfiguredMoeaRunner
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import SandboxExecutor
from mohh.infrastructure.sandboxed_permutation import (
    sandboxed_permutation_crossover,
)
from mohh.operators.permutation import PairOperator
from mohh.problems.contracts import Problem
from mohh.problems.registry import ProblemRegistry, default_problem_registry
from mohh.search.llamea.evaluation import PermutationCohortEvaluator


def resolve_problems(
    config: LLaMEAExperimentConfig,
    registry: ProblemRegistry | None,
) -> dict[str, Problem]:
    """Build configured problem instances from the selected registry."""
    selected = registry if registry is not None else default_problem_registry()
    return {
        item.instance_id: selected.build(
            item.problem.name, **dict(item.problem.parameters or {})
        )
        for item in config.selected_instances
    }


def validate_permutation_problems(problems: Mapping[str, object]) -> None:
    """Reject problems that do not use the supported permutation representation."""
    incompatible = tuple(
        name
        for name, problem in problems.items()
        if getattr(problem, "representation", None) != "permutation"
    )
    if incompatible:
        raise ValueError(
            "LLaMEA permutation search received incompatible problems: "
            + ", ".join(incompatible)
        )


def instance_identities(
    config: LLaMEAExperimentConfig,
    problems: Mapping[str, Problem],
) -> list[dict[str, Any]]:
    """Create stable provenance records for each resolved problem instance."""
    identities: list[dict[str, Any]] = []
    configured = {item.instance_id: item.problem for item in config.selected_instances}
    for instance_id, problem in problems.items():
        configured_problem = configured[instance_id]
        content_hash = getattr(problem, "content_sha256", None)
        if not _is_sha256(content_hash):
            content_hash = None
        identity_payload: dict[str, Any] = {
            "instance_id": instance_id,
            "problem_component": {
                "name": configured_problem.name,
                "parameters": _thaw_json(configured_problem.parameters or {}),
            },
            "content_sha256": content_hash,
            "problem_type": f"{type(problem).__module__}.{type(problem).__qualname__}",
            "n_var": getattr(problem, "n_var", None),
            "n_obj": getattr(problem, "n_obj", None),
        }
        identities.append(
            {
                **identity_payload,
                "identity_sha256": config_id(identity_payload),
                "identity_basis": (
                    "content_and_component"
                    if content_hash is not None
                    else "component_and_problem_shape"
                ),
            }
        )
    return identities


def evaluation_context(config: LLaMEAExperimentConfig) -> EvaluationContext:
    """Build the evaluation identity and budget context from experiment config."""
    budget = config.moea.parameters or {}
    budget_id = "moea-config:" + config_id(
        {"name": config.moea.name, "parameters": _thaw_json(budget)}
    )
    return EvaluationContext(
        context_id=f"{config.dataset_split}:{config.context_id}",
        instance_ids=tuple(item.instance_id for item in config.selected_instances),
        moea_id=config.moea.name,
        seed=config.seed,
        budget_id=budget_id,
    )


def build_permutation_evaluator(
    config: LLaMEAExperimentConfig,
    problems: Mapping[str, Problem],
    context: EvaluationContext,
    runner: ConfiguredMoeaRunner,
    sandbox: SandboxExecutor,
    progress_path: str | None = None,
) -> PermutationCohortEvaluator[PermutationSourceArtifact]:
    """Compose the source parser and shared evaluator for permutation operators."""
    from mohh.search.llamea.evaluation import permutation_cohort_evaluator

    def parse(candidate: PermutationSourceArtifact) -> PairOperator:
        return sandboxed_permutation_crossover(
            candidate.source,
            sandbox,
            config.sandbox,
            function_name=candidate.function_name,
        )

    return permutation_cohort_evaluator(
        parse,
        problems,
        context,
        runner,
        config.search.workers,
        evaluation_cache=config.evaluation_cache,
        progress_path=progress_path,
    )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thaw_json(item) for item in value]
    return value
