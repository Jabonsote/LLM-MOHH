"""Resolve evaluator configurations and construct the declared cell matrix."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, cast

from mohh.evaluation.final import FinalEvaluationCell, FinalEvaluationPlan
from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments.final_run_config import FinalRunConfig, FrozenJson
from mohh.experiments.final_run_config_json import thaw_json
from mohh.experiments.final_run_setup_contracts import ResolvedFinalEvaluator
from mohh.moea.registry import MoeaRegistry


def resolve_final_evaluators(
    config: FinalRunConfig, registry: MoeaRegistry
) -> tuple[ResolvedFinalEvaluator, ...]:
    """Resolve effective MOEA settings and stable evaluation identities."""
    resolved = []
    budgets = tuple(sorted(item.evaluations for item in config.budgets))
    for definition in config.evaluators:
        capabilities = registry.capabilities(definition.evaluator_moea_id)
        if not capabilities.supports_checkpoints:
            raise ValueError(
                f"{definition.evaluator_moea_id} lacks final budget checkpoints"
            )
        parameters: dict[str, Any] = {
            key: thaw_json(value) for key, value in definition.parameters.items()
        }
        parameters["evaluation_budgets"] = budgets
        algorithm = registry.resolve_config(definition.evaluator_moea_id, parameters)
        settings = {
            "evaluator_moea_id": definition.evaluator_moea_id,
            "parameters": thaw_json(cast(FrozenJson, asdict(algorithm))),
            "mutation_id": definition.mutation_id,
            "mutation_probability": definition.mutation_probability,
            "crossover_probability": definition.crossover_probability,
        }
        planned = PlannedEvaluator(definition.evaluator_moea_id, settings)
        resolved.append(
            ResolvedFinalEvaluator(
                definition,
                algorithm,
                planned.evaluation_configuration_id,
                planned,
            )
        )
    return tuple(resolved)


def build_final_plan(
    config: FinalRunConfig,
    manifest: dict[str, Any],
    evaluators: tuple[ResolvedFinalEvaluator, ...],
) -> FinalEvaluationPlan:
    """Expand the declared design dimensions into its exact expected cells."""
    cells = []
    for candidate in config.candidates:
        for evaluator in evaluators:
            variation = evaluator.definition
            for instance_id in config.instance_ids:
                if not variation.applies_to(instance_id):
                    continue
                for repetition in config.repetitions:
                    for budget in config.budgets:
                        cells.append(
                            FinalEvaluationCell(
                                candidate_id=candidate.candidate_id,
                                method=candidate.method,
                                evaluator_moea_id=variation.evaluator_moea_id,
                                evaluation_configuration_id=evaluator.configuration_id,
                                instance_id=instance_id,
                                repetition_id=repetition.repetition,
                                budget_id=budget.budget_id,
                                operator_artifact_id=candidate.operator_artifact_id,
                                generator_moea_id=candidate.generator_moea_id,
                                generator_model_id=candidate.generator_model_id,
                                representative=candidate.representative,
                                mutation_id=variation.mutation_id,
                                crossover_probability=variation.crossover_probability,
                                mutation_probability=variation.mutation_probability,
                            )
                        )
    planned = tuple(item.planned for item in evaluators)
    hashes = {
        record["id"]: record["sha256"]
        for record in manifest["instances"]
        if record["id"] in config.instance_ids
    }
    return FinalEvaluationPlan(tuple(cells), planned, config.dataset_split, hashes)
