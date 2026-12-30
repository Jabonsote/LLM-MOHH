"""Decode and validate a persisted resolved final-evaluation configuration."""

from typing import Any

from mohh.evaluation.final_plan_contracts import PlannedEvaluator
from mohh.experiments.final_run_config import FinalRunConfig, parse_final_run_config

RESOLVED_FIELDS = {
    "schema_version",
    "dataset_root",
    "manifest_path",
    "manifest_path_base",
    "dataset_split",
    "instance_ids",
    "candidates",
    "evaluators",
    "repetitions",
    "budgets",
    "sampling_configuration_id",
    "paired_initial_population",
    "moead_profile",
    "canonical_final_experiment_seeds",
    "provenance",
}

RESOLVED_ONLY_FIELDS = {"moead_profile", "canonical_final_experiment_seeds"}

EVALUATOR_FIELDS = {
    "evaluator_moea_id",
    "evaluation_configuration_id",
    "resolved_settings",
    "exclude_instance_ids",
}
LEGACY_EVALUATOR_FIELDS = EVALUATOR_FIELDS - {"exclude_instance_ids"}

SETTINGS_FIELDS = {
    "evaluator_moea_id",
    "parameters",
    "mutation_id",
    "mutation_probability",
    "crossover_probability",
}


def config_from_resolved(value: dict[str, Any]) -> FinalRunConfig:
    """Reconstruct the declared config from its persisted resolved form."""
    if (
        set(value) != RESOLVED_FIELDS
        or value.get("schema_version") != "final-evaluation-run-1"
        or value.get("manifest_path_base") != "dataset_root"
        or not isinstance(value.get("evaluators"), list)
    ):
        raise ValueError("partial run resolved configuration schema is invalid")
    evaluators = [_resolve_evaluator(item) for item in value["evaluators"]]
    declared = {
        key: value[key]
        for key in RESOLVED_FIELDS - RESOLVED_ONLY_FIELDS
        if key not in {"schema_version", "manifest_path_base", "evaluators"}
    }
    declared["evaluators"] = evaluators
    return parse_final_run_config(declared)


def _resolve_evaluator(item: object) -> dict[str, Any]:
    if not isinstance(item, dict) or set(item) not in (
        LEGACY_EVALUATOR_FIELDS,
        EVALUATOR_FIELDS,
    ):
        raise ValueError("partial run evaluator configuration is invalid")
    identifier = item["evaluator_moea_id"]
    settings = item["resolved_settings"]
    if (
        not isinstance(identifier, str)
        or not isinstance(settings, dict)
        or set(settings) != SETTINGS_FIELDS
        or settings.get("evaluator_moea_id") != identifier
        or not isinstance(settings.get("parameters"), dict)
    ):
        raise ValueError("partial run resolved evaluator settings are invalid")
    planned = PlannedEvaluator(identifier, settings)
    if planned.evaluation_configuration_id != item["evaluation_configuration_id"]:
        raise ValueError("partial run evaluator identity does not match settings")
    return {
        "evaluator_moea_id": identifier,
        "parameters": settings["parameters"],
        "mutation_id": settings["mutation_id"],
        "mutation_probability": settings["mutation_probability"],
        "crossover_probability": settings["crossover_probability"],
        "exclude_instance_ids": item.get("exclude_instance_ids", []),
    }
