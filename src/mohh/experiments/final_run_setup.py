"""Public setup API for configured final evaluation runs."""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Any

from mohh.experiments.final_run_config import FinalRunConfig
from mohh.experiments.final_run_config_json import thaw_json
from mohh.experiments.final_run_setup_contracts import (
    ResolvedFinalDesign,
    ResolvedFinalEvaluator,
)
from mohh.experiments.final_run_setup_evaluators import (
    build_final_plan,
    resolve_final_evaluators,
)
from mohh.experiments.final_run_setup_instances import load_final_instances
from mohh.experiments.final_run_setup_validation import (
    validate_execution_budgets,
    validate_paired_populations,
)
from mohh.moea.composition import default_moea_registry
from mohh.moea.profile import FINAL_EXPERIMENT_SEEDS, moead_profile_payload
from mohh.moea.registry import MoeaRegistry

__all__ = [
    "ResolvedFinalDesign",
    "ResolvedFinalEvaluator",
    "execution_id",
    "resolve_final_design",
]


def resolve_final_design(
    config: FinalRunConfig, registry: MoeaRegistry | None = None
) -> ResolvedFinalDesign:
    """Resolve data, solver settings, constraints and expected matrix cells."""
    selected_registry = registry or default_moea_registry()
    manifest, instances = load_final_instances(config)
    evaluators = resolve_final_evaluators(config, selected_registry)
    validate_execution_budgets(config, evaluators, instances)
    validate_paired_populations(config, evaluators, instances)
    plan = build_final_plan(config, manifest, evaluators)
    configuration = _resolved_configuration(config, evaluators)
    return ResolvedFinalDesign(manifest, instances, evaluators, plan, configuration)


def execution_id(
    candidate: str, evaluator: str, instance: str, repetition: int, seed: int
) -> str:
    """Return the stable identity for one candidate/evaluator execution."""
    values = (candidate, evaluator, instance, str(repetition), str(seed))
    return hashlib.sha256("\0".join(values).encode()).hexdigest()


def _resolved_configuration(
    config: FinalRunConfig, evaluators: tuple[ResolvedFinalEvaluator, ...]
) -> dict[str, Any]:
    """Serialize declared and effective settings for experiment provenance."""
    return {
        "schema_version": "final-evaluation-run-1",
        "dataset_root": config.dataset_root,
        "manifest_path": config.manifest_path,
        "manifest_path_base": "dataset_root",
        "dataset_split": config.dataset_split,
        "instance_ids": list(config.instance_ids),
        "candidates": [asdict(item) for item in config.candidates],
        "evaluators": [
            {
                "evaluator_moea_id": item.definition.evaluator_moea_id,
                "evaluation_configuration_id": item.configuration_id,
                "resolved_settings": item.planned.resolved_settings,
                "exclude_instance_ids": list(item.definition.excluded_instance_ids),
            }
            for item in evaluators
        ],
        "repetitions": [asdict(item) for item in config.repetitions],
        "budgets": [asdict(item) for item in config.budgets],
        "sampling_configuration_id": config.sampling_configuration_id,
        "paired_initial_population": config.paired_initial_population,
        "moead_profile": moead_profile_payload(),
        "canonical_final_experiment_seeds": list(FINAL_EXPERIMENT_SEEDS),
        "provenance": {
            key: thaw_json(value) for key, value in config.provenance.items()
        },
    }
