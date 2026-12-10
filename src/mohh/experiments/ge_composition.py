"""Identity checks for configured GE search composition."""

from collections.abc import Mapping
from dataclasses import asdict

from mohh.configuration.models import ComponentConfig
from mohh.core.identity import config_id
from mohh.evaluation.contracts import EvaluationContext
from mohh.moea.composition import default_moea_registry
from mohh.moea.registry import MoeaRegistry
from mohh.problems.contracts import Problem

__all__ = ["moea_budget_id"]


def validate_ge_composition(
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    seed: int,
    registry: MoeaRegistry,
) -> None:
    if set(instances) != set(context.instance_ids):
        raise ValueError("instances must match the evaluation context")
    if context.moea_id != moea.name:
        raise ValueError("MOEA component must match the evaluation context")
    if context.seed != seed:
        raise ValueError("search seed must match the evaluation context")
    if context.budget_id != moea_budget_id(moea, registry):
        raise ValueError("MOEA parameters must match the evaluation budget identity")
    capabilities = registry.capabilities(moea.name)
    for problem in instances.values():
        capabilities.validate(problem)


def moea_budget_id(moea: ComponentConfig, registry: MoeaRegistry | None = None) -> str:
    """Identify all effective MOEA parameters used for a ranking archive."""
    selected_registry = registry or default_moea_registry()
    effective = selected_registry.resolve_config(moea.name, moea.parameters or {})
    return config_id({"moea": moea.name, "parameters": asdict(effective)})
