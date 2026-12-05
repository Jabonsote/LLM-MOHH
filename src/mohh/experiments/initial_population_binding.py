"""Validate and bind planned decisions to the effective MOEA problem."""

from collections.abc import Mapping
from math import comb

import numpy as np
from pymoo.core.sampling import Sampling  # type: ignore[import-untyped]

from mohh.configuration_models import ComponentConfig
from mohh.evaluation.initial_population_plan import InitialPopulationPlan
from mohh.moea.initial_population import FixedPopulationSampling
from mohh.moea.registry import MoeaRegistry
from mohh.problems.contracts import Problem


def validate_plan_context(
    plan: InitialPopulationPlan,
    search_split: str | None,
    experiment_seed: int | None,
    repetition: int | None,
) -> None:
    """Reject plans that do not belong to the current training run."""
    if plan.split not in {"train", "synthetic"} or search_split != plan.split:
        raise ValueError("population plan split must match the search training split")
    if experiment_seed != plan.seed:
        raise ValueError("population plan seed does not match the experiment seed")
    if repetition != plan.repetition:
        raise ValueError("population plan repetition does not match the experiment")


def sampling_for_instance(
    plan: InitialPopulationPlan,
    instance_id: str,
    problem: Problem,
    moea: ComponentConfig,
    registry: MoeaRegistry,
) -> Sampling:
    """Validate the loaded problem and return its planned fixed sampler."""
    try:
        cohort = plan.cohorts[instance_id]
    except KeyError as error:
        raise ValueError(f"population plan lacks instance {instance_id!r}") from error
    if getattr(problem, "content_sha256", None) != cohort.instance_sha256:
        raise ValueError("population plan does not match the loaded problem content")
    decisions = cohort.decisions
    if not np.issubdtype(decisions.dtype, np.integer):
        raise ValueError("planned permutation decisions must use an integer dtype")
    if decisions.shape[1] != problem.n_var:
        raise ValueError("planned population width does not match the problem")
    expected = np.arange(problem.n_var)
    if any(not np.array_equal(np.sort(row), expected) for row in decisions):
        raise ValueError("planned initial population contains invalid permutations")
    if decisions.shape[0] != _population_size(moea, registry, problem):
        raise ValueError("planned initial population size does not match the MOEA")
    registry.capabilities(moea.name).validate(problem)
    return FixedPopulationSampling(decisions)


def validate_plan_instances(
    plan: InitialPopulationPlan,
    instances: Mapping[str, Problem],
    moea: ComponentConfig,
    registry: MoeaRegistry,
) -> None:
    """Validate the complete planned cohort before starting any MOEA run."""
    if set(plan.cohorts) != set(instances):
        raise ValueError("population plan instances must match the search context")
    for instance_id, problem in instances.items():
        sampling_for_instance(plan, instance_id, problem, moea, registry)


def _population_size(
    moea: ComponentConfig, registry: MoeaRegistry, problem: Problem
) -> int:
    effective = registry.resolve_config(moea.name, moea.parameters or {})
    size = getattr(effective, "population_size", None)
    if type(size) is int:
        return size
    partitions = getattr(effective, "partitions", None)
    if type(partitions) is not int:
        raise ValueError("cannot determine the configured MOEA population size")
    return comb(partitions + problem.n_obj - 1, problem.n_obj - 1)
