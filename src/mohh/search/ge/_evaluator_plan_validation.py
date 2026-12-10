"""Consistency checks for a restored GE evaluator population plan."""

from collections.abc import Mapping

import numpy as np

from mohh.evaluation.contracts import InitialPopulationSnapshot
from mohh.evaluation.initial_population_plan import InitialPopulationPlan


def validate_restored_population_plan(
    initial_populations: Mapping[str, InitialPopulationSnapshot],
    plan: InitialPopulationPlan | None,
    genomes: Mapping[str, tuple[int, ...]],
) -> None:
    """Ensure a checkpointed population plan still matches restored snapshots."""
    if plan is None or not genomes:
        return
    if set(initial_populations) != set(plan.cohorts):
        raise ValueError("checkpoint initial populations do not match plan")
    for instance_id, cohort in plan.cohorts.items():
        population = initial_populations[instance_id].population
        if not np.array_equal(population, cohort.decisions):
            raise ValueError("checkpoint initial population plan changed")
