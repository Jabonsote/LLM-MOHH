"""Validate LLaMEA initial-population evidence against plan and history."""

from collections.abc import Mapping

import numpy as np

from mohh.evaluation import InitialPopulationCohort, InitialPopulationSnapshot
from mohh.evaluation.contracts import EvaluationResult
from mohh.evaluation.initial_population_plan import InitialPopulationPlan


def validate_initial_populations(
    results: tuple[EvaluationResult, ...],
    instance_ids: tuple[str, ...],
    population_plan: InitialPopulationPlan | None,
    existing_initial: Mapping[str, InitialPopulationSnapshot],
    legacy_evidence_unavailable: bool,
) -> dict[str, InitialPopulationSnapshot]:
    prepared: dict[str, InitialPopulationSnapshot] = {}
    for result in results:
        snapshots = result.initial_populations
        if snapshots is None or set(snapshots) != set(instance_ids):
            raise ValueError("LLaMEA initial populations are incomplete")
        for instance, snapshot in snapshots.items():
            if population_plan is not None:
                planned = population_plan.cohorts[instance].decisions
                if not np.array_equal(snapshot.population, planned):
                    raise ValueError(
                        f"MOEA initial population differs from plan for {instance!r}"
                    )
            existing = existing_initial.get(instance)
            pending = prepared.setdefault(instance, snapshot)
            if pending.content_sha256 != snapshot.content_sha256:
                raise ValueError(
                    f"candidates disagree on initial population for {instance!r}"
                )
            if (
                not legacy_evidence_unavailable
                and existing is not None
                and existing.content_sha256 != snapshot.content_sha256
            ):
                raise ValueError(
                    f"initial population changed for instance {instance!r}"
                )
    if results and set(prepared) != set(instance_ids):
        raise ValueError("LLaMEA initial populations are incomplete")
    return prepared


def validate_plan_snapshots(
    plan_cohorts: Mapping[str, InitialPopulationCohort],
    snapshots: Mapping[str, InitialPopulationSnapshot],
) -> None:
    if set(plan_cohorts) != set(snapshots):
        raise ValueError("checkpoint initial populations do not match the plan")
    for instance_id, cohort in plan_cohorts.items():
        if not np.array_equal(snapshots[instance_id].population, cohort.decisions):
            raise ValueError("checkpoint initial population plan identity changed")
