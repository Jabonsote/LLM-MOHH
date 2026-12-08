"""Validation and immutable array preparation for final observations."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation._final_checkpoint_validation import validate_checkpoint_metadata
from mohh.evaluation._final_observation_arrays import (
    readonly_decisions,
    readonly_matrix,
    validate_elapsed_time,
    validate_initial_cohort,
)
from mohh.evaluation._final_observation_fields import (
    validate_identity,
    validate_run_parameters,
    validate_test_configuration_identity,
)
from mohh.evaluation.final_budget_evidence import validate_final_budget_evidence

__all__ = [
    "prepare_observation_arrays",
    "validate_final_budget_evidence",
    "validate_observation_header",
]


def prepare_observation_arrays(
    item: Any,
) -> tuple[NDArray[np.float64], NDArray[Any] | None, NDArray[np.float64] | None]:
    """Validate and return frozen front, initial decisions and objectives."""
    front = readonly_matrix(item.front, "front")
    if front is None:
        raise ValueError("front must be provided")
    if item.dataset_split == "test" and item.initial_population is None:
        raise ValueError("test evaluations require the evaluated initial population")
    if item.dataset_split == "test":
        validate_test_configuration_identity(item)
    population = readonly_decisions(item.initial_population)
    objectives = readonly_matrix(item.initial_objectives, "initial_objectives")
    validate_initial_cohort(
        population, objectives, front.shape[1], item.population_size
    )
    validate_elapsed_time(
        item.moea_elapsed_ns, item.adapter_setup_ns, item.pymoo_run_ns
    )
    return front, population, objectives


def validate_observation_header(item: Any) -> None:
    """Validate the observation's identity, run parameters and checkpoint."""
    validate_identity(item)
    validate_run_parameters(item)
    validate_checkpoint_metadata(item)
