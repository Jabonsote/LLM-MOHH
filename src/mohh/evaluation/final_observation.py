"""Validated raw result of one final-evaluation run."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_observation_validation import (
    prepare_observation_arrays,
    validate_observation_header,
)


@dataclass(frozen=True)
class FinalObservation:
    """One raw objective front and its complete evaluation identity."""

    candidate_id: str
    method: str
    instance_id: str
    instance_sha256: str
    dataset_split: str
    repetition: int
    run_id: str
    seed: int
    evaluator_moea_id: str
    budget_id: str
    requested_generations: int
    objective_evaluations: int
    completed_generations: int
    population_size: int
    front: NDArray[np.float64]
    initial_population: NDArray[Any] | None = None
    initial_objectives: NDArray[np.float64] | None = None
    moea_elapsed_ns: int | None = None
    adapter_setup_ns: int | None = None
    pymoo_run_ns: int | None = None
    evaluation_configuration_id: str = "default"
    initial_population_group_id: str | None = None
    sampling_configuration_id: str | None = None
    sampling_seed: int | None = None
    paired_initial_population: bool | None = None
    generator_moea_id: str | None = None
    generator_model_id: str | None = None
    operator_artifact_id: str | None = None
    representative: str | None = None
    mutation_id: str | None = None
    crossover_probability: float | None = None
    mutation_probability: float | None = None
    requested_evaluations: int | None = None
    checkpoint_generation: int | None = None

    def __post_init__(self) -> None:
        validate_observation_header(self)
        front, population, objectives = prepare_observation_arrays(self)
        object.__setattr__(self, "front", front)
        object.__setattr__(self, "initial_population", population)
        object.__setattr__(self, "initial_objectives", objectives)

    @property
    def initial_population_sha256(self) -> str | None:
        """Stable identity of the effective initial decision population."""
        return _array_sha256(self.initial_population)

    @property
    def initial_objectives_sha256(self) -> str | None:
        """Stable identity of objective values for the initial population."""
        return _array_sha256(self.initial_objectives)


def _array_sha256(values: NDArray[Any] | None) -> str | None:
    if values is None:
        return None
    metadata = json.dumps(
        [values.dtype.str, list(values.shape)], separators=(",", ":")
    ).encode("ascii")
    digest = sha256(metadata + b"\0")
    digest.update(values.tobytes(order="C"))
    return digest.hexdigest()
