"""Stable JSON payload for raw final observations and shared initial arrays."""

import json
from base64 import b64encode
from hashlib import sha256
from typing import Any

from numpy.typing import NDArray

from mohh.evaluation.final import FinalObservation


def raw_observations_payload(
    observations: tuple[FinalObservation, ...],
) -> dict[str, Any]:
    """Serialize raw observations with references to shared initial arrays."""
    initial_arrays: dict[str, dict[str, Any]] = {}
    return {
        "schema": "final-observations-8",
        "initial_arrays": initial_arrays,
        "observations": [
            _observation_payload(item, initial_arrays) for item in observations
        ],
    }


def _observation_payload(
    item: FinalObservation, initial_arrays: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    return {
        "candidate_id": item.candidate_id,
        "method": item.method,
        "instance_id": item.instance_id,
        "instance_sha256": item.instance_sha256,
        "dataset_split": item.dataset_split,
        "repetition": item.repetition,
        "run_id": item.run_id,
        "seed": item.seed,
        "evaluator_moea_id": item.evaluator_moea_id,
        "budget_id": item.budget_id,
        "evaluation_configuration_id": item.evaluation_configuration_id,
        "initial_population_group_id": item.initial_population_group_id,
        "sampling_configuration_id": item.sampling_configuration_id,
        "sampling_seed": item.sampling_seed,
        "paired_initial_population": item.paired_initial_population,
        "generator_moea_id": item.generator_moea_id,
        "generator_model_id": item.generator_model_id,
        "operator_artifact_id": item.operator_artifact_id,
        "representative": item.representative,
        "mutation_id": item.mutation_id,
        "crossover_probability": item.crossover_probability,
        "mutation_probability": item.mutation_probability,
        "requested_generations": item.requested_generations,
        "requested_evaluations": item.requested_evaluations,
        "checkpoint_generation": item.checkpoint_generation,
        "completed_generations": item.completed_generations,
        "objective_evaluations": item.objective_evaluations,
        "population_size": item.population_size,
        "front": item.front.tolist(),
        "initial_population_sha256": _store_initial_array(
            initial_arrays, item.initial_population
        ),
        "initial_objectives_sha256": _store_initial_array(
            initial_arrays, item.initial_objectives
        ),
        "moea_elapsed_ns": item.moea_elapsed_ns,
        "adapter_setup_ns": item.adapter_setup_ns,
        "pymoo_run_ns": item.pymoo_run_ns,
    }


def _store_initial_array(
    arrays: dict[str, dict[str, Any]], values: NDArray[Any] | None
) -> str | None:
    """Hash compact JSON [dtype, shape], a NUL separator, and C-order bytes."""
    if values is None:
        return None
    dtype, shape = values.dtype.str, list(values.shape)
    raw = values.tobytes(order="C")
    metadata = json.dumps([dtype, shape], separators=(",", ":")).encode("ascii")
    digest = sha256(metadata + b"\0")
    digest.update(raw)
    key = digest.hexdigest()
    if key not in arrays:
        arrays[key] = {
            "dtype": dtype,
            "shape": shape,
            "base64": b64encode(raw).decode("ascii"),
        }
    return key
