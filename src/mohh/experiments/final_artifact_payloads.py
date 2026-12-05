"""Stable JSON payloads for final-evaluation scientific artifacts."""

import json
from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
from typing import Any

from numpy.typing import NDArray

from mohh.evaluation.final import FinalFrameResult, FinalObservation
from mohh.evaluation.final_plan import FinalEvaluationPlan


def raw_observations_payload(
    observations: tuple[FinalObservation, ...],
) -> dict[str, Any]:
    """Serialize raw observations with references to shared initial arrays."""
    initial_arrays: dict[str, dict[str, Any]] = {}
    return {
        "schema": "final-observations-8",
        "initial_arrays": initial_arrays,
        "observations": [
            {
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
            for item in observations
        ],
    }


def final_frame_payload(frame: FinalFrameResult, raw_sha256: str) -> dict[str, Any]:
    """Serialize one budget- and frame-specific result snapshot."""
    objectives = frame.observations[0].front.shape[1]
    return {
        "schema": "final-frame-result-3",
        "snapshot_id": frame.snapshot_id,
        **({"plan_id": frame.plan_id} if frame.plan_id is not None else {}),
        "frame_id": frame.frame_id,
        "protocol_version": frame.protocol_version,
        "dataset_split": frame.dataset_split,
        "evaluator_moea_ids": list(frame.evaluator_moea_ids),
        "budget_id": frame.budget_id,
        "candidate_ids": list(frame.candidate_ids),
        "raw_observations_sha256": raw_sha256,
        "instance_bounds": {
            key: {"minimum": low, "maximum": high}
            for key, (low, high) in frame.instance_bounds.items()
        },
        "instance_diagnostics": dict(frame.instance_diagnostics),
        "consolidated_fronts": {
            key: value.tolist() for key, value in frame.consolidated_fronts.items()
        },
        "normalized_consolidated_fronts": {
            key: value.tolist()
            for key, value in frame.normalized_consolidated_fronts.items()
        },
        "reference_point": [1.1] * objectives,
        "scores": [
            {
                "candidate_id": item.candidate_id,
                "evaluator_moea_id": item.evaluator_moea_id,
                "evaluation_configuration_id": item.evaluation_configuration_id,
                "instance_id": item.instance_id,
                "repetition": item.repetition,
                "hypervolume": item.hypervolume,
            }
            for item in frame.scores
        ],
        "median_fronts": [
            {
                "candidate_id": item.candidate_id,
                "evaluator_moea_id": item.evaluator_moea_id,
                "evaluation_configuration_id": item.evaluation_configuration_id,
                "instance_id": item.instance_id,
                "repetition": item.repetition,
                "hypervolume": item.hypervolume,
                "raw_front": item.raw_front.tolist(),
                "normalized_front": item.normalized_front.tolist(),
            }
            for item in frame.median_fronts
        ],
    }


def final_plan_payload(plan: FinalEvaluationPlan) -> dict[str, Any]:
    """Serialize the declared strict matrix and resolved evaluator settings."""
    return {
        "schema": "final-evaluation-plan-1",
        "plan_id": plan.plan_id,
        "dataset_split": plan.dataset_split,
        "instance_sha256": dict(plan.instance_sha256),
        "expected_cells": sorted(
            (asdict(cell) for cell in plan.expected_cells), key=json.dumps
        ),
        "evaluators": [
            {
                "evaluator_moea_id": evaluator.evaluator_moea_id,
                "evaluation_configuration_id": evaluator.evaluation_configuration_id,
                "resolved_settings": evaluator.resolved_settings,
            }
            for evaluator in sorted(
                plan.evaluators,
                key=lambda item: (
                    item.evaluator_moea_id,
                    item.evaluation_configuration_id,
                ),
            )
        ],
    }


def json_bytes(value: dict[str, Any]) -> bytes:
    """Encode deterministic JSON with non-finite numbers rejected."""
    encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)
    return (encoded + "\n").encode()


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
