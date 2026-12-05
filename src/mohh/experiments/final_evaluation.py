"""Persistence adapters for immutable final-evaluation snapshots."""

import json
from collections.abc import Mapping
from hashlib import sha256
from typing import Any

from mohh.evaluation.final import (
    FRAME_METHODS,
    FinalFrameResult,
    FinalObservation,
    evaluate_final_frame,
)
from mohh.experiments.store import ExperimentRun


def publish_final_evaluation(
    run: ExperimentRun,
    observations: tuple[FinalObservation, ...],
    frames: Mapping[str, FinalFrameResult],
) -> tuple[dict[str, Any], ...]:
    """Persist raw fronts once and publish one traceable artifact per frame."""
    _validate_frame_bindings(observations, frames)
    raw = _raw_payload(observations)
    raw_record = run.write_artifact("raw", "final-observations.json", _json_bytes(raw))
    published = []
    for frame_id, frame in sorted(frames.items()):
        record = run.write_artifact(
            "results",
            f"final-frame-{frame_id}.json",
            _json_bytes(_frame_payload(frame, raw_record["sha256"])),
        )
        published.append(record)
    return tuple(published)


def _validate_frame_bindings(
    observations: tuple[FinalObservation, ...],
    frames: Mapping[str, FinalFrameResult],
) -> None:
    for frame_id, frame in frames.items():
        if frame_id not in FRAME_METHODS or frame_id != frame.frame_id:
            raise ValueError("frame mapping key does not match snapshot identity")
        expected = evaluate_final_frame(observations, frame_id)
        if _frame_payload(frame, "") != _frame_payload(expected, ""):
            raise ValueError("frame does not match the supplied raw observations")


def _raw_payload(observations: tuple[FinalObservation, ...]) -> dict[str, Any]:
    return {
        "schema": "final-observations-6",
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
                "generator_moea_id": item.generator_moea_id,
                "generator_model_id": item.generator_model_id,
                "operator_artifact_id": item.operator_artifact_id,
                "representative": item.representative,
                "mutation_id": item.mutation_id,
                "crossover_probability": item.crossover_probability,
                "mutation_probability": item.mutation_probability,
                "requested_generations": item.requested_generations,
                "completed_generations": item.completed_generations,
                "objective_evaluations": item.objective_evaluations,
                "population_size": item.population_size,
                "front": item.front.tolist(),
                "initial_population": (
                    None
                    if item.initial_population is None
                    else item.initial_population.tolist()
                ),
                "initial_population_sha256": _array_sha256(item.initial_population),
                "initial_population_dtype": (
                    None
                    if item.initial_population is None
                    else item.initial_population.dtype.str
                ),
                "initial_objectives": (
                    None
                    if item.initial_objectives is None
                    else item.initial_objectives.tolist()
                ),
                "initial_objectives_sha256": _array_sha256(item.initial_objectives),
                "moea_elapsed_ns": item.moea_elapsed_ns,
                "adapter_setup_ns": item.adapter_setup_ns,
                "pymoo_run_ns": item.pymoo_run_ns,
            }
            for item in observations
        ],
    }


def _frame_payload(frame: FinalFrameResult, raw_sha256: str) -> dict[str, Any]:
    objectives = next(iter(frame.consolidated_fronts.values())).shape[1]
    return {
        "schema": "final-frame-result-2",
        "snapshot_id": frame.snapshot_id,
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


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def _array_sha256(values: Any) -> str | None:
    if values is None:
        return None
    return sha256(values.tobytes()).hexdigest()
