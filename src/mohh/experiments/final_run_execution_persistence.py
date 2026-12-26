"""Persist the raw evidence produced by one MOEA execution."""

from collections.abc import Sequence
from time import perf_counter_ns

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_artifact_payloads import (
    json_bytes,
    raw_observations_payload,
)
from mohh.experiments.final_moea_execution_serializer import (
    serialize_moea_execution,
)
from mohh.experiments.store import ExperimentRun
from mohh.moea.checkpoints import MoeaCheckpoint


def record_moea_execution(
    run: ExperimentRun,
    observation: FinalObservation,
    elapsed_ns: int,
    checkpoints: Sequence[MoeaCheckpoint],
    *,
    attempt_number: int = 1,
    observations: Sequence[FinalObservation] = (),
) -> tuple[float, float]:
    """Write checkpoint evidence before deriving final observations."""
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt_number must be a positive integer")
    serialization_started = perf_counter_ns()
    payload = serialize_moea_execution(
        run_id=observation.run_id,
        identity=_execution_identity(observation, attempt_number),
        elapsed_ns=elapsed_ns,
        checkpoints=checkpoints,
    )
    execution_bytes = json_bytes(payload)
    observations_bytes = (
        json_bytes(raw_observations_payload(tuple(observations)))
        if observations
        else None
    )
    serialization_seconds = (perf_counter_ns() - serialization_started) / 1_000_000_000
    write_started = perf_counter_ns()
    run.write_artifact(
        "events",
        f"final-execution-{observation.run_id}-attempt-{attempt_number:04}.json",
        execution_bytes,
    )
    if observations_bytes is not None:
        run.write_artifact(
            "events",
            f"final-observations-{observation.run_id}-attempt-{attempt_number:04}.json",
            observations_bytes,
        )
    write_seconds = (perf_counter_ns() - write_started) / 1_000_000_000
    return serialization_seconds, write_seconds


def _execution_identity(
    observation: FinalObservation, attempt_number: int
) -> dict[str, object]:
    return {
        "candidate_id": observation.candidate_id,
        "method": observation.method,
        "operator_artifact_id": observation.operator_artifact_id,
        "evaluator_moea_id": observation.evaluator_moea_id,
        "evaluation_configuration_id": observation.evaluation_configuration_id,
        "instance_id": observation.instance_id,
        "instance_sha256": observation.instance_sha256,
        "dataset_split": observation.dataset_split,
        "repetition": observation.repetition,
        "attempt_number": attempt_number,
        "seed": observation.seed,
        "sampling_configuration_id": observation.sampling_configuration_id,
        "sampling_seed": observation.sampling_seed,
        "initial_population_group_id": observation.initial_population_group_id,
    }
