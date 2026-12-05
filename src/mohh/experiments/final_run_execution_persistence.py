"""Persist the raw evidence produced by one MOEA execution."""

from collections.abc import Sequence

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_artifact_payloads import json_bytes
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
) -> None:
    """Write checkpoint evidence before deriving final observations."""
    payload = serialize_moea_execution(
        run_id=observation.run_id,
        identity=_execution_identity(observation),
        elapsed_ns=elapsed_ns,
        checkpoints=checkpoints,
    )
    run.write_artifact(
        "events",
        f"final-execution-{observation.run_id}.json",
        json_bytes(payload),
    )


def _execution_identity(observation: FinalObservation) -> dict[str, object]:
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
        "seed": observation.seed,
        "sampling_configuration_id": observation.sampling_configuration_id,
        "sampling_seed": observation.sampling_seed,
        "initial_population_group_id": observation.initial_population_group_id,
    }
