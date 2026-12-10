"""Content identity for immutable final-evaluation snapshots."""

from hashlib import sha256
from typing import Any

from numpy.typing import NDArray

from mohh.core.identity import config_id
from mohh.evaluation.final_contracts import FINAL_PROTOCOL_VERSION, FinalObservation


def frame_snapshot_id(
    frame_id: str,
    observations: tuple[FinalObservation, ...],
    *,
    plan_id: str | None = None,
) -> str:
    """Hash scientific inputs while excluding nondeterministic timings."""
    context = observations[0]
    records = sorted(
        (_observation_identity(item) for item in observations),
        key=lambda item: config_id(item),
    )
    payload = {
        "frame": frame_id,
        "protocol": FINAL_PROTOCOL_VERSION,
        "dataset_split": context.dataset_split,
        "evaluators": sorted({item.evaluator_moea_id for item in observations}),
        "budget": context.budget_id,
        "observations": records,
    }
    if plan_id is not None:
        payload["plan_id"] = plan_id
    return f"final-frame-v5:{config_id(payload)}"


def _observation_identity(item: FinalObservation) -> dict[str, object]:
    return {
        "candidate": item.candidate_id,
        "method": item.method,
        "evaluator_moea": item.evaluator_moea_id,
        "evaluation_configuration": item.evaluation_configuration_id,
        "generator_moea": item.generator_moea_id,
        "generator_model": item.generator_model_id,
        "operator_artifact": item.operator_artifact_id,
        "representative": item.representative,
        "mutation": item.mutation_id,
        "crossover_probability": item.crossover_probability,
        "mutation_probability": item.mutation_probability,
        "initial_population_group": item.initial_population_group_id,
        "sampling_configuration": item.sampling_configuration_id,
        "sampling_seed": item.sampling_seed,
        "paired_initial_population": item.paired_initial_population,
        "instance": item.instance_id,
        "instance_sha256": item.instance_sha256,
        "repetition": item.repetition,
        "run_id": item.run_id,
        "seed": item.seed,
        "requested_generations": item.requested_generations,
        "requested_evaluations": item.requested_evaluations,
        "checkpoint_generation": item.checkpoint_generation,
        "completed_generations": item.completed_generations,
        "objective_evaluations": item.objective_evaluations,
        "population_size": item.population_size,
        "front_sha256": sha256(item.front.tobytes()).hexdigest(),
        "initial_population": _array_identity(item.initial_population),
        "initial_objectives": _array_identity(item.initial_objectives),
    }


def _array_identity(values: NDArray[Any] | None) -> dict[str, object] | None:
    if values is None:
        return None
    return {
        "sha256": sha256(values.tobytes()).hexdigest(),
        "shape": list(values.shape),
        "dtype": values.dtype.str,
    }
