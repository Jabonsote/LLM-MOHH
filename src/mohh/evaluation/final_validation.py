"""Identity and pairing checks for final-evaluation observations."""

from hashlib import sha256

import numpy as np
from numpy.typing import NDArray

from mohh.evaluation.final_contracts import FinalObservation
from mohh.identity import config_id


def validate_observations(observations: tuple[FinalObservation, ...]) -> None:
    if not observations:
        raise ValueError("at least one final observation is required")
    if len({item.front.shape[1] for item in observations}) != 1:
        raise ValueError("all final fronts must have the same objective count")
    identities = [
        (item.candidate_id, item.instance_id, item.repetition) for item in observations
    ]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate candidate/instance/repetition observation")
    methods: dict[str, str] = {}
    for item in observations:
        if methods.setdefault(item.candidate_id, item.method) != item.method:
            raise ValueError("candidate identity cannot refer to multiple methods")
    _validate_shared_context(observations)


def validate_frame_balance(
    frame_id: str, observations: tuple[FinalObservation, ...]
) -> None:
    candidates = sorted({item.candidate_id for item in observations})
    instances = sorted({item.instance_id for item in observations})
    for instance_id in instances:
        schedules = [
            {
                item.repetition: (
                    item.seed,
                    item.requested_generations,
                    item.population_size,
                )
                for item in observations
                if item.candidate_id == candidate and item.instance_id == instance_id
            }
            for candidate in candidates
        ]
        if any(schedule != schedules[0] for schedule in schedules[1:]):
            raise ValueError(
                f"frame {frame_id} has incomplete or unpaired repetitions for "
                f"{instance_id}"
            )


def frame_snapshot_id(frame_id: str, observations: tuple[FinalObservation, ...]) -> str:
    context = observations[0]
    records = [
        {
            "candidate": item.candidate_id,
            "method": item.method,
            "instance": item.instance_id,
            "instance_sha256": item.instance_sha256,
            "repetition": item.repetition,
            "run_id": item.run_id,
            "seed": item.seed,
            "requested_generations": item.requested_generations,
            "completed_generations": item.completed_generations,
            "objective_evaluations": item.objective_evaluations,
            "population_size": item.population_size,
            "front_sha256": sha256(item.front.tobytes()).hexdigest(),
            "initial_population": _array_identity(item.initial_population),
            "initial_objectives": _array_identity(item.initial_objectives),
            "moea_elapsed_ns": item.moea_elapsed_ns,
            "setup_time_ns": item.setup_time_ns,
            "solve_time_ns": item.solve_time_ns,
        }
        for item in observations
    ]
    payload = {
        "frame": frame_id,
        "protocol": "final-hv-v1",
        "dataset_split": context.dataset_split,
        "moea": context.moea_id,
        "budget": context.budget_id,
        "observations": records,
    }
    return f"final-frame-v1:{config_id(payload)}"


def _array_identity(values: NDArray[np.float64] | None) -> dict[str, object] | None:
    if values is None:
        return None
    return {
        "sha256": sha256(values.tobytes()).hexdigest(),
        "shape": list(values.shape),
        "dtype": values.dtype.str,
    }


def _validate_shared_context(observations: tuple[FinalObservation, ...]) -> None:
    contexts = {
        (item.dataset_split, item.moea_id, item.budget_id) for item in observations
    }
    if len(contexts) != 1:
        raise ValueError("final observations mix datasets, MOEAs, or budgets")
    instances: dict[str, str] = {}
    seeds: dict[tuple[str, int], int] = {}
    run_ids: set[str] = set()
    for item in observations:
        if (
            instances.setdefault(item.instance_id, item.instance_sha256)
            != item.instance_sha256
        ):
            raise ValueError("an instance identity refers to different content")
        key = (item.instance_id, item.repetition)
        if seeds.setdefault(key, item.seed) != item.seed:
            raise ValueError("paired candidates must use the same seed")
        if item.run_id in run_ids:
            raise ValueError("run identities must be unique")
        run_ids.add(item.run_id)
